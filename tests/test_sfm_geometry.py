import unittest
import json
from pathlib import Path
import numpy as np
import sfm_geometry as sg
from calibration_math import euler_matrix


class SfmGeometryTests(unittest.TestCase):
    def test_browser_fixture_contains_current_python_measurements_and_solver_results(self):
        saved = json.loads((Path(__file__).resolve().parents[1]/'site/dist/data/sfm-study.json').read_text(encoding='utf-8'))
        current = sg.browser_fixture()
        for key in ['points_true', 'poses_true', 'points_initial', 'poses_initial', 'intrinsics', 'heldout_pose', 'heldout_pixels']:
            np.testing.assert_allclose(saved[key], current[key], atol=1e-12, err_msg=key)
        self.assertEqual(saved['observations'], current['observations'])
        for key in ['residual', 'weights', 'jacobian_scaled', 'delta_scaled', 'parameter_scales', 'free_full_indices']:
            np.testing.assert_allclose(saved['reference']['first_step'][key], current['reference']['first_step'][key], atol=1e-9, err_msg=key)
        for key in ['poses', 'points']:
            np.testing.assert_allclose(saved['reference'][key], current['reference'][key], atol=1e-8, err_msg=key)
        # Finite-difference nonlinear fits amplify LAPACK/BLAS roundoff in
        # weakly constrained directions. Independent gelsd/gelss/gelsy and QR
        # solves differed by up to 1.3e-6 px in the final held-out metric.
        # Bound only these converged results; first-step checks stay strict.
        final_rtol, final_atol = 5e-7, 2e-7
        for name, case in saved['diagnostic_references'].items():
            source = sg.synthetic_bundle(noise_px=case['noise'], outlier_px=case['outlier'])
            fit = sg.bundle_adjust(source['points_initial'], source['poses_initial'], source['intrinsics'], source['observations'], steps=case['steps'], huber_delta=case['huber'])
            np.testing.assert_allclose(case['points'], fit['points'], rtol=final_rtol, atol=final_atol, err_msg=name+' points')
            np.testing.assert_allclose(case['poses'], fit['poses'], rtol=final_rtol, atol=final_atol, err_msg=name+' poses')
            errors = sg.scene_errors(fit['points'], fit['poses'], source)
            for key in errors:
                np.testing.assert_allclose(case['errors'][key], errors[key], rtol=final_rtol, atol=final_atol, err_msg=name+' '+key)

    def test_four_essential_hypotheses_select_correct_depth_and_scale(self):
        from sfm_matching import synthetic_pair
        scene = synthetic_pair(noise_px=0, outlier_fraction=0)
        result = sg.choose_relative_pose(sg.skew(scene['t']) @ scene['R'],
                                         scene['xy1'], scene['xy2'], scene['K'], scene['K'])
        self.assertTrue(result['accepted'])
        self.assertEqual(result['positive_count'], len(scene['points']))
        np.testing.assert_allclose(result['R'], scene['R'], atol=1e-10)
        np.testing.assert_allclose(result['t'], scene['t']/np.linalg.norm(scene['t']), atol=1e-10)
        np.testing.assert_allclose(result['points'], scene['points']/np.linalg.norm(scene['t']), atol=1e-8)
        self.assertEqual(len(result['hypotheses']), 4)
        for h in result['hypotheses']:
            self.assertAlmostEqual(np.linalg.det(h['R']), 1)
        from_f = sg.essential_from_fundamental(scene['F'], scene['K'], scene['K'])
        singular = np.linalg.svd(from_f, compute_uv=False)
        self.assertAlmostEqual(singular[0], singular[1])
        self.assertLess(singular[2], 1e-10)

    def test_parallel_rays_rejected_and_small_baseline_flagged(self):
        k = np.array([800., 800., 319.5, 239.5])
        points = np.array([[.2, .1, 4], [-.3, .2, 5], [.1, -.1, 3]])
        poses = np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, -.001, 0, 0.]])
        xy = sg.project_scene(points, poses, k)
        result = sg.choose_relative_pose(sg.skew([-.001, 0, 0]), xy[0], xy[1], k, k)
        self.assertFalse(result['accepted'])
        self.assertLess(result['median_angle_deg'], .5)
        with self.assertRaises(ValueError):
            sg.triangulate_multiview(xy[:, 0]*0+[319.5, 239.5], np.zeros((2, 6)), k)

    def test_opposite_almost_collinear_rays_also_have_weak_depth(self):
        k = [800, 800, 319.5, 239.5]
        poses = np.array([[0, 0, 0, 0, 0, 0], [0, 180, 0, 0, 0, 8]], float)
        point = np.array([.001, 0, 4])
        pixels = sg.project_scene([point], poses, k)[:, 0]
        exact = sg.triangulate_multiview(pixels, poses, k)
        self.assertLess(exact['angle_deg'], .03)
        changed = pixels.copy(); changed[1, 0] += .1
        unstable = sg.triangulate_multiview(changed, poses, k)
        self.assertAlmostEqual(unstable['point'][2], 8/3, places=7)
        self.assertLess(unstable['rms_px'], 1e-8)
        self.assertLess(unstable['angle_deg'], .03)

    def test_essential_pose_is_invariant_to_nonzero_matrix_scale(self):
        k = [800, 800, 319.5, 239.5]
        poses = np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, -.5, 0, 0.]])
        points = np.array([[.2, .1, 4], [-.3, .2, 5], [.1, -.1, 3]])
        pixels = sg.project_scene(points, poses, k)
        for scale in [1e-300, 1e-14, 1, -1, 1e200]:
            result = sg.choose_relative_pose(sg.skew([-.5, 0, 0])*scale, pixels[0], pixels[1], k, k)
            self.assertTrue(result['accepted'])
            np.testing.assert_allclose(result['R'], np.eye(3), atol=1e-12)
            np.testing.assert_allclose(result['t'], [-1, 0, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            sg.decompose_essential(np.zeros((3, 3)))

    def test_fundamental_to_essential_pose_chain_preserves_arbitrary_scale(self):
        from sfm_matching import synthetic_pair
        scene = synthetic_pair(noise_px=0, outlier_fraction=0)
        for scale in [1e-300, 1e-14, 1, -1, 1e200]:
            essential = sg.essential_from_fundamental(scene['F']*scale, scene['K'], scene['K'])
            result = sg.choose_relative_pose(essential, scene['xy1'], scene['xy2'], scene['K'], scene['K'])
            self.assertTrue(result['accepted'])
            np.testing.assert_allclose(result['R'], scene['R'], atol=1e-10)
            np.testing.assert_allclose(result['t'], scene['t']/np.linalg.norm(scene['t']), atol=1e-10)
        for invalid in [np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(2)]:
            with self.assertRaises(ValueError):
                sg.essential_from_fundamental(invalid, scene['K'], scene['K'])

    def test_multiview_reprojection_and_independent_view_prediction(self):
        k = [800, 800, 319.5, 239.5]
        poses = np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, -.5, 0, 0], [0, 3, 0, .4, .1, 0]], float)
        point = np.array([.2, .1, 4])
        xy = sg.project_scene([point], poses, k)[:, 0]
        fitted = sg.triangulate_multiview(xy[:2], poses[:2], k)
        np.testing.assert_allclose(fitted['point'], point, atol=1e-10)
        np.testing.assert_allclose(sg.project_scene([fitted['point']], poses[2:], k)[0, 0], xy[2], atol=1e-9)
        noisy = xy.copy(); noisy[1] += [.7, -.3]
        linear = sg.triangulate_multiview(noisy, poses, k, refine=False)
        nonlinear = sg.triangulate_multiview(noisy, poses, k)
        self.assertLessEqual(nonlinear['rms_px'], linear['rms_px']+1e-10)

    def test_track_ids_are_order_independent_and_conflicts_not_silently_merged(self):
        edges = [((0, 4), (1, 8)), ((1, 8), (2, 2)), ((2, 2), (0, 4)),
                 ((0, 9), (2, 7)), ((1, 8), (0, 9))]
        a, b = sg.build_tracks(edges), sg.build_tracks(list(reversed(edges)))
        self.assertEqual(a, b)
        self.assertGreater(len(a['rejected']), 0)
        for track in a['tracks']:
            ids = [key[0] for key in track['observations']]
            self.assertEqual(len(ids), len(set(ids)))

    def test_huber_is_radial_and_large_residual_has_bounded_influence(self):
        self.assertAlmostEqual(sg.huber_cost([[3, 4]], 2), 8)
        self.assertAlmostEqual(sg.huber_cost([[0, 5]], 2), 8)
        self.assertAlmostEqual(sg.huber_cost([[.3, .4]], 2), .125)

    def test_bundle_improves_camera_shape_holdout_and_preserves_gauge(self):
        d = sg.synthetic_bundle(noise_px=.05)
        before = sg.scene_errors(d['points_initial'], d['poses_initial'], d)
        result = sg.bundle_adjust(d['points_initial'], d['poses_initial'], d['intrinsics'], d['observations'], steps=25)
        after = sg.scene_errors(result['points'], result['poses'], d)
        for key in before:
            self.assertLess(after[key], before[key], key)
        np.testing.assert_array_equal(result['poses'][0], d['poses_initial'][0])
        self.assertEqual(result['poses'][1, 3], d['poses_initial'][1, 3])
        costs = [t['cost_candidate'] if t['accepted'] else t['cost_before'] for t in result['trace']]
        self.assertTrue(all(b <= a+1e-9 for a, b in zip(costs, costs[1:])))
        # A point residual depends on its own point, not another point's coordinates.
        j = result['first_step']['jacobian_scaled']
        indices = result['first_step']['free_full_indices']
        unrelated = np.flatnonzero(np.isin(indices, [15, 16, 17]))
        np.testing.assert_allclose(j[:2, unrelated], 0, atol=1e-12)

    def test_robust_fit_limits_camera_displacement_from_one_outlier(self):
        d = sg.synthetic_bundle(noise_px=.05, outlier_px=14)
        robust = sg.bundle_adjust(d['points_initial'], d['poses_initial'], d['intrinsics'], d['observations'], steps=40, huber_delta=.6)
        squared = sg.bundle_adjust(d['points_initial'], d['poses_initial'], d['intrinsics'], d['observations'], steps=40, huber_delta=1e6)
        robust_errors = sg.scene_errors(robust['points'], robust['poses'], d)
        squared_errors = sg.scene_errors(squared['points'], squared['poses'], d)
        self.assertLess(robust_errors['camera_center_rmse_units'], squared_errors['camera_center_rmse_units']/3)
        self.assertLess(robust_errors['shape_rmse_units'], squared_errors['shape_rmse_units'])
        # A smaller robust fitting cost is not a theorem about an unseen view.
        self.assertGreater(robust_errors['heldout_rms_px'], squared_errors['heldout_rms_px'])

    def test_similarity_scale_leaves_pixels_unchanged_but_gauge_is_explicit(self):
        d = sg.synthetic_bundle(noise_px=0)
        scaled = d['poses_true'].copy(); scaled[:, 3:] *= 7
        np.testing.assert_allclose(sg.project_scene(d['points_true']*7, scaled, d['intrinsics']),
                                   sg.project_scene(d['points_true'], d['poses_true'], d['intrinsics']))
        invalid = d['poses_initial'].copy(); invalid[1, 3] = 0
        with self.assertRaises(ValueError):
            sg.bundle_adjust(d['points_initial'], invalid, d['intrinsics'], d['observations'])

    def test_duplicate_observations_and_disconnected_gauges_are_rejected(self):
        d = sg.synthetic_bundle()
        with self.assertRaises(ValueError):
            sg.bundle_adjust(d['points_initial'], d['poses_initial'], d['intrinsics'], d['observations']+[d['observations'][0]])
        poses = np.vstack([d['poses_true'], [0, 0, 0, 1, 0, 0]])
        points = d['points_true'][:2]
        pixels = sg.project_scene(points, poses, d['intrinsics'])
        disconnected = [{'camera': c, 'point': p, 'uv': pixels[c, p]} for c, p in [(0, 0), (1, 0), (2, 1), (3, 1)]]
        with self.assertRaisesRegex(ValueError, 'connected'):
            sg.bundle_adjust(points, poses, d['intrinsics'], disconnected)


if __name__ == '__main__':
    unittest.main()
