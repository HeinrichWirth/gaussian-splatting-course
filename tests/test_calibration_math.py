import unittest
import json
from pathlib import Path
import numpy as np
import calibration_math as cm


class CameraCalibrationTests(unittest.TestCase):
    def test_browser_fixture_preserves_notebook_measurements_and_initialization(self):
        saved = json.loads((Path(__file__).resolve().parents[1]/'site/dist/data/calibration-study.json').read_text())
        source = cm.synthetic_calibration(.15)
        for key in ('board','observations','intrinsics_true','distortion_true','initial','scales'):
            np.testing.assert_allclose(saved[key], source[key], rtol=1e-11, atol=1e-11, err_msg=key)
        first = cm.lm_step(lambda p: cm.calibration_residual(p, source['board'], source['observations']),
                           source['initial'], source['scales'])
        np.testing.assert_allclose(saved['first_step_reference']['parameters'], first['parameters'], atol=1e-9)

    def test_camera_pose_roundtrip_and_projection_units(self):
        r = cm.euler_matrix([0, 30, 0]); p = np.array([2, 1, 4]); c = np.array([1, 0, 0])
        local = r.T @ (p-c)
        np.testing.assert_allclose(local, [-1.1339745962, 1, 3.9641016151], atol=1e-9)
        np.testing.assert_allclose(r @ local+c, p)
        np.testing.assert_allclose(cm.matrix_euler(r), [0, 30, 0], atol=1e-12)
        np.testing.assert_allclose(cm.project_camera([[1, .5, 4]], [800, 800, 319.5, 239.5]), [[519.5, 339.5]])
        with self.assertRaises(ValueError): cm.project_camera([[0, 0, -1]], [800, 800, 319.5, 239.5])

    def test_crop_resize_preserves_half_pixel_centers(self):
        k = [800, 800, 319.5, 239.5]
        result = cm.crop_resize_intrinsics(k, [80, 40], [.5, .5])
        np.testing.assert_allclose(result, [400, 400, 119.5, 99.5])
        np.testing.assert_allclose(cm.project_camera([[1, .5, 4]], result), [[219.5, 149.5]])

    def test_brown_distortion_and_inverse_are_not_radial_only(self):
        d = [-.2, .03, .001, -.002]
        target = cm.distort_normalized([[.4, .3]], d)
        np.testing.assert_allclose(target, [[.37985, .2855125]], atol=1e-12)
        point, residual = cm.undistort_normalized(target, d)
        np.testing.assert_allclose(point, [[.4, .3]], atol=1e-9)
        self.assertLess(residual[0], 1e-9)

    def test_component_mse_and_point_rms_have_different_denominators(self):
        r = [[3, 4], [-2, 1], [0, -3], [1, 2]]
        m = cm.residual_metrics(r, np.zeros((4, 2)))
        self.assertEqual(m['sse'], 44)
        self.assertEqual(m['component_mae_px'], 2)
        self.assertEqual(m['component_mse_px2'], 5.5)
        self.assertAlmostEqual(m['point_rms_px'], np.sqrt(11))

    def test_known_pose_fit_and_repeated_direction_failure(self):
        points = [[-.2, -.1, 1], [0, .1, 1], [.2, 0, 1]]
        k = [800, 780, 320, 240]
        estimate, _ = cm.fit_intrinsics(points, cm.project_camera(points, k))
        np.testing.assert_allclose(estimate, k, atol=1e-9)
        with self.assertRaises(ValueError): cm.fit_intrinsics([[0, 0, 1]]*3, [[320, 240]]*3)

    def test_scaled_step_matches_manual_example_and_rejects_negative_depth(self):
        x = np.array([-.2, 0, .2]); observed = np.array([240, 320, 400])
        def residual(p):
            if p[0] <= 0: raise ValueError('Negative depth')
            return 800*x/p[0]+p[1]-observed
        step = cm.lm_step(residual, [1.5, 325], [2, 100], 0)
        np.testing.assert_allclose(step['parameters'], [1.875, 320], atol=1e-8)
        self.assertAlmostEqual(step['cost_candidate'], 28.44444444, places=6)
        bad = cm.lm_step(residual, [5, 325], [2, 100], 100)
        self.assertFalse(bad['accepted'])
        np.testing.assert_array_equal(bad['parameters'], [5, 325])

    def test_homography_and_intrinsic_initialization_without_noise(self):
        d = cm.synthetic_calibration(0)
        observations = [cm.project_world(d['board'], d['intrinsics_true'], pose) for pose in d['poses_true']]
        hs = [cm.fit_homography(d['board'][:, :2], uv)[0] for uv in observations]
        estimated, _, _ = cm.intrinsics_from_homographies(hs)
        np.testing.assert_allclose(estimated, d['intrinsics_true'], atol=1e-7)
        for h, observed in zip(hs, observations):
            pose = cm.pose_from_homography(h, estimated)
            np.testing.assert_allclose(cm.project_world(d['board'], estimated, pose), observed, atol=1e-7)
        with self.assertRaises(ValueError): cm.fit_homography([[0, 0], [1, 0], [2, 0], [3, 0]], [[0, 0], [1, 0], [2, 0], [3, 0]])

    def test_parallel_views_cannot_identify_all_intrinsics(self):
        hs = [np.array([[800, 0, 320*z], [0, 800, 240*z], [0, 0, z]], float) for z in [1, 2, 3]]
        with self.assertRaises(ValueError): cm.intrinsics_from_homographies(hs)

    def test_joint_fit_predicts_an_unused_pose_and_has_no_test_input(self):
        d = cm.synthetic_calibration(.15)
        fn = lambda p: cm.calibration_residual(p, d['board'], d['observations'])
        fitted, trace = cm.refine(fn, d['initial'], d['scales'])
        self.assertLess(np.sum(fn(fitted)**2), np.sum(fn(d['initial'])**2)/30)
        true = cm.project_world(d['board'], d['intrinsics_true'], d['test_pose'], d['distortion_true'])
        predicted = cm.project_world(d['board'], fitted[:4], d['test_pose'], fitted[4:8])
        self.assertLess(cm.residual_metrics(predicted, true)['point_rms_px'], 3.0)
        pose_ids = [0, 2, 4, 5, 9, 15, 17, 19]
        score_ids = [i for i in range(20) if i not in pose_ids]
        def estimate_pose(observations):
            residual = lambda pose: (cm.project_world(d['board'][pose_ids], fitted[:4], pose,
                                                      fitted[4:8])-observations[pose_ids]).ravel()
            return cm.refine(residual, [0, 0, 0, 0, 0, 1], [30, 30, 30, 1, 1, 1])[0]
        pose = estimate_pose(true)
        predicted = cm.project_world(d['board'][score_ids], fitted[:4], pose, fitted[4:8])
        self.assertAlmostEqual(cm.residual_metrics(predicted, true[score_ids])['point_rms_px'],
                               .02382372947, places=7)
        changed = true.copy(); changed[score_ids[0], 0] += 10
        np.testing.assert_array_equal(estimate_pose(changed), pose)
        for state in trace:
            if state['accepted']: self.assertLess(state['cost_candidate'], state['cost_before'])


if __name__ == '__main__': unittest.main()
