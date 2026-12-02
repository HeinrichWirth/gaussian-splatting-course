import unittest
import numpy as np

import sfm_matching as sm


class MatchingGeometryTests(unittest.TestCase):
    def test_gradient_and_corner_distinguish_unobservable_translation(self):
        patch = np.tile(np.arange(5.), (5, 1))
        gx, gy = sm.image_gradients(patch)
        np.testing.assert_allclose(sm.structure_tensor(gx, gy), [[25, 0], [0, 0]])
        tensor = sm.structure_tensor([2, 0, 2], [0, 3, 3])
        np.testing.assert_array_equal(tensor, [[8, 6], [6, 18]])
        self.assertGreater(np.linalg.eigvalsh(tensor)[0], 0)

    def test_patch_normalization_cancels_only_positive_affine_brightness(self):
        a = np.array([[10., 20, 40, 30]])
        np.testing.assert_allclose(sm.normalize_descriptors(a), sm.normalize_descriptors(a*2+17))
        self.assertGreater(np.linalg.norm(sm.normalize_descriptors(a)-sm.normalize_descriptors(-a)), 1)
        with self.assertRaises(ValueError): sm.normalize_descriptors([[7, 7, 7]])

    def test_ratio_uses_distance_and_rejects_ambiguous_duplicates(self):
        match = sm.match_descriptors([[0, 0]], [[3, 4], [6, 8]], ratio=.6)
        self.assertEqual(match['ratios'][0], .5)
        self.assertTrue(match['accepted'][0])
        duplicate = sm.match_descriptors([[1, 2]], [[1, 2], [1, 2]])
        self.assertFalse(duplicate['accepted'][0])
        many_to_one = sm.match_descriptors([[0, 0], [.1, 0]], [[0, 0], [10, 10]])
        np.testing.assert_array_equal(many_to_one['pairs'], [[0, 0]])

    def test_analytic_epipolar_and_sampson_units_and_scale(self):
        k = np.array([[800, 0, 319.5], [0, 800, 239.5], [0, 0, 1]])
        f = sm.fundamental_from_pose(k, k, np.eye(3), [-.5, 0, 0])
        a = [[359.5, 259.5]]; b = [[259.5, 262.5]]
        line = f@sm.homogeneous(a)[0]
        self.assertAlmostEqual(sm.point_line_distance(line, b[0]), 3)
        self.assertAlmostEqual(sm.sampson_distance(f, a, b)[0], 3/np.sqrt(2))
        np.testing.assert_allclose(sm.sampson_distance(f*1e-100, a, b), sm.sampson_distance(f, a, b))
        self.assertTrue(np.isinf(sm.sampson_distance(np.zeros((3, 3)), a, b)[0]))

    def test_exactly_eight_points_recovers_nullspace_and_new_observations(self):
        scene = sm.synthetic_pair(count=30, noise_px=0, outlier_fraction=0)
        f, diagnostics = sm.eight_point(scene['xy1'][:8], scene['xy2'][:8])
        self.assertEqual(diagnostics['design'].shape, (8, 9))
        self.assertLess(np.max(sm.sampson_distance(f, scene['xy1'][8:], scene['xy2'][8:])), 1e-8)
        self.assertLess(np.linalg.svd(f)[1][-1], 1e-12)

    def test_coordinate_change_preserves_fitted_geometry(self):
        scene = sm.synthetic_pair(noise_px=0, outlier_fraction=0)
        first = scene['xy1']*3+[10000, -9000]
        second = scene['xy2']*.5+[-1234, 4567]
        f, _ = sm.eight_point(first, second)
        self.assertLess(sm.sampson_distance(f, first, second).max(), 1e-7)

    def test_no_depth_information_in_exact_planar_correspondences(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(-1, 1, (20, 2))
        h = np.array([[1, .2, 3], [.1, .9, 4], [.03, .05, 1]])
        qh = sm.homogeneous(p)@h.T; q = qh[:, :2]/qh[:, 2, None]
        with self.assertRaises(ValueError): sm.eight_point(p, q)
        with self.assertRaises(ValueError): sm.eight_point([[i, i] for i in range(8)], [[i+1, i] for i in range(8)])

    def test_ransac_budget_and_recovery_with_heldout_predictions(self):
        self.assertEqual(sm.ransac_iterations(.5), 1177)
        self.assertEqual(sm.ransac_iterations(.8), 26)
        self.assertEqual(sm.ransac_iterations(1), 1)
        self.assertTrue(np.isinf(sm.ransac_iterations(0)))
        scene = sm.synthetic_pair(count=100, noise_px=.15, outlier_fraction=.25)
        f, mask, info = sm.ransac_fundamental(scene['xy1'], scene['xy2'], threshold_px=.8)
        self.assertGreaterEqual(np.sum(mask & ~scene['outliers']), 70)
        self.assertLessEqual(np.sum(mask & scene['outliers']), 2)
        heldout = sm.synthetic_pair(seed=33, count=30, noise_px=0, outlier_fraction=0)
        self.assertLess(np.median(sm.sampson_distance(f, heldout['xy1'], heldout['xy2'])), .2)
        self.assertLessEqual(info['trials'], 3000)


if __name__ == '__main__':
    unittest.main()
