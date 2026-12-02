"""Independent SH integrals, directional observability and pixel area checks."""
import math
import unittest

import numpy as np

import render_appearance as appearance


class SHTests(unittest.TestCase):
    def test_sphere_orthonormality_all_sixteen_functions(self):
        z, weights = np.polynomial.legendre.leggauss(12)
        phi = np.arange(32) * 2 * math.pi / 32
        zz, pp = np.meshgrid(z, phi, indexing="ij")
        directions = np.stack([np.sqrt(1 - zz * zz) * np.cos(pp),
                               np.sqrt(1 - zz * zz) * np.sin(pp), zz], axis=-1).reshape(-1, 3)
        basis = appearance.real_sh_basis(directions)
        area = np.repeat(weights, 32) * (2 * math.pi / 32)
        np.testing.assert_allclose(basis.T @ (basis * area[:, None]), np.eye(16), atol=3e-14)
        np.testing.assert_allclose(area @ basis, [math.sqrt(4 * math.pi)] + [0] * 15, atol=3e-14)

    def test_official_polynomial_order_and_phase(self):
        x, y, z = np.array([1., 2., 3.]) / math.sqrt(14)
        expected = [1 / math.sqrt(4 * math.pi), -math.sqrt(3 / (4 * math.pi)) * y,
                    math.sqrt(3 / (4 * math.pi)) * z, -math.sqrt(3 / (4 * math.pi)) * x,
                    math.sqrt(15 / (4 * math.pi)) * x * y,
                    -math.sqrt(15 / (4 * math.pi)) * y * z,
                    math.sqrt(5 / (16 * math.pi)) * (2 * z*z - x*x - y*y),
                    -math.sqrt(15 / (4 * math.pi)) * x * z,
                    math.sqrt(15 / (16 * math.pi)) * (x*x-y*y),
                    -math.sqrt(35 / (32 * math.pi)) * y * (3*x*x-y*y),
                    math.sqrt(105 / (4 * math.pi)) * x*y*z,
                    -math.sqrt(21 / (32 * math.pi)) * y * (4*z*z-x*x-y*y),
                    math.sqrt(7 / (16 * math.pi)) * z * (2*z*z-3*x*x-3*y*y),
                    -math.sqrt(21 / (32 * math.pi)) * x * (4*z*z-x*x-y*y),
                    math.sqrt(105 / (16 * math.pi)) * z * (x*x-y*y),
                    -math.sqrt(35 / (32 * math.pi)) * x * (x*x-3*y*y)]
        np.testing.assert_allclose(appearance.real_sh_basis([1, 2, 3]), expected, atol=2e-15)
        degrees = np.repeat(np.arange(4), [1, 3, 5, 7])
        np.testing.assert_allclose(appearance.real_sh_basis([-1, -2, -3]), np.array(expected) * (-1.)**degrees, atol=2e-15)
        pole = appearance.real_sh_basis([0, 0, 1])
        np.testing.assert_allclose(pole[[0, 2, 6, 12]], np.sqrt(np.array([1, 3, 5, 7]) / (4 * math.pi)))

    def test_fit_predicts_unobserved_directions(self):
        rng = np.random.default_rng(49)
        directions, heldout = rng.normal(size=(80, 3)), rng.normal(size=(30, 3))
        coefficients = rng.normal(0, .1, (16, 3))
        fit = appearance.fit_sh(directions, appearance.evaluate_sh(coefficients, directions))
        self.assertEqual(fit["rank"], 16)
        np.testing.assert_allclose(appearance.evaluate_sh(fit["coefficients"], heldout), appearance.evaluate_sh(coefficients, heldout), atol=2e-15)

    def test_missing_directions_remain_missing_after_ridge(self):
        angle = np.linspace(0, 2 * math.pi, 40, endpoint=False)
        directions = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=-1)
        colors = np.tile([.2, .3, .4], (40, 1))
        fit = appearance.fit_sh(directions, colors, ridge=.01)
        self.assertEqual(fit["rank"], 7)
        self.assertTrue(math.isinf(fit["condition"]))
        self.assertGreater(fit["rmse"], 0)

    def test_dc_and_overshoot_are_explicit(self):
        coefficients = (np.array([[.2, .5, .8]]) - .5) * math.sqrt(4 * math.pi)
        np.testing.assert_allclose(appearance.evaluate_sh(coefficients, [8, 2, 3]), [.2, .5, .8])
        self.assertGreater(appearance.evaluate_sh([[4, 0, 0]], [0, 0, 1])[0], 1)
        self.assertEqual(appearance.evaluate_sh([[4, 0, 0]], [0, 0, 1], clip=True)[0], 1)

    def test_rejects_invalid_directions_and_layout(self):
        for direction in ([0, 0, 0], [1, math.nan, 0], [1, 2]):
            with self.assertRaises(ValueError): appearance.real_sh_basis(direction)
        with self.assertRaises(ValueError): appearance.real_sh_basis([1, 0, 0], 4)
        with self.assertRaises(ValueError): appearance.evaluate_sh(np.ones((5, 3)), [1, 0, 0])


class PixelTests(unittest.TestCase):
    def test_box_quadrature_converges_to_independent_erf_integral(self):
        pixels = np.array([[0, 0], [1, 0], [-1, 1], [2, 2]])
        center, sigma = [.37, -.22], [.19, .43]
        exact = appearance.axis_aligned_pixel_average(pixels, center, sigma)
        coarse = appearance.gaussian_pixel_average(pixels, center, np.diag(np.square(sigma)), 8)
        fine = appearance.gaussian_pixel_average(pixels, center, np.diag(np.square(sigma)), 128)
        self.assertLess(np.max(np.abs(fine - exact)), np.max(np.abs(coarse - exact)) / 100)
        np.testing.assert_allclose(fine, exact, atol=1e-5)

    def test_area_conservation_during_subpixel_translation(self):
        xx, yy = np.meshgrid(np.arange(-4, 5), np.arange(-4, 5))
        pixels = np.stack([xx, yy], axis=-1)
        expected = 2 * math.pi * .12 * .17
        exact_sums, point_sums = [], []
        for phase in np.linspace(0, 1, 11):
            exact_sums.append(appearance.axis_aligned_pixel_average(pixels, [phase, .2], [.12, .17]).sum())
            point_sums.append(appearance.gaussian_footprint(pixels, [phase, .2], np.diag([.12**2, .17**2])).sum())
        np.testing.assert_allclose(exact_sums, expected, atol=1e-14)
        self.assertGreater(np.ptp(point_sums), .4)

    def test_filter_preserves_continuous_mass_and_rotation(self):
        covariance = np.array([[.15, .07], [.07, .08]])
        result = appearance.filter_covariance(covariance)
        self.assertAlmostEqual(result["amplitude_scale"] * math.sqrt(np.linalg.det(result["covariance"])), math.sqrt(np.linalg.det(covariance)))
        rotation = np.array([[.6, -.8], [.8, .6]])
        rotated = appearance.filter_covariance(rotation @ covariance @ rotation.T)
        np.testing.assert_allclose(rotated["covariance"], rotation @ result["covariance"] @ rotation.T)
        self.assertAlmostEqual(rotated["amplitude_scale"], result["amplitude_scale"])
        unchanged = appearance.filter_covariance(covariance, 0)
        self.assertEqual(unchanged["amplitude_scale"], 1)

    def test_gaussian_filter_is_not_exact_box(self):
        covariance = np.eye(2) * .12**2
        filtered = appearance.filter_covariance(covariance)
        box = appearance.axis_aligned_pixel_average([0, 0], [0, 0], [.12, .12])
        gaussian = filtered["amplitude_scale"]
        self.assertGreater(abs(box - gaussian), .04)

    def test_invalid_covariance_and_sampling(self):
        for covariance in ([[1, 2], [2, 1]], [[0, 0], [0, 1]], [[1, 1], [0, 1]]):
            with self.assertRaises(ValueError): appearance.filter_covariance(covariance)
        with self.assertRaises(ValueError): appearance.filter_covariance(np.eye(2), -.1)
        with self.assertRaises(ValueError): appearance.gaussian_pixel_average([0, 0], [0, 0], np.eye(2), 1.5)


if __name__ == "__main__":
    unittest.main()
