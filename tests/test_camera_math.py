"""Camera calculations checked against geometry, limiting cases and statistics."""
import math
import unittest

import numpy as np

import camera_math as camera


class SamplingTests(unittest.TestCase):
    def test_sensor_pitch_and_resolution(self):
        self.assertEqual(camera.sensor_sampling(36, 6000), {"pitch_mm": .006, "pitch_um": 6})
        self.assertEqual(camera.sensor_sampling(36, 3000)["pitch_um"], 12)

    def test_aliasing_and_area_average_have_different_outcomes(self):
        # Eight full stripe periods fall inside eight pixels. Center samples
        # all see a dark trough; averaging each whole pixel yields mid-gray.
        np.testing.assert_allclose(camera.sample_stripes(8, 8, integrate=False), 0, atol=1e-14)
        np.testing.assert_allclose(camera.sample_stripes(8, 8, integrate=True), .5, atol=1e-14)
        np.testing.assert_allclose(camera.sample_stripes(8, 8, .5, False), 1, atol=1e-14)
        np.testing.assert_allclose(camera.sample_stripes(8, 8, .5, True), .5, atol=1e-14)

    def test_box_stripes_use_exact_bright_area(self):
        np.testing.assert_allclose(camera.sample_box_stripes(8, 8), .5)
        np.testing.assert_array_equal(camera.sample_box_stripes(8, 8, integrate=False), 0)
        np.testing.assert_array_equal(camera.sample_box_stripes(16, 3, .17, False),
                                      camera.sample_box_stripes(16, 35, .17, False))
        self.assertGreater(np.max(np.abs(camera.sample_box_stripes(16, 3, .17) - camera.sample_box_stripes(16, 35, .17))), .4)


class LensTests(unittest.TestCase):
    def test_field_of_view_and_crop(self):
        self.assertAlmostEqual(camera.field_of_view(18, 36), 90)
        self.assertAlmostEqual(camera.field_width(50, 36, 2), 1.44)
        self.assertAlmostEqual(camera.field_width(50, 18, 2), .72)
        self.assertAlmostEqual(camera.field_of_view(50, 18), camera.field_of_view(100, 36))

    def test_thin_lens_and_defocus_in_units(self):
        self.assertAlmostEqual(camera.image_distance(50, 2), 2000 / 39)
        self.assertEqual(camera.image_distance(50, math.inf), 50)
        self.assertEqual(camera.defocus_circle(50, 4, 2, 2)["diameter_mm"], 0)
        disc = camera.defocus_circle(50, 4, 2, 1, 6)
        # v_focus=2000/39 mm; v_object=1000/19 mm; c=25/78 mm.
        self.assertAlmostEqual(disc["aperture_mm"], 12.5)
        self.assertAlmostEqual(disc["diameter_mm"], 25 / 78)
        self.assertAlmostEqual(disc["diameter_px"], (25 / 78) / .006)
        self.assertAlmostEqual(camera.defocus_circle(50, 8, 2, 1)["diameter_mm"], disc["diameter_mm"] / 2)

    def test_depth_limits_reproduce_the_selected_tolerance(self):
        for focal, aperture, focus, tolerance in [(50, 4, 2, .03), (35, 8, 5, .02)]:
            limits = camera.depth_of_field(focal, aperture, focus, tolerance)
            self.assertLess(limits["near_m"], focus)
            self.assertGreater(limits["far_m"], focus)
            for distance in limits.values():
                self.assertAlmostEqual(camera.defocus_circle(focal, aperture, focus, distance)["diameter_mm"], tolerance)
        distant = camera.depth_of_field(50, 8, math.inf, .03)
        self.assertEqual(distant["far_m"], math.inf)
        self.assertAlmostEqual(camera.defocus_circle(50, 8, math.inf, distant["near_m"])["diameter_mm"], .03)


class ExposureTests(unittest.TestCase):
    def test_exposure_reciprocity(self):
        self.assertEqual(camera.exposure_ratio(.01, 4), 1)
        self.assertEqual(camera.exposure_ratio(.04, 8), 1)
        self.assertEqual(camera.exposure_ratio(.02, 4), 2)
        self.assertEqual(camera.exposure_ratio(0, 4), 0)

    def test_motion_blur_and_readout_are_separate(self):
        self.assertEqual(camera.motion_blur(400, 1 / 100), 4)
        self.assertEqual(camera.motion_blur(-400, 1 / 100), 4)
        self.assertEqual(camera.rolling_shutter_offset(400, .02, 1), 8)
        self.assertEqual(camera.rolling_shutter_offset(-400, .02, .5), -4)
        self.assertEqual(camera.rolling_shutter_offset(400, 0, 1), 0)
        self.assertEqual(camera.rolling_shutter_offset(0, .02, 1), 0)
        self.assertEqual(camera.motion_blur(0, .1), 0)

    def test_gain_adds_no_photons_and_clips_highlights(self):
        low = camera.sensor_signal(100, 3, 100)
        gain = camera.sensor_signal(100, 3, 400)
        light = camera.sensor_signal(400, 3, 100)
        self.assertEqual(low["expected_electrons"], gain["expected_electrons"])
        self.assertEqual(low["snr"], gain["snr"])
        self.assertEqual(gain["linear"], light["linear"])
        self.assertGreater(light["snr"], gain["snr"])
        self.assertAlmostEqual(low["total_noise_e"], math.sqrt(109))
        clipped = camera.sensor_signal(3000, 3, 400)
        self.assertFalse(clipped["well_clipped"])
        self.assertTrue(clipped["output_clipped"])
        self.assertEqual(clipped["linear"], 1)
        self.assertTrue(camera.sensor_signal(11000)["well_clipped"])

    def test_seeded_samples_keep_gain_separate_and_match_statistics(self):
        source = np.full((160, 160), 100.)
        one = camera.sample_sensor(source, seed=71)
        two = camera.sample_sensor(source, iso=200, seed=71)
        np.testing.assert_array_equal(one["electrons"], two["electrons"])
        np.testing.assert_allclose(two["linear"], 2 * one["linear"])
        self.assertLess(abs(one["electrons"].mean() - 100), .3)
        self.assertLess(abs(one["electrons"].var() - 109), 3)
        small = camera.sample_sensor(np.full((160, 160), 4.), read_noise_e=0, seed=31)["electrons"]
        self.assertLess(abs(small.mean() - 4), .08)
        self.assertLess(abs(small.var() - 4), .15)
        np.testing.assert_array_equal(camera.sample_sensor([[0, 0]], read_noise_e=0)["linear"], [[0, 0]])


class ColorTests(unittest.TestCase):
    def test_srgb_reference_and_round_trip(self):
        self.assertAlmostEqual(camera.linear_to_srgb(.18), .46135612950044164)
        self.assertAlmostEqual(camera.linear_to_srgb(.003), .03876)
        self.assertAlmostEqual(camera.srgb_to_linear(.5), .21404114048223255)
        values = np.linspace(0, 1, 1001)
        np.testing.assert_allclose(camera.srgb_to_linear(camera.linear_to_srgb(values)), values, atol=1e-14)
        # Mixing encoded black/white yields a different physical intensity.
        self.assertAlmostEqual(camera.linear_to_srgb(.5), .7353569830524495)

    def test_white_balance_is_linear_and_clipping_is_irreversible(self):
        adjusted = camera.white_balance([.1, .2, .4], [2, 1, .5])
        np.testing.assert_allclose(adjusted["linear"], [.2, .2, .2])
        clipped = camera.white_balance([.8, .4, .1], [2, 1, 1])
        np.testing.assert_allclose(clipped["unclipped"], [1.6, .4, .1])
        np.testing.assert_array_equal(clipped["clipped"], [True, False, False])
        self.assertEqual(clipped["linear"][0] / 2, .5)

    def test_invalid_inputs_are_not_silently_accepted(self):
        bad_calls = [lambda: camera.sensor_sampling(36, 2.5), lambda: camera.field_of_view(0, 36),
                     lambda: camera.image_distance(50, .01), lambda: camera.defocus_circle(50, 0, 2, 1),
                     lambda: camera.rolling_shutter_offset(10, .01, 1.1), lambda: camera.exposure_ratio(-1, 4),
                     lambda: camera.sensor_signal(-1), lambda: camera.sensor_signal(1, iso=0),
                     lambda: camera.sample_sensor([1, 2]), lambda: camera.sample_sensor([[1]], seed=-1),
                     lambda: camera.linear_to_srgb(1.1), lambda: camera.srgb_to_linear(float('nan')),
                     lambda: camera.white_balance([1, 1, 1], [1, -1, 1])]
        for call in bad_calls:
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
