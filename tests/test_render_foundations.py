"""Hand calculations, invariants and scene round trips for S01–S03."""
import copy
import math
import unittest

import numpy as np

import render_foundations as rf
from camera_math import linear_to_srgb, srgb_to_linear


class GaussianTests(unittest.TestCase):
    def test_one_dimensional_operations_and_inverse(self):
        trace = rf.gaussian_trace(4, 2, 2)
        self.assertEqual([trace[k] for k in ('delta', 'relative', 'squared', 'exponent')], [2, 1, 1, -.5])
        self.assertAlmostEqual(trace['weight'], .6065306597126334)
        for sigma in (.1, 1, 7):
            for weight in (.01, .5, 1):
                radius = rf.gaussian_radius(weight, sigma)
                self.assertAlmostEqual(rf.gaussian_1d(3 + radius, 3, sigma), weight)
                self.assertAlmostEqual(rf.gaussian_1d(3 - radius, 3, sigma), weight)
        self.assertAlmostEqual(2 * rf.gaussian_radius(.5, 2), 4.709640090061899)

    def test_units_and_peak_are_not_probability_normalization(self):
        np.testing.assert_allclose(rf.gaussian_1d([0, 4, 6], 2, 2), rf.gaussian_1d([0, 400, 600], 200, 200))
        self.assertEqual(rf.gaussian_1d(2, 2, .01), 1)
        self.assertEqual(rf.gaussian_1d(1e200), 0)
        for sigma in (0, -1, math.nan, math.inf, True, '2'):
            with self.assertRaises(ValueError):
                rf.gaussian_1d(0, sigma=sigma)
        for weight in (0, -1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                rf.gaussian_radius(weight)

    def test_samples_rotation_and_direct_quadratic_form_agree(self):
        points = np.array([[-2,-1],[-2,1],[2,-1],[2,1]], dtype=float)
        np.testing.assert_allclose(rf.covariance_from_samples(points)['covariance'], [[4,0],[0,1]])
        r = np.array([[1,-1],[1,1]]) / math.sqrt(2)
        samples = rf.covariance_from_samples(points @ r.T + [3,4])
        np.testing.assert_allclose(samples['mean'], [3,4])
        sigma = rf.covariance_2d([2,1],45)
        np.testing.assert_allclose(samples['covariance'], sigma)
        np.testing.assert_allclose(sigma, [[2.5,1.5],[1.5,2.5]])
        trace = rf.gaussian_2d_trace([2,0], [0,0], sigma)
        self.assertAlmostEqual(trace['determinant'],4)
        np.testing.assert_allclose(trace['inverse'],[[.625,-.375],[-.375,.625]])
        self.assertAlmostEqual(trace['squared'],2.5)
        self.assertAlmostEqual(trace['weight'], .2865047968601901)
        np.testing.assert_allclose(rf.gaussian_2d(points @ r.T, [0,0],sigma), rf.gaussian_2d(points))
        np.testing.assert_allclose(rf.covariance_2d([2,2],13), rf.covariance_2d([2,2],79),atol=1e-14)

    def test_covariance_validation_rejects_degenerate_and_indefinite_shapes(self):
        for matrix in ([[1,2],[2,1]], [[1,1],[1,1]], [[1,0],[1,1]], [[1,0],[0,math.inf]], [[0,0],[0,0]]):
            with self.assertRaises(ValueError):
                rf.gaussian_2d([1,0], covariance=matrix)
        collinear = rf.covariance_from_samples([[-1,-1],[1,1]])['covariance']
        with self.assertRaises(ValueError):
            rf.gaussian_2d([0,0],covariance=collinear)


class CompositingTests(unittest.TestCase):
    def test_manual_order_background_and_linear_light(self):
        first=rf.composite_front_to_back([[1,0,0],[0,0,1]],[.5,.25],[1,1,1])
        np.testing.assert_allclose(first['color_linear'],[.875,.375,.5])
        np.testing.assert_allclose([x['effective_weight'] for x in first['layers']],[.5,.125])
        self.assertEqual(first['transmittance'],.375)
        self.assertEqual(first['weight_sum'],1)
        reverse=rf.composite_front_to_back([[0,0,1],[1,0,0]],[.25,.5],[1,1,1])
        np.testing.assert_allclose(reverse['color_linear'],[.75,.375,.625])
        self.assertEqual(reverse['transmittance'], first['transmittance'])
        self.assertAlmostEqual(linear_to_srgb(.5),.7353569830524495)
        self.assertAlmostEqual(srgb_to_linear(.5),.21404114048223255)

    def test_random_layers_equal_back_to_front_recursion(self):
        rng=np.random.default_rng(61)
        for count in (0,1,3,37):
            colors=rng.random((count,3)); alphas=rng.random(count); background=rng.random(3)
            expected=background.copy()
            for color,alpha in reversed(list(zip(colors,alphas))):
                expected=alpha*color+(1-alpha)*expected
            actual=rf.composite_front_to_back(colors,alphas,background)
            np.testing.assert_allclose(actual['color_linear'],expected,atol=1e-14)
            self.assertAlmostEqual(actual['weight_sum'],1)
        self.assertEqual(rf.composite_front_to_back([[1,0,0],[0,0,1]],[1,1])['color_linear'],[1,0,0])
        for colors,alphas in [([[1,0,0]],[1.01]), ([[1,0,0]],[]), ([[1,-.1,0]],[.5]), ([[1,0,0]],[[.5]])]:
            with self.assertRaises(ValueError):
                rf.composite_front_to_back(colors,alphas)

    def test_scene_json_pixel_and_image_share_conventions(self):
        scene=dict(format=rf.FLAT_FORMAT,size_px=[5,4],background_linear=[1,1,1],layers=[
            dict(name='Red',center_px=[2,1],scales_px=[2,1],angle_deg=45,color_linear=[1,0,0],opacity=.5),
            dict(name='Blue',center_px=[2,1],scales_px=[1,2],angle_deg=0,color_linear=[0,0,1],opacity=.25)])
        restored=rf.flat_scene_loads(rf.flat_scene_dumps(scene))
        self.assertEqual(restored,scene)
        rendered=rf.flat_scene_image(restored)
        np.testing.assert_allclose(rendered[1,2],[.875,.375,.5])
        np.testing.assert_allclose(rendered[0,3],rf.flat_scene_pixel(restored,[3,0])['color_linear'])
        restored['layers'][0]['center_px'][0]=99
        self.assertEqual(scene['layers'][0]['center_px'][0],2)
        for field,value in [('format','gs-course-scene-v1'),('size_px',[4.5,4]),('background_linear',[2,0,0])]:
            bad=copy.deepcopy(scene);bad[field]=value
            with self.assertRaises(ValueError):rf.validate_flat_scene(bad)
        with self.assertRaises(ValueError):rf.flat_scene_loads('{"format":"a","format":"b"}')

    def test_white_compositing_remains_encodable_after_roundoff(self):
        alphas=np.random.default_rng(432).random(256)
        result=rf.composite_front_to_back(np.ones((256,3)),alphas,[1,1,1])
        np.testing.assert_allclose(linear_to_srgb(result['color_linear']),[1,1,1])


if __name__ == '__main__':
    unittest.main()
