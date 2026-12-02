import copy
import json
import unittest
from pathlib import Path
import numpy as np
from render_scene import (manual_scene, pixel_ledger, render_image, pixel_average,
                          scene_dumps, scene_loads, validate_scene, scene_from_sfm)


class ForwardRenderer(unittest.TestCase):
    def test_complete_manual_pixel_and_neighbor(self):
        scene = manual_scene()
        center = pixel_ledger(scene, [4, 3])
        np.testing.assert_allclose(center['color_linear'], [.75, .25, .5], atol=1e-14)
        np.testing.assert_allclose(center['color_srgb'], [.8808250210902997, .5370987304831942, .7353569830524495])
        a = .5 * np.exp(-.5)
        np.testing.assert_allclose(pixel_ledger(scene, [5, 3])['color_linear'],
                                   [a+(1-a)**2, (1-a)**2, 1-a])
        image = render_image(scene)['linear']
        for x, y in [(0, 0), (4, 3), (5, 3), (8, 6)]:
            np.testing.assert_allclose(image[y, x], pixel_ledger(scene, [x, y])['color_linear'])
        self.assertAlmostEqual(center['weight_sum'], 1)

    def test_camera_motion_changes_projection_and_actual_color(self):
        scene = manual_scene()
        scene['camera']['center'][0] = .5
        r = pixel_ledger(scene, [4, 3])
        np.testing.assert_allclose([l['center_px'] for l in r['layers']], [[3, 3], [10/3, 3]])
        np.testing.assert_allclose(r['layers'][0]['covariance_px2'], [[1.00390625, 0], [0, 1]])
        np.testing.assert_allclose(r['color_linear'], [.7212169460311526, .4173610314930316, .696144085461879])

    def test_depth_order_and_ties(self):
        scene = manual_scene(); scene['splats'][0]['center'][2] = 7
        r = pixel_ledger(scene, [4, 3])
        self.assertEqual([l['id'] for l in r['layers']], ['blue', 'red'])
        np.testing.assert_allclose(r['color_linear'], [.5, .25, .75])
        scene['splats'][0]['center'][2] = 6
        self.assertEqual([l['id'] for l in pixel_ledger(scene, [4, 3])['layers']], ['red', 'blue'])

    def test_offscreen_tail_is_not_culled_and_near_center_is(self):
        scene = manual_scene(); scene['splats'] = scene['splats'][:1]
        scene['splats'][0]['center'][0] = -2.5
        r = pixel_ledger(scene, [0, 3])
        self.assertLess(r['layers'][0]['center_px'][0], -.5)
        self.assertGreater(r['layers'][0]['alpha'], 0)
        scene['splats'][0]['center'][2] = .01
        r = pixel_ledger(scene, [0, 3])
        np.testing.assert_equal(r['color_linear'], [1, 1, 1])
        self.assertEqual(len(r['clipped']), 1)

    def test_roundtrip_normalization_validation(self):
        scene = manual_scene(); scene['splats'][0]['rotation_wxyz'] = [2, 0, 0, 0]
        restored = scene_loads(scene_dumps(scene))
        np.testing.assert_allclose(render_image(scene)['linear'], render_image(restored)['linear'])
        self.assertEqual(scene['splats'][0]['rotation_wxyz'][0], 2)
        for key, value in [('opacity', 1.1), ('scales', [1, 0, 1]), ('rotation_wxyz', [0]*4)]:
            bad = copy.deepcopy(scene); bad['splats'][0][key] = value
            with self.assertRaises(ValueError): validate_scene(bad)
        bad = copy.deepcopy(scene); bad['color_space'] = 'srgb'
        with self.assertRaises(ValueError): validate_scene(bad)

    def test_sh_uses_world_camera_to_splat_direction(self):
        scene = manual_scene(); scene['splats'] = scene['splats'][:1]
        scene['splats'][0]['opacity'] = 1
        scene['splats'][0]['sh_coefficients'] = [[0, 0, 0], [0, 0, 0], [.5, 0, 0], [0, 0, 0]]
        r = pixel_ledger(scene, [4, 3])
        self.assertAlmostEqual(r['color_linear'][0], .5+.5*np.sqrt(3/(4*np.pi)))
        scene['splats'][0]['sh_coefficients'][0][0] = 100
        r = pixel_ledger(scene, [4, 3])
        self.assertGreater(r['layers'][0]['raw_color_linear'][0], 1)
        self.assertEqual(r['color_linear'][0], 1)

    def test_pixel_area_is_average_of_composited_samples(self):
        scene = manual_scene()
        result = render_image(scene, 'box', samples=16)['linear'][3, 4]
        np.testing.assert_allclose(result, pixel_average(scene, [4, 3], 16))
        self.assertGreater(np.linalg.norm(result-render_image(scene)['linear'][3, 4]), .05)
        # Correlated overlapping footprints: averaging individual alphas then
        # compositing loses the covariance term E[a*b] - E[a]*E[b].
        o = (np.arange(16)+.5)/16-.5
        alpha = np.mean([.5*np.exp(-.5*(x*x+y*y)) for x in o for y in o])
        wrong_green = (1-alpha)**2
        self.assertGreater(abs(result[1]-wrong_green), 1e-5)
        with self.assertRaises(ValueError): render_image(scene, 'box', samples=0)

    def test_sfm_handoff_preserves_pose_and_half_pixel_resize(self):
        source = json.loads((Path(__file__).resolve().parents[1]/'data/sfm-example/scene.json').read_text())
        scene = scene_from_sfm(source, width=96, max_points=256)
        self.assertEqual(scene['image_size_px'], [96,64])
        self.assertEqual(len(scene['splats']), 256)
        self.assertEqual(scene_from_sfm(source, width=100)['image_size_px'], [100,67])
        self.assertEqual(scene['provenance']['kind'], 'untrained-sfm-preview')
        self.assertEqual(scene['camera']['center'], source['views'][0]['camera_to_world']['C'])
        np.testing.assert_allclose(scene['camera']['intrinsics'][2:], [47.5,31.5])
        ids = {str(p['id']):p for p in source['points']}
        for s in scene['splats']: self.assertEqual(s['center'], ids[s['id']]['xyz'])
        self.assertTrue(np.isfinite(render_image(scene)['linear']).all())
        bad = copy.deepcopy(source); bad['cameras'][0]['distortion']['k1'] = .1
        with self.assertRaises(ValueError): scene_from_sfm(bad)

    def test_empty_scene_roundtrip_is_background(self):
        scene = manual_scene(); scene['splats'] = []
        restored = scene_loads(scene_dumps(scene))
        np.testing.assert_allclose(render_image(restored)['linear'], np.ones((7,9,3)))
        self.assertEqual(pixel_ledger(restored, [4,3])['layers'], [])


if __name__ == '__main__': unittest.main()
