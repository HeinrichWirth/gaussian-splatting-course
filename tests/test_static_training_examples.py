import copy
import unittest
import numpy as np
from static_training_examples import (loss_trace, density_scene, density_change,
    density_profile, screen_gradient_stats, raster_scene, raster_image, backward_layers)


class LearningMechanisms(unittest.TestCase):
    def test_ssim_gradient_matches_independent_perturbation(self):
        a=np.array([.2,.55,.7]);b=np.array([.1,.5,.9]);weights=[1,2,1]
        result=loss_trace(a,b,weights)
        for i in range(3):
            delta=np.eye(3)[i]*1e-6
            numeric=(loss_trace(a+delta,b,weights)['ssim']-loss_trace(a-delta,b,weights)['ssim'])/2e-6
            self.assertAlmostEqual(result['ssim_gradient'][i],numeric,places=8)
        self.assertAlmostEqual(loss_trace(b,b)['ssim'],1)

    def test_topology_preserves_survivor_moments_but_new_rows_start_at_zero(self):
        original=density_scene();changed=density_change(original,'split')
        self.assertEqual(original[0]['id'],'broad')
        self.assertEqual(changed[0],original[1])
        self.assertEqual(changed[1],original[2])
        self.assertEqual([v['m'] for v in changed[2:]],[0,0])
        self.assertEqual([v['v'] for v in changed[2:]],[0,0])
        clone=density_change(original[:1],'clone')
        self.assertAlmostEqual(density_profile(clone,[0])[0],.84)
        self.assertAlmostEqual(density_profile(original[:1],[0])[0],.6)
        self.assertTrue(np.all(screen_gradient_stats(original)['mean_magnitude']>=0))
        reset=density_change(original,'reset')
        self.assertEqual(reset[2],original[2])
        self.assertEqual((reset[0]['opacity'],reset[0]['m'],reset[0]['v']),(.01,0,0))

    def test_backward_alpha_includes_every_later_layer_and_background(self):
        result=backward_layers([[1,0,0],[0,0,1]],[.5,.5],[1,1,1])
        np.testing.assert_allclose(result['color'],[.75,.25,.5])
        np.testing.assert_allclose(result['alpha_derivatives'],[[.5,-.5,-1],[-.5,-.5,0]])

    def test_tiled_raster_is_exact_without_approximations_and_gradient_matches(self):
        scene=raster_scene();target_scene=copy.deepcopy(scene);target_scene[0]['x']+=.7
        target=raster_image(target_scene)['image']
        reference=raster_image(scene,tile_size=32,target=target)
        tiled=raster_image(scene,tile_size=4,target=target)
        np.testing.assert_array_equal(reference['image'],tiled['image'])
        self.assertAlmostEqual(reference['center_gradient'],tiled['center_gradient'],places=12)
        plus=copy.deepcopy(scene);minus=copy.deepcopy(scene)
        plus[0]['x']+=1e-5;minus[0]['x']-=1e-5
        loss=lambda s:np.mean((raster_image(s)['image']-target)**2)
        numeric=(loss(plus)-loss(minus))/2e-5
        self.assertAlmostEqual(reference['center_gradient'],numeric,places=10)
        fast=raster_image(scene,cutoff=.001,stop=.001,target=target)
        self.assertLess(fast['evaluations'],reference['evaluations'])
        self.assertLess(np.max(abs(fast['image']-reference['image'])),.01)

    def test_device_benchmark_records_identical_input_and_active_derivatives(self):
        from scripts.benchmark_static_render import benchmark, digest
        from render_scene import manual_scene
        scene=manual_scene()
        for splat in scene['splats']:
            splat['color_linear']=[.3,.4,.6]
        original=copy.deepcopy(scene)
        report=benchmark(scene,repeats=1,warmup=0,dtype='float32')
        self.assertEqual(scene,original)
        self.assertEqual(report['scene_sha256'],digest(scene))
        self.assertEqual(report['status'],'completed')
        self.assertLess(report['against_cpu_float64_dense']['max_rgb_error'],1e-5)
        gradients=report['against_cpu_float64_dense']['gradients']
        for group in ['centers','log_scales','opacity_logits','sh_coefficients']:
            self.assertTrue(gradients[group]['active'])
            self.assertTrue(np.isfinite(gradients[group]['max_absolute_error']))
        self.assertEqual(report['against_same_dtype_cpu_backend']['max_rgb_error'],0)
        self.assertGreater(report['timing']['total']['median_seconds'],0)


if __name__=='__main__': unittest.main()
