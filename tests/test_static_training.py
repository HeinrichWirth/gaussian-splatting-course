"""Reference, derivative, optimizer-state and topology contracts for L01–L07."""
import copy
import json
import math
import unittest
import warnings

import numpy as np
import torch

from render_appearance import real_sh_basis
from render_scene import manual_scene, render_image
from static_losses import image_loss, ssim_statistics
from static_training import (GaussianModel, StaticTrainer, TrainingConfig,
                             gradient_check, render, sh_basis)


def example():
    scene = manual_scene()
    scene["splats"][0].update(center=[.13, -.09, 4], scales=[.6,.3,.2],
                             rotation_wxyz=[.9,.1,.2,.3], color_linear=[.8,.2,.1])
    scene["splats"][1].update(scales=[.7,.55,.3], color_linear=[.1,.3,.7])
    return scene


def frame(value=.6, identity="a"):
    return {"target_linear": np.full((7,9,3), value), "id":identity}


class StaticRenderTests(unittest.TestCase):
    def test_large_clipped_centers_cannot_poison_visible_image_or_gradients(self):
        for backend in ("dense", "tiled"):
            for mode in ("point", "gaussian"):
                for all_clipped in (False, True):
                    with self.subTest(backend=backend, mode=mode, all_clipped=all_clipped):
                        scene = example()
                        scene["splats"] = scene["splats"][:1]
                        if all_clipped:
                            scene["splats"] = []
                        baseline = GaussianModel.from_scene(scene, sh_degree=2, dtype=torch.float32)
                        clipped = copy.deepcopy(example()["splats"][1])
                        clipped.update(center=[1e10, -1e10, -4])
                        scene["splats"].append(clipped)
                        model = GaussianModel.from_scene(scene, sh_degree=2, dtype=torch.float32)
                        settings = dict(backend=backend, filter_mode=mode)
                        expected = render(baseline, **settings).image
                        actual = render(model, **settings).image
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        image_loss(actual, torch.full_like(actual, .6)).backward()
                        if not all_clipped:
                            image_loss(expected, torch.full_like(expected, .6)).backward()
                        for name, parameter in model.named_parameters():
                            if parameter.grad is None:
                                continue
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                            torch.testing.assert_close(parameter.grad[-1], torch.zeros_like(parameter.grad[-1]), rtol=0, atol=0)
                            if not all_clipped:
                                reference = dict(baseline.named_parameters())[name].grad
                                if reference is not None:
                                    torch.testing.assert_close(parameter.grad[:-1], reference, rtol=1e-6, atol=1e-8)

    def test_empty_coverage_and_near_clipping_produce_zero_gradients(self):
        for backend, z, group, degree in [("tiled",4,"centers",-1),("dense",-4,"sh_coefficients",0)]:
            with self.subTest(backend=backend):
                scene=manual_scene()
                for splat in scene['splats']: splat['center']=[1000,0,z]
                trainer=StaticTrainer(GaussianModel.from_scene(scene,sh_degree=degree),
                                      TrainingConfig(backend=backend,train_groups=(group,)))
                before=getattr(trainer.model,group).detach().clone()
                result=trainer.step([frame(0)])
                self.assertAlmostEqual(result['loss'],1)
                self.assertEqual(result['gradient_norms'][group],0)
                torch.testing.assert_close(getattr(trainer.model,group),before,rtol=0,atol=0)
                self.assertEqual(float(trainer.optimizer.state[getattr(trainer.model,group)]['step']),1)

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_sh_polynomials_match_reference_including_poles(self):
        directions = np.array([[1,2,3],[-2,.3,-1],[0,0,1],[0,0,-1]])
        for degree in range(4):
            got = sh_basis(torch.tensor(directions, dtype=torch.float64), degree).numpy()
            np.testing.assert_allclose(got, real_sh_basis(directions,degree), atol=1e-15)

    def test_dense_matches_s06_for_rotation_camera_sh_and_filter(self):
        scene = example()
        angle = .13
        scene["camera"].update(center=[.2,-.1,0], world_to_camera=[
            [math.cos(angle),0,math.sin(angle)],[0,1,0],[-math.sin(angle),0,math.cos(angle)]])
        for degree in (-1,0,3):
            model = GaussianModel.from_scene(scene,degree)
            if degree > 0:
                with torch.no_grad():
                    model.sh_coefficients[:,1:] = torch.linspace(-.04,.04,90).reshape(2,15,3)
            for mode in ("point","gaussian"):
                got = render(model,filter_mode=mode).image.detach().numpy()
                expected = render_image(model.scene(),mode)["linear"]
                np.testing.assert_allclose(got,expected,atol=2e-15,rtol=2e-15)

    def test_clipped_and_empty_scenes_leave_background(self):
        scene = example()
        for splat in scene["splats"]:
            splat["center"][2] = -3
        model = GaussianModel.from_scene(scene)
        got = render(model)
        np.testing.assert_array_equal(got.image.detach().numpy(),np.ones((7,9,3)))
        self.assertEqual(got.work["valid_splats"],0)
        scene["splats"] = []
        model = GaussianModel.from_scene(scene)
        self.assertEqual(tuple(render(model).image.shape),(7,9,3))

    def test_every_parameter_family_has_a_nonzero_checked_derivative(self):
        model = GaussianModel.from_scene(example())
        reports = gradient_check(model,frame())
        active = {r["group"] for r in reports if r["active"]}
        self.assertEqual(active,{"centers","log_scales","quaternions","opacity_logits","color_logits"})
        self.assertLess(max(r["absolute_error"] for r in reports),2e-8)
        model.sh_degree=3
        with torch.no_grad():
            model.sh_coefficients[:,1:] = .04
        reports = gradient_check(model,frame(),filter_mode="gaussian")
        self.assertTrue(next(r for r in reports if r["group"]=="sh_coefficients")["active"])
        self.assertLess(max(r["absolute_error"] for r in reports),2e-8)

    def test_tiled_without_approximations_preserves_image_and_gradient(self):
        model = GaussianModel.from_scene(example(),sh_degree=2)
        a = render(model)
        loss_a=image_loss(a.image,frame()["target_linear"])
        ga = torch.autograd.grad(loss_a,tuple(model.parameters()),allow_unused=True)
        b = render(model,backend="tiled",tile_size=3,support_sigma=None,early_threshold=0)
        gb = torch.autograd.grad(image_loss(b.image,frame()["target_linear"]),tuple(model.parameters()),allow_unused=True)
        torch.testing.assert_close(a.image,b.image,atol=1e-15,rtol=1e-14)
        for va,vb in zip(ga,gb):
            if va is not None:
                torch.testing.assert_close(va,vb,atol=1e-14,rtol=1e-12)

    def test_cutoff_reduces_work_with_measured_image_error(self):
        scene=example()
        scene["image_size_px"]=[41,31]
        model=GaussianModel.from_scene(scene)
        dense=render(model)
        tiled=render(model,backend="tiled",tile_size=4,support_sigma=4,early_threshold=0)
        self.assertLess(tiled.work["pixel_splat_pairs"],dense.work["pixel_splat_pairs"])
        self.assertGreater(float((dense.image-tiled.image).detach().abs().max()),0)
        self.assertLess(float((dense.image-tiled.image).detach().abs().max()),2*math.exp(-8))

    def test_early_exit_skips_evaluations_and_exposes_approximation(self):
        scene=example()
        scene["image_size_px"]=[1,1]
        scene["camera"]["intrinsics"]=[8,8,0,0]
        scene["splats"]=[]
        for i in range(12):
            s=copy.deepcopy(example()["splats"][0])
            s.update(id=str(i),center=[0,0,4+i*.1],opacity=.9)
            scene["splats"].append(s)
        model=GaussianModel.from_scene(scene)
        exact=render(model)
        fast=render(model,backend="tiled",support_sigma=None,early_threshold=1e-3)
        self.assertLess(fast.work["pixel_splat_pairs"],exact.work["pixel_splat_pairs"])
        self.assertLess(float((fast.image-exact.image).detach().abs().max()),1e-3)

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "Intel XPU is unavailable")
    def test_xpu_forward_backward_matches_cpu_without_fallback(self):
        scene=example()
        scene["image_size_px"]=[16,12]
        original=copy.deepcopy(scene["splats"][0])
        scene["splats"]=[]
        for i in range(8):
            row=copy.deepcopy(original)
            row.update(id=str(i),center=[.02*i,0,4+.03*i])
            scene["splats"].append(row)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            for backend in ("dense","tiled"):
                results=[]
                for device in ("cpu","xpu"):
                    model=GaussianModel.from_scene(scene,sh_degree=1,dtype=torch.float32,device=device)
                    image=render(model,backend=backend,tile_size=8).image
                    image_loss(image,torch.full_like(image,.6)).backward()
                    if device=="xpu":torch.xpu.synchronize()
                    results.append((image.detach().cpu(),
                        {name:p.grad.detach().cpu() for name,p in model.named_parameters() if p.grad is not None}))
                torch.testing.assert_close(results[0][0],results[1][0],atol=8e-7,rtol=2e-6)
                self.assertEqual(set(results[0][1]),set(results[1][1]))
                for name,grad in results[0][1].items():
                    torch.testing.assert_close(grad,results[1][1][name],atol=2e-7,rtol=2e-4)
        self.assertFalse(any("fallback" in str(w.message).lower() for w in captured))


class LossAndStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_ssim_statistics_match_manual_weighted_population_moments(self):
        p=np.array([[.1,.4,.8],[.3,.5,.7],[.2,.6,.9]])
        q=p*.8+.05
        a=torch.tensor(np.repeat(p[:,:,None],3,axis=2),dtype=torch.float64,requires_grad=True)
        b=torch.tensor(np.repeat(q[:,:,None],3,axis=2),dtype=torch.float64)
        s=ssim_statistics(a,b,3,1.)
        weights=s["weights"].numpy()
        mp,mq=(p*weights).sum(),(q*weights).sum()
        vp,vq=((p-mp)**2*weights).sum(),((q-mq)**2*weights).sum()
        covariance=((p-mp)*(q-mq)*weights).sum()
        expected=(2*mp*mq+.0001)*(2*covariance+.0009)/((mp*mp+mq*mq+.0001)*(vp+vq+.0009))
        self.assertAlmostEqual(float(s["map"].detach()[0,0,0]),expected,14)
        s["map"].sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertAlmostEqual(float(image_loss(a,a.detach(),"ssim").detach()),0,14)

    def test_loss_gradient_matches_central_difference(self):
        a=torch.linspace(.1,.9,5*5*3,dtype=torch.float64).reshape(5,5,3).requires_grad_()
        b=a.detach().flip(0)*.8
        for kind in ("mse","l1","ssim","mixed"):
            a.grad=None
            loss=image_loss(a,b,kind,window_size=3)
            loss.backward()
            actual=float(a.grad[2,2,1]);base=float(a.detach()[2,2,1]);epsilon=1e-6
            with torch.no_grad():
                a[2,2,1]=base+epsilon;plus=float(image_loss(a,b,kind,window_size=3))
                a[2,2,1]=base-epsilon;minus=float(image_loss(a,b,kind,window_size=3))
                a[2,2,1]=base
            self.assertAlmostEqual(actual,(plus-minus)/(2*epsilon),8)

    def test_adam_first_two_steps_match_scalar_formula(self):
        model=GaussianModel.from_scene(example())
        trainer=StaticTrainer(model,TrainingConfig(train_groups=("opacity_logits",),rates={"opacity_logits":.012}))
        p=model.opacity_logits
        initial=p.detach().clone();m=torch.zeros_like(p);v=torch.zeros_like(p)
        for step in (1,2):
            p.grad=None
            image_loss(render(model).image,frame()["target_linear"]).backward()
            grad=p.grad.detach().clone()
            m=.9*m+.1*grad;v=.999*v+.001*grad.square()
            expected=initial-.012*(m/(1-.9**step))/((v/(1-.999**step)).sqrt()+1e-8)
            trainer.step([frame()])
            torch.testing.assert_close(p,expected,rtol=1e-13,atol=1e-14)
            initial=expected

    def test_multicamera_freezing_and_training_reduces_loss(self):
        model=GaussianModel.from_scene(example())
        original=model.centers.detach().clone()
        trainer=StaticTrainer(model,TrainingConfig(train_groups=("color_logits","opacity_logits"),batch_size=2))
        frames=[frame(.55,"a"),frame(.65,"b")]
        frames[1]["camera"]=copy.deepcopy(model.template["camera"])
        frames[1]["camera"]["center"]=[.2,0,0]
        first=trainer.step(frames)["loss"]
        for _ in range(29): last=trainer.step(frames)["loss"]
        self.assertLess(last,first)
        torch.testing.assert_close(model.centers,original,rtol=0,atol=0)

    def test_checkpoint_resume_is_exact_through_topology_and_schedule(self):
        for dtype in (torch.float32,torch.float64):
            c=TrainingConfig(schedule_steps=7,final_rate_factor=.2,density_every=2,density_start=2,density_stop=6,
                             density_gradient=0,density_max_new=1,density_split_scale=.4,max_splats=8)
            trainer=StaticTrainer(GaussianModel.from_scene(example(),sh_degree=1,dtype=dtype),c)
            frames=[frame(.5,"a"),frame(.7,"b"),dict(frame(.9,"heldout"),split="test")]
            for _ in range(3):trainer.step(frames)
            checkpoint=json.loads(json.dumps(trainer.checkpoint(),allow_nan=False))
            resumed=StaticTrainer.from_checkpoint(checkpoint)
            for _ in range(4):
                ra,rb=trainer.step(frames),resumed.step(frames)
                self.assertEqual(ra["frame_ids"],rb["frame_ids"])
                self.assertEqual(ra["loss"],rb["loss"])
                self.assertNotIn("heldout",ra["frame_ids"])
            self.assertEqual(trainer.checkpoint(),resumed.checkpoint())

    def test_topology_keeps_survivor_moments_and_zeros_new_rows(self):
        trainer=StaticTrainer(GaussianModel.from_scene(example()))
        trainer.step([frame()])
        before=trainer.checkpoint()
        event=trainer.topology(clone=[0],split=[1])
        self.assertEqual(event["source_rows"],[0,0,1,1])
        self.assertEqual(trainer.model.count,4)
        after=trainer.checkpoint()
        for name,state in after["optimizer"].items():
            if not state:continue
            self.assertEqual(state["step"],before["optimizer"][name]["step"])
            np.testing.assert_array_equal(state["exp_avg"][0],before["optimizer"][name]["exp_avg"][0])
            np.testing.assert_array_equal(np.array(state["exp_avg"])[1:],0)
            np.testing.assert_array_equal(np.array(state["exp_avg_sq"])[1:],0)
        trainer.step([frame()])
        trainer.topology(prune=[0,2])
        self.assertEqual(trainer.model.count,2)
        self.assertEqual(len(trainer.optimizer.state),5)
        trainer.step([frame()])

    def test_opacity_reset_resets_only_changed_rows(self):
        scene=example();scene["splats"][1]["opacity"]=.01
        trainer=StaticTrainer(GaussianModel.from_scene(scene))
        trainer.step([frame()])
        p=trainer.model.opacity_logits
        old=trainer.optimizer.state[p]["exp_avg"].clone()
        event=trainer.reset_opacity(.1)
        self.assertEqual(event["rows"],[0])
        self.assertEqual(float(trainer.optimizer.state[p]["exp_avg"][0]),0)
        self.assertEqual(float(trainer.optimizer.state[p]["exp_avg"][1]),float(old[1]))
        self.assertAlmostEqual(float(p.detach().sigmoid()[0]),.1,14)

    def test_density_prunes_but_keeps_one_if_all_opacities_are_small(self):
        trainer=StaticTrainer(GaussianModel.from_scene(example()),TrainingConfig(prune_opacity=.9))
        event=trainer.densify()
        self.assertEqual(event["after"],1)
        self.assertEqual(len(event["pruned"]),1)


if __name__ == "__main__":
    unittest.main()
