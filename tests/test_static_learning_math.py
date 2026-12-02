import copy
import json
import unittest
import numpy as np
from render_foundations import flat_scene_loads, flat_scene_dumps, flat_scene_image
import static_learning_math as m


class FlatLearning(unittest.TestCase):
    def test_reverse_composition_matches_reference_and_perturbations(self):
        target=m.flat_target(8); scene=m.flat_initial(target,2,placement="random")
        result=m.flat_loss_gradient(scene,target)
        np.testing.assert_allclose(result["image"],flat_scene_image(scene),atol=2e-15)
        for i in range(2):
            for name,count in [("center_px",2),("scales_px",2),("color_linear",3),("opacity",1)]:
                for k in range(count):
                    plus,minus=copy.deepcopy(scene),copy.deepcopy(scene);eps=1e-5
                    if name=="opacity":
                        plus["layers"][i][name]+=eps;minus["layers"][i][name]-=eps;g=result["gradients"][i][name]
                    else:
                        plus["layers"][i][name][k]+=eps;minus["layers"][i][name][k]-=eps;g=result["gradients"][i][name][k]
                    fd=(m.flat_loss_gradient(plus,target)["loss"]-m.flat_loss_gradient(minus,target)["loss"])/(2*eps)
                    self.assertAlmostEqual(g,fd,delta=2e-9)

    def test_fit_improves_and_export_reopens_same_image(self):
        r=m.flat_fit(count=16,steps=60)
        self.assertLess(r["history"][-1]["loss"],r["history"][0]["loss"]*.75)
        scene=flat_scene_loads(flat_scene_dumps(r["scene"]))
        np.testing.assert_array_equal(flat_scene_image(scene),r["image"])

    def test_ray_ambiguity_is_broken_by_translated_camera(self):
        r=m.parameter_loss({"ray_scale":1.6})
        self.assertLess(r["per_camera"][0],1e-28)
        self.assertGreater(r["per_camera"][1],1e-5)

    def test_normalization_jacobian_matches_perturbations(self):
        u=np.array([2.,.1,-.2,1.]);r=m.parameter_trace(raw_quaternion=u);eps=1e-6
        for k in range(4):
            d=np.eye(4)[k]*eps
            fd=((u+d)/np.linalg.norm(u+d)-(u-d)/np.linalg.norm(u-d))/(2*eps)
            np.testing.assert_allclose(np.array(r["normalization_jacobian"])[:,k],fd,atol=2e-10)

    def test_hand_expanded_shape_paths_match_full_autograd(self):
        import torch
        import static_training as st
        expected={"scale":-.07636838993318114,"depth":.019092097483295285,
                  "rotation":.06572946582997506}
        for kind in expected:
            r=m.shape_backward_example(kind)
            model=st.GaussianModel.from_scene(r["scene"])
            if kind=="rotation":
                with torch.no_grad():model.quaternions[0]=torch.tensor(r["raw_quaternion"],dtype=model.dtype)
            loss=(st.render(model).image[3,5,0]-.6)**2
            loss.backward()
            p=getattr(model,r["group"]);index=tuple(r["index"])
            self.assertAlmostEqual(r["gradient"],expected[kind],delta=2e-14)
            self.assertAlmostEqual(p.grad[index].item(),r["gradient"],delta=2e-14)
            original=p[index].item();eps=1e-5
            with torch.no_grad():
                p[index]=original+eps;plus=((st.render(model).image[3,5,0]-.6)**2).item()
                p[index]=original-eps;minus=((st.render(model).image[3,5,0]-.6)**2).item()
                p[index]=original
            self.assertAlmostEqual((plus-minus)/(2*eps),r["gradient"],delta=2e-10)


class AdamArithmetic(unittest.TestCase):
    def test_numeric_trace_matches_pytorch_adam(self):
        import torch
        p=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
        opt=torch.optim.Adam([p],lr=.1,betas=(.9,.99),eps=1e-8)
        s=dict(parameter=1.,m=0.,v=0.,step=0)
        for g in [.2,-.1,.4,0.]:
            p.grad=torch.tensor(g,dtype=p.dtype);opt.step();opt.zero_grad()
            s=m.adam_step(s,g,.1,.9,.99)
            self.assertAlmostEqual(p.item(),s["parameter"],delta=1e-14)
            self.assertAlmostEqual(opt.state[p]["exp_avg"].item(),s["m"],delta=1e-14)
            self.assertAlmostEqual(opt.state[p]["exp_avg_sq"].item(),s["v"],delta=1e-14)

    def test_checkpoint_restores_schedule_and_moments(self):
        c=m.adam_checkpoint(dict(parameter=0.,m=0.,v=0.,step=0))
        full,_=m.continue_adam(c,30);half,_=m.continue_adam(c,12)
        resumed,_=m.continue_adam(json.loads(json.dumps(half)),18)
        self.assertEqual(full,resumed)
        broken=copy.deepcopy(half);broken["state"]["m"]=broken["state"]["v"]=0
        wrong,_=m.continue_adam(broken,18)
        self.assertGreater(abs(wrong["state"]["parameter"]-full["state"]["parameter"]),.001)

if __name__=="__main__": unittest.main()
