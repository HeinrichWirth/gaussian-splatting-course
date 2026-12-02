[Jupyter notebook](../../notebooks/en/learning-07.ipynb)


# L07. Photographs pass through one trainer

In S06, scene parameters already became an image. The loop now closes: the image is compared with a photograph, the error travels backward, and Adam changes the same parameters that produced the frame. There is no separate “trainable splat” drawn by different code. Projection, shape, overlap and directional color remain parts of one calculation.

The experiment continues project A: 21 photographs of a sculpture from NVIDIA's open capture, with cameras and a cloud reconstructed in R09. This is external photography, not a mug photographed by the author. Highlights, exposure processing, moving water and unknown physical scale remain properties of the data. Training does not turn them into a perfectly static matte scene.

```python
from pathlib import Path
import sys, json, copy
import numpy as np
import matplotlib.pyplot as plt
import torch
ROOT = Path.cwd().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from scripts.train_static import load_config, load_data
from static_training import GaussianModel, StaticTrainer, TrainingConfig, render
from render_scene import render_image
from camera_math import linear_to_srgb
torch.set_num_threads(2)
folder = ROOT / 'data/static-training-example'
options = load_config(folder/'config.json')
data = load_data(options)
study = json.loads((folder/'study.json').read_text(encoding='utf-8'))
assert study['data_fingerprint'] == data.fingerprint
print({split: len(data.split(split)) for split in ['train','validation','test']})
print(data.frames[0]['image_size_px'], len(data.initial_scene['splats']))
```

```text
{'train': 17, 'validation': 3, 'test': 1}
[80, 53] 192
```

```python
view = data.split('train')[0]
full = next(case for case in study['cases'] if case['id'] == 'mixed')
trained = json.loads((folder/full['scene_path']).read_text())
initial = copy.deepcopy(data.initial_scene)
for scene in [initial, trained]:
    scene['camera'] = view['camera']; scene['image_size_px'] = view['image_size_px']
before = render_image(initial)['linear']
after = render_image(trained)['linear']
fig, axes = plt.subplots(1,3,figsize=(12,4))
for ax,image,title in zip(axes,[view['target_linear'],before,after],['RGB target','Initial model','L1 + SSIM, 600 updates']):
    ax.imshow(linear_to_srgb(np.clip(image,0,1)));ax.set_title(title);ax.axis('off')
plt.tight_layout();plt.show()
```

![Figure 1](../../assets/learning7/en/figure-01.png)

## What enters fitting

Seventeen of the 20 reconstructed views supply RGB for parameter updates. Three photographs — DSC_4052, DSC_4073 and DSC_4091 — are withheld from that loss. Their features participated in SfM, so this checks new RGB with geometry already estimated using those views. It is not an independent evaluation of the complete photograph-to-model pipeline.

DSC_4040 did not contribute to the cloud. Its pose was separately estimated from associations with existing points, as explained in R09. Its full RGB does not enter initial colors, gradients, splat selection or the schedule. Its error appears only after the declared 600 updates finish. That measurement still depends on the accuracy of its estimated pose.

A COLMAP point color is not automatically training-only: it may aggregate all reconstructed views. Here it is not used at all. Initial linear RGB comes from training photographs at that point's feature observations. One view contributes one vote, even if a descriptor has several orientations. A point without a training observation does not enter the initial scene.

The loader checks photograph bytes against R09. An unchanged filename does not guarantee an unchanged image. The experiment fingerprint also includes resizing, the split, selected points and initialization settings.

## From 1000 × 665 to 80 × 53

This small CPU experiment keeps the complete calculation inspectable. Width is scaled by $80/1000=0.08$. Height is rounded: $665\cdot0.08=53.2$, giving 53. The actual vertical factor is therefore $53/665\approx0.079699$.

Focal lengths in pixels use the corresponding factor. Pixel centers follow the half-pixel rule from G04:

```math
\begin{aligned}
f'_x&=636.19154997\cdot0.08\approx50.895324,\\
c'_x&=(499.5+0.5)\cdot0.08-0.5=39.5,\\
c'_y&=(332+0.5)\frac{53}{665}-0.5=26.
\end{aligned}
```

sRGB is decoded to linear light before the resized pixels are averaged. Averaging encoded values first would produce a different target. Camera positions and point centers stay unchanged. Initial width uses the three nearest distinct full-cloud points, as in L02. Training selects 192 points; the scale estimate still uses all 1353 points as possible neighbors.

One frame contains $80\cdot53\cdot3=12720$ numbers. Each squared channel residual contributes to MSE after division by 12720, not by the splat count. The calculation below exposes the contribution of one real pixel. The whole error is the sum of such contributions.

```python
frame = data.frames[0]
print('K:', frame['camera']['intrinsics'])
print('MSE denominator:', np.prod(frame['target_linear'].shape))
p = before[26,40]; target = view['target_linear'][26,40]
residual = p-target
print('pixel [40,26], prediction:', p)
print('target:', target)
print('residual:', residual)
print('squared channels:', residual**2)
print('this pixel contribution to whole-frame MSE:', np.sum(residual**2)/12720)
```

```text
K: [np.float64(50.89532399742971), np.float64(50.7039881929281), np.float64(39.5), np.float64(26.0)]
MSE denominator: 12720
pixel [40,26], prediction: [0.46270892 0.46836215 0.43896786]
target: [0.03597238 0.03549959 0.0328405 ]
residual: [0.42673654 0.43286256 0.40612736]
squared channels: [0.18210407 0.18737    0.16493943]
this pixel contribution to whole-frame MSE: 4.201364002909257e-05
```

## One update without a hidden jump

The trainer cycles through a fixed frame order. One update here uses one complete training photograph. In 600 updates, each of 17 views appears 35 times and the first five appear once more: $600=17\cdot35+5$. Every comparison uses this same order.

For each frame, raw variables become physical parameters: exponential produces positive scales, sigmoid produces opacity, and quaternion normalization produces rotation. Camera transformation, covariance projection, SH color and layer compositing follow. The mixed objective is $0.8L_1+0.2(1-\mathrm{SSIM})$. MSE is logged separately as a common measurement across runs; it need not equal the optimizer's objective.

The backward pass yields a derivative for every raw parameter. One large initial derivative of a world $y$ coordinate is approximately $g=0.00854150$. Its positive sign means that a small coordinate increase raises the current loss. The starting coordinate, about 3.1347506, is in arbitrary world units, not meters.

With empty Adam memory, $\beta_1=0.9$, $\beta_2=0.999$ and coordinate rate 0.003:

```math
\begin{aligned}
m_1&=0.1g\approx0.00085415,\\
v_1&=0.001g^2\approx7.29572\cdot10^{-8},\\
\widehat m_1&=m_1/0.1\approx0.00854150,\\
\widehat v_1&=v_1/0.001\approx0.0000729572,\\
\Delta y&=0.003\frac{\widehat m_1}{\sqrt{\widehat v_1}+10^{-8}}\approx0.003,\\
y_1&\approx3.1347506-0.003=3.1317506.
\end{aligned}
```

The code prints the full numbers and compares the calculation with the actual update. This is one coordinate's first step, not a promise that Adam always moves by 0.003. Its memory, gradient sign and schedule change later displacements.

Rotating an initially spherical splat changes almost nothing. Its first rotation gradient is therefore close to zero. Once axis scales differ, rotation affects the image. A zero derivative at that starting point does not mean that quaternion parameters were disconnected.

```python
case = options['cases'][-1]
config = TrainingConfig(**{**options['training'],**case['training']})
model = GaussianModel.from_scene(data.initial_scene,sh_degree=case['sh_degree'],dtype=torch.float32)
trainer = StaticTrainer(model,config)
old = model.centers.detach().clone()
record = trainer.step(data.frames)
gradient = model.centers.grad
row,axis = np.unravel_index(int(gradient.abs().argmax()),gradient.shape)
g = float(gradient[row,axis]); state = trainer.optimizer.state[model.centers]
m = float(state['exp_avg'][row,axis]); v = float(state['exp_avg_sq'][row,axis])
mhat = m/(1-config.beta1); vhat = v/(1-config.beta2)
delta = config.rates['centers']*mhat/(np.sqrt(vhat)+config.adam_epsilon)
print('point ID, component:', model.ids[row], axis)
print('old, g, m, v:', float(old[row,axis]),g,m,v)
print('mhat, vhat, Adam displacement:',mhat,vhat,delta)
print('predicted / actual new coordinate:',float(old[row,axis])-delta,float(model.centers.detach()[row,axis]))
assert abs(float(old[row,axis])-delta-float(model.centers.detach()[row,axis]))<5e-7
print('loss, MSE:',record['loss'],record['mse'])
print('gradient norms:',record['gradient_norms'])
```

```text
point ID, component: 1139 1
old, g, m, v: 3.1347506046295166 0.008541498333215714 0.0008541498682461679 7.295719228750386e-08
mhat, vhat, Adam displacement: 0.00854149868246168 7.295719228750379e-05 0.0029999966410141784
predicted / actual new coordinate: 3.1317506079885025 3.1317505836486816
loss, MSE: 0.5311174392700195 0.2354922890663147
gradient norms: {'centers': 0.02385743148624897, 'log_scales': 0.07946378737688065, 'quaternions': 7.064983265081537e-09, 'opacity_logits': 0.04598739743232727, 'color_logits': 0.0, 'sh_coefficients': 0.05346565321087837}
```

## Nine runs, one initial scene

Every row starts fresh rather than continuing the previous run. First, only constant color changes. Centers, three scales, rotation and opacity are then enabled in turn. The next run permits degree-2 SH, followed by changing splat membership. The final two rows replace MSE with L1 and with L1 plus SSIM.

All constant-color rows use degree-0 SH. Moving to degree 2 therefore adds directions without simultaneously replacing a sigmoid color parameterization. Initial images agree. Newly enabled higher coefficients start at zero.

Data, initialization, update count, view order, shared group rates and the schedule are equal. Wall time is not equalized: a more involved step can cost more. The comparison concerns an equal number of updates, not an equal number of seconds.

Enabling scales has a particularly large effect: footprints can cover gaps between sparse points. Rotation and opacity refine that coverage. Membership changes do not improve everything at once: training MSE falls in this capture while validation MSE rises. New elements can adapt to limited observations. The table and curves retain that deterioration.

```python
for case in study['cases']:
    print(case['id'],case['final_splats'],{split:round(values['mse'],6) for split,values in case['metrics'].items()})
fig,axes=plt.subplots(1,2,figsize=(12,4))
for case in study['cases']:
    for ax,split in zip(axes,['train','validation']):
        ax.plot([h['step'] for h in case['history']],[h['metrics'][split]['mse'] for h in case['history']],label=case['id'])
for ax,split in zip(axes,['train','validation']):
    ax.set(xlabel='Update',ylabel='Linear RGB MSE',title=split);ax.set_yscale('log');ax.grid(alpha=.25)
axes[1].legend(fontsize=8,ncol=2);plt.tight_layout();plt.show()
```

```text
color 192 {'train': 0.139391, 'validation': 0.092006, 'test': 0.233667}
position 192 {'train': 0.07641, 'validation': 0.073668, 'test': 0.174325}
shape 192 {'train': 0.012834, 'validation': 0.01901, 'test': 0.010045}
rotation 192 {'train': 0.011105, 'validation': 0.018234, 'test': 0.009999}
opacity 192 {'train': 0.00998, 'validation': 0.017991, 'test': 0.009365}
direction 192 {'train': 0.008347, 'validation': 0.017834, 'test': 0.008237}
density 206 {'train': 0.007585, 'validation': 0.024488, 'test': 0.01039}
l1 256 {'train': 0.006851, 'validation': 0.024287, 'test': 0.012851}
mixed 256 {'train': 0.006103, 'validation': 0.016829, 'test': 0.007654}
```

![Figure 2](../../assets/learning7/en/figure-02.png)

## Which membership changes actually happened

A pruning condition is checked even if no splat meets it in a particular run. The log records zero in that case, not an invented “successful deletion.” Screen gradients here belong to a frame-averaged loss; changing resolution or the loss changes their scale.

A second controlled experiment isolates these interventions. One trained scene is copied five times: no intervention, one clone, one split, removal of the lowest-opacity splat, and an opacity reset capped at 0.1. Error is measured immediately. Every version then receives the same 50 additional updates, with automatic membership changes disabled.

Clone and split selection uses only accumulated training gradients and size. Validation and test errors do not select an element. The unchanged case separates the intervention's effect from the effect of another 50 updates. New rows receive zero Adam moments; surviving rows retain their memory. The group's step counter remains shared, following the explicit rule in L05.

```python
for case in study['cases']:
    if not case['events']: continue
    counts = {name:sum(len(event.get(name,[])) for event in case['events']) for name in ['cloned','split','pruned']}
    print(case['id'],counts,'final:',case['final_splats'])
interventions=json.loads((folder/'interventions/interventions.json').read_text())
for case in interventions['cases']:
    print(case['kind'],{stage:round(case[stage]['validation']['mse'],7) for stage in ['before','immediate','repaired']})
```

```text
density {'cloned': 0, 'split': 14, 'pruned': 0} final: 206
l1 {'cloned': 13, 'split': 51, 'pruned': 0} final: 256
mixed {'cloned': 34, 'split': 30, 'pruned': 0} final: 256
none {'before': 0.0168294, 'immediate': 0.0168294, 'repaired': 0.016696}
clone {'before': 0.0168294, 'immediate': 0.0168817, 'repaired': 0.0166902}
split {'before': 0.0168294, 'immediate': 0.0168297, 'repaired': 0.0167048}
prune {'before': 0.0168294, 'immediate': 0.0164919, 'repaired': 0.0163706}
reset {'before': 0.0168294, 'immediate': 0.1690272, 'repaired': 0.0147434}
```

### What happened after the intervention

After 50 more updates without an intervention, validation MSE is 0.0166960. Cloning gives 0.0166902 and splitting 0.0167048: the differences are tiny here. Removing one weak splat gives 0.0163706. This is a gain from this particular removal in this scene, not a promise that every removal improves the image.

Capping opacity at 0.1 immediately raises validation MSE from 0.0168294 to 0.1690272: the scene becomes too transparent. After 50 updates it falls to 0.0147434, below the unchanged case. Training and test errors, however, remain higher: 0.0106003 and 0.0086984 against 0.0059767 and 0.0075683. Those 50 updates have not brought these two scores back to the control run's level. This does not establish that more updates will necessarily close the gap. The conclusion also depends on which views are evaluated; one favorable column does not describe the model's whole behavior.

## An image model, training state and a report are different files

`scene.json` stores a physical `gs-course-render-v1` scene: centers, scales, normalized rotations, opacity, SH, background and camera. S06 can open it. It cannot recover Adam's next update because it lacks the two running averages.

`checkpoint.json` stores raw parameters, moments, counters, current rates, density statistics and continuation order. The run wrapper adds settings and fingerprints of data and code. A changed photograph or algorithm cannot silently become a continuation of the earlier experiment.

The report stores the split, per-view metrics, history, events and intermediate scene paths with SHA256 hashes. Resuming into another directory copies those scenes and checks their hashes. Even resuming an already completed run saves a consistent checkpoint.

Below, state really passes through JSON. Both copies receive the next three updates; every raw parameter and Adam state is compared. The exported scene is then drawn by S06's independent CPU reference. A small difference is allowed because training uses float32 while the reference uses float64.

```python
# JSON preserves the raw variables and optimizer, not only the displayed scene.
checkpoint = json.loads(json.dumps(trainer.checkpoint(),allow_nan=False))
resumed = StaticTrainer.from_checkpoint(checkpoint)
for _ in range(3):
    trainer.step(data.frames);resumed.step(data.frames)
for name,parameter in trainer.model.named_parameters():
    torch.testing.assert_close(parameter,dict(resumed.model.named_parameters())[name],rtol=0,atol=0)
assert trainer.checkpoint()['optimizer']==resumed.checkpoint()['optimizer']
print('Identical next updates:',trainer.step_index,resumed.step_index)
exported=resumed.scene(camera=view['camera'],image_size_px=view['image_size_px'])
reference=render_image(exported)['linear']
with torch.no_grad(): current=render(resumed.model,view['camera'],view['image_size_px']).image.numpy()
print('Export/reference maximum error:',float(np.max(np.abs(reference-current))))
assert np.max(np.abs(reference-current))<2e-5
```

```text
Identical next updates: 4 4
```

```text
Export/reference maximum error: 6.858273819965177e-07
```

## What this result does not establish

An 80 × 53 image and a few hundred splats make learning inspectable but cannot preserve every original photographic detail. Cameras stay fixed. Pose errors, remaining lens distortion, reflections and changing water do not disappear when SH is added. Projection remains local, center depths determine layer order, and SH color clipping creates zero-gradient regions.

Timing belongs to this CPU and resolution. Larger photographs need a separate account of memory and a GPU implementation; that is project T01. The trainer already accepts another compatible R09 scene and its photographs. Settings, reproduction commands and expected files are collected in the [README](../../README.md#static-scene-training).

### A different length unit

Every world coordinate, camera position, splat scale and near-plane distance is multiplied by 10. Focal lengths and image dimensions stay unchanged. Does the image change? Which training settings no longer transfer unchanged?

<details><summary>Discussion</summary>

The projected ratio stays fixed: $10x/(10z)=x/z$. World covariance grows by 100 while each Jacobian entry shrinks by 10, leaving $J\Sigma J^T$ unchanged. SH directions and depth order remain unchanged as well, provided the near plane scales with the scene.

The large-splat threshold 0.3 now corresponds to 3, however, and a world-coordinate update has new units. For SGD, the derivative with respect to the new coordinate becomes $g/10$, so matching the geometric movement requires a learning rate 100 times larger. Adam's ratio of a mean to a root mean square almost cancels the gradient scale; with negligible epsilon, its coordinate rate needs to be about 10 times larger. A significant epsilon breaks exact invariance. Log-scale, color and rotation rates behave differently because those variables did not acquire a length multiplier.

The next calculation checks image invariance without presenting it as automatic training invariance.

</details>

```python
scaled=copy.deepcopy(trained)
scaled['camera']['center']=(np.asarray(scaled['camera']['center'])*10).tolist()
scaled['camera']['near']*=10
for point in scaled['splats']:
    point['center']=(np.asarray(point['center'])*10).tolist()
    point['scales']=(np.asarray(point['scales'])*10).tolist()
image=render_image(scaled)['linear']
print('Changing world length unit, maximum RGB error:',np.max(np.abs(image-after)))
np.testing.assert_allclose(image,after,atol=1e-10,rtol=1e-10)
```

```text
Changing world length unit, maximum RGB error: 2.4424906541753444e-15
```
