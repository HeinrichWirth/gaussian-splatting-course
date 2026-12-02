[Jupyter notebook](../../notebooks/en/learning-06.ipynb)


# L06. Which work can be skipped

[Course programme](../../CURRICULUM.md) · [Русский](../ru/learning-06.md)

S06 gave every pixel a contribution from every visible splat. That code is easy to inspect, but a large cloud makes it expensive. Most distant tails contribute almost nothing, and many elements behind a dense front layer are barely visible.

Acceleration begins with a specific question: which splat–pixel pairs can be skipped, and what changes as a result? The same scene below passes through a full calculation and a calculation with controlled cutoffs. Color, derivatives and operation counts are compared separately. A small image error alone does not establish a correct gradient.

```python
from pathlib import Path
import sys, copy, math, json, time
import numpy as np
import matplotlib.pyplot as plt
import torch
ROOT = Path.cwd() if (Path.cwd() / 'static_training.py').exists() else Path.cwd().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from static_training_examples import *
from static_training import GaussianModel, StaticTrainer, TrainingConfig, render, gradient_check, sh_basis
from static_losses import image_loss, ssim_statistics
from render_scene import manual_scene
from render_appearance import real_sh_basis
torch.set_num_threads(1)
np.set_printoptions(precision=8, suppress=True)
```

## Tiles first reorganize the work

The experiment has a 32 × 24 frame and 24 screen ellipses. A full scan performs $32\cdot24\cdot24=18432$ quadratic-distance checks. Some splats overlap near the center, while others are spread across the frame. The reference keeps infinite tails and never terminates early.

A tile is a small rectangle of pixels sharing a candidate list. Side 8 px gives 4 tile columns and 3 rows, or 12 tiles. A splat may enter several lists; splat–tile reference count is not splat count. Without bounded tails, every Gaussian touches every tile: regrouping alone saves no evaluations.

The timing button repeats actual calculations here in the browser. It measures JavaScript on CPU, not CUDA performance, and does not transfer to another machine.

```python
splats=raster_scene();shifted=copy.deepcopy(splats);shifted[0]['x']+=.7
target=raster_image(shifted)['image']
exact=raster_image(splats,target=target)
fast=raster_image(splats,target=target,cutoff=.001,stop=.001)
print('Full / approximate q evaluations:',exact['evaluations'],fast['evaluations'])
print('Splat-tile references:',fast['tile_references'])
print('Maximum linear RGB error:',np.max(abs(fast['image']-exact['image'])))
print('dMSE/dx0:',exact['center_gradient'],fast['center_gradient'])
fig,axes=plt.subplots(1,3,figsize=(11,3.4))
for ax,image,title in zip(axes,[exact['image'],fast['image'],np.clip(abs(fast['image']-exact['image'])*30,0,1)],['Full','Approximate','Absolute error x30']):
    ax.imshow(image);ax.set(title=title,xlabel='u, px',ylabel='v, px')
plt.tight_layout();plt.show()
```

```text
Full / approximate q evaluations: 18432 11374
Splat-tile references: 180
Maximum linear RGB error: 0.003574335581914889
dMSE/dx0: -0.0001295804830832511 -0.00012968080808438577
```

![Figure 1](../../assets/learning6/en/figure-01.png)

## A weight level becomes a boundary

A screen footprint is $G(p)=\exp(-q/2)$, where $q=(p-\mu)^T\Sigma^{-1}(p-\mu)$ is unitless shape-aware distance. Keeping only $G\geq\varepsilon$ for $0<\varepsilon<1$, the logarithm from S01 exposes the boundary:

```math
\exp(-q/2)\geq\varepsilon
\quad\Longleftrightarrow\quad
q\leq-2\ln\varepsilon.
```

At $\varepsilon=0.001$, the right side is 13.8155106 and relative radius is $r=\sqrt{13.8155106}=3.7169222$. An axis-aligned footprint with scales 3.2 and 2.6 px has bounding half-widths 11.894151 and 9.6640 px. This bounds a **chosen level**, not a genuine Gaussian edge.

For an arbitrary rotated covariance, a safe circle uses its largest eigenvalue $\lambda_{\max}$ and radius $r\sqrt{\lambda_{\max}}$. The eigenvalue has units px² and its square root has units px. A square around that circle includes extra candidates but cannot lose the chosen ellipse. Tighter axis-aligned half-widths are $r\sqrt{\Sigma_{xx}}$ and $r\sqrt{\Sigma_{yy}}$: even a rotated ellipse has those maximum coordinate extents.

Rectangle intersection builds the tile list. Pixels inside a tile still test actual $q$, so rectangle corners do not become part of the footprint. A negative boundary coordinate is ordinary; clipping bounds to the frame does not move the splat center.

The Python trainer's `support_sigma` sets the relative radius directly. Radius 3 means weight $\exp(-9/2)\approx0.011109$, not 0.001. A zero tail threshold in the browser and `support_sigma=None` in Python keep the full footprint. Matching phrases such as “three sigma” cannot replace a numerical settings comparison.

## Ordering and termination

Each tile's candidates follow center depth from near to far. Equal depths retain file order. This matches S06 but still approximates volumetric overlap: two large intersecting ellipsoids have no single physical order for every ray.

Before a layer, remaining transmittance is $T$. After local opacity $\alpha$ it becomes $T(1-\alpha)$. When $T<\tau$, traversal may stop and replace the remaining suffix by background. Why is this reasonable? All colors lie within 0–1, so any unevaluated suffix differs from that background by at most 1 per channel. Its final contribution is multiplied by $T$, making channel error at most $T<\tau$ **for early termination alone with the same prefix**.

This is not an overall bound for an image with truncated tails: those errors have already changed the prefix. Nor does it bound gradient error. A narrow Gaussian can have a large derivative where its weight is small. In a one-dimensional slice, $|\partial G/\partial\mu|=G|x-\mu|/s^2$; reducing $s$ increases sensitivity.

In this experiment, $\varepsilon=\tau=0.001$ reduces 18432 full checks to 11374. Maximum linear RGB error is about 0.00357434, exceeding 0.001 because tail truncations accumulate. These numbers belong to this 32 × 24 scene with 24 splats, not a universal speedup factor.

## Backward sees everything behind a layer

For the derivative with respect to layer $i$'s opacity, separate the accumulated prefix $P_i$, transmittance before the layer $T_i$, and the color of the **entire suffix** behind it, $B_i$, including background:

```math
C=P_i+T_i\bigl[\alpha_i c_i+(1-\alpha_i)B_i\bigr].
```

The prefix and $T_i$ do not depend on this $\alpha_i$, so:

```math
\frac{\partial C}{\partial\alpha_i}=T_i(c_i-B_i),
\qquad
\frac{\partial C}{\partial c_i}=T_i\alpha_i.
```

Raising opacity both adds this layer's color and hides what was behind it. Keeping only $T_ic_i$ gives an incorrect derivative even if the forward image is perfect.

For a red layer with $\alpha_1=0.5$, a blue layer with $\alpha_2=0.5$, and white background as in S06, the suffix behind red is $(0.5,0.5,1)$. The color derivative with respect to red opacity is therefore $(0.5,-0.5,-1)$. Behind blue is white background and $T_2=0.5$, giving derivative $(-0.5,-0.5,0)$. Negative entries describe lost occluded color, not negative opacity.

With target pixel $(0.7,0.3,0.4)$ and prediction $(0.75,0.25,0.5)$, the residual is $(0.05,-0.05,0.1)$. MSE averages three channels, so the RGB gradient is $(0.0333333,-0.0333333,0.0666667)$. Its dot product with the red-opacity derivative is $-0.0333333$. A small opacity increase reduces this particular error.

The suffix can be accumulated backward: start from background and repeatedly evaluate $B\leftarrow\alpha c+(1-\alpha)B$. The forward pass can store $T_i$. Reconstructing it by division by $1-\alpha_i$ is ill-conditioned near opacity one; alpha caps or extra saved values alter the computational contract and must remain explicit.

```python
ledger=backward_layers([[1,0,0],[0,0,1]],[.5,.5],[1,1,1])
target_pixel=np.array([.7,.3,.4]);rgb_gradient=2*(ledger['color']-target_pixel)/3
print('Color:',ledger['color'])
print('dRGB/dalpha:',ledger['alpha_derivatives'])
print('dMSE/dalpha:',ledger['alpha_derivatives']@rgb_gradient)
epsilon=1e-6
def pixel_loss(alpha):
    c=backward_layers([[1,0,0],[0,0,1]],alpha,[1,1,1])['color']
    return np.mean((c-target_pixel)**2)
print('Finite difference red opacity:',(pixel_loss([.5+epsilon,.5])-pixel_loss([.5-epsilon,.5]))/(2*epsilon))
```

```text
Color: [0.75 0.25 0.5 ]
dRGB/dalpha: [[ 0.5 -0.5 -1. ]
 [-0.5 -0.5  0. ]]
dMSE/dalpha: [-0.03333333 -0.        ]
Finite difference red opacity: -0.033333333329665926
```

## From opacity back to shape

Local opacity is the product $\alpha=oG$. Hence $\partial\alpha/\partial o=G$ and $\partial\alpha/\partial G=o$. If a logit $h$ is stored, L02 gives $\partial o/\partial h=o(1-o)$. These factors join the color derivative above.

With $d=p-\mu$ and $Q=\Sigma^{-1}$, symmetric $Q$ gives:

```math
q=Q_{xx}d_x^2+2Q_{xy}d_xd_y+Q_{yy}d_y^2,\qquad
\frac{\partial G}{\partial\mu}=GQd.
```

Two minus signs produce the positive result: $G=\exp(-q/2)$ contributes $-G/2$, and the center derivative of $q$ is $-2Qd$. For the independently stored $Q_{xy}$ entry the weight derivative is $-Gd_xd_y$; the cross-term factor two cancels the division by two. For $Q_{xx}$ it is $-Gd_x^2/2$.

For an axis-aligned example with $x-\mu_x=1$ px, $s_x=2$ px, $G=0.5$ and $o=0.6$, we obtain $\partial\alpha/\partial\mu_x=oG(x-\mu_x)/s_x^2=0.075$ per px. If $\partial L/\partial\alpha=-0.04$, then $\partial L/\partial\mu_x=-0.003$ loss per px. There are two branches here. The screen-center derivative passes through projection: with $W=I$ and $f_x/z=20$ px per world unit, its contribution to world $x$ is $-0.003\cdot20=-0.06$ loss per world unit. Scales and quaternions do not receive this branch. A separate screen-covariance derivative passes through $J\Sigma_c J^T$, where $\Sigma_c$ is the 3D covariance in camera axes. This branch updates shape and adds a world-center contribution because $J$ also depends on the center. [L02](learning-02-en.md) works numerically from inverse covariance through log scale, depth and the normalized quaternion.

A small-perturbation check must use the **same** renderer and loss. Changing numeric precision or cutoff rules changes the function being checked. The center-gradient target below comes from a separate 0.7 px shift of the first splat; the reference is not compared with itself.

```python
plus=copy.deepcopy(splats);minus=copy.deepcopy(splats)
plus[0]['x']+=1e-5;minus[0]['x']-=1e-5
def loss_for(scene,**options):return np.mean((raster_image(scene,**options)['image']-target)**2)
finite=(loss_for(plus)-loss_for(minus))/2e-5
print('Full center derivative: analytic / numerical',exact['center_gradient'],finite)
assert abs(finite-exact['center_gradient'])<1e-9
same=raster_image(splats,tile_size=4,target=target)
assert np.array_equal(same['image'],exact['image'])
print('Changing tile size without approximations leaves pixels identical.')
```

```text
Full center derivative: analytic / numerical -0.0001295804830832511 -0.0001295804830793543
```

```text
Changing tile size without approximations leaves pixels identical.
```

## A decision boundary has no ordinary derivative

Sorting, tile membership, a $q$ cutoff and early exit make yes-or-no decisions. Within a fixed active set, ordinary backward computes a valid local derivative. At a switching boundary the function can have a corner or jump; one gradient cannot describe a transition between two orders.

For red and blue layers of opacity 0.5, swapping order changes center RGB from $(0.75,0.25,0.5)$ to $(0.5,0.25,0.75)$. An arbitrarily small depth change across equality can produce that finite jump. A numerical derivative crossing the equality depends on perturbation size. Tightening the test tolerance cannot fix this.

The full and tiled renderers are therefore first compared without approximations. Tail support and early exit are then added separately, checking absolute RGB error and gradient differences. Active-set changes near boundaries are recorded separately. A zero derivative after culling does not prove that a parameter has no physical influence on the image.

```python
# The same comparison through the complete differentiable 3D renderer.
scene=manual_scene();scene['image_size_px']=[32,24]
scene['camera']['intrinsics']=[32,32,15.5,11.5]
original=copy.deepcopy(scene['splats'][0]);scene['splats']=[]
for i in range(12):
    row=copy.deepcopy(original);row.update(id=f'layer-{i}',center=[.02*np.sin(i),.02*np.cos(i),4+i*.03],scales=[.5,.4,.2],opacity=.55,color_linear=[.3,.6,.2])
    scene['splats'].append(row)
model=GaussianModel.from_scene(scene)
target_scene=copy.deepcopy(scene);target_scene['splats'][0]['center'][0]+=.1
target_torch=render(GaussianModel.from_scene(target_scene)).image.detach()
frame3d={'target_linear':target_torch}
reference=render(model)
tiled=render(model,backend='tiled',tile_size=8,support_sigma=None,early_threshold=0)
print('Exact tiled max error:',float((reference.image-tiled.image).abs().max().detach()))
assert torch.allclose(reference.image,tiled.image,atol=1e-12,rtol=1e-12)
for backend,settings in [('dense',{}),('tiled',{'tile_size':8,'support_sigma':None,'early_threshold':0})]:
    report=gradient_check(model,frame3d,groups=('centers','log_scales','opacity_logits'),backend=backend,**settings)
    print(backend,report)
    assert max(r['absolute_error'] for r in report)<1e-7
approximate=render(model,backend='tiled',tile_size=8,support_sigma=3.,early_threshold=.001)
print('Approximate 3D max error:',float((reference.image-approximate.image).abs().max().detach()))
print('Dense / tiled work:',reference.work,approximate.work)
for name,settings in [('dense',{}),('tiled',{'backend':'tiled','tile_size':8,'support_sigma':3.,'early_threshold':.001})]:
    with torch.no_grad():
        render(model,**settings)
        started=time.perf_counter()
        for _ in range(5):render(model,**settings)
        elapsed=(time.perf_counter()-started)/5
    print(name,'CPU float64 seconds per forward:',elapsed)
print('One dense N*H*W float64 array:',model.count*32*24*8,'bytes')
```

```text
Exact tiled max error: 2.220446049250313e-16
```

```text
dense [{'group': 'centers', 'active': True, 'index': [0, 0], 'analytic': -0.00018235631579953924, 'numerical': -0.00018235631581060645, 'absolute_error': 1.1067210516080284e-14}, {'group': 'log_scales', 'active': True, 'index': [1, 0], 'analytic': -2.701538539585029e-05, 'numerical': -2.70153852096789e-05, 'absolute_error': 1.8617138741543714e-13}, {'group': 'opacity_logits', 'active': True, 'index': [1], 'analytic': -3.3485012076504447e-06, 'numerical': -3.348501207299563e-06, 'absolute_error': 3.508817043341994e-16}]
```

```text
tiled [{'group': 'centers', 'active': True, 'index': [0, 0], 'analytic': -0.00018235631579953922, 'numerical': -0.00018235631581069116, 'absolute_error': 1.1151940915860026e-14}, {'group': 'log_scales', 'active': True, 'index': [1, 0], 'analytic': -2.7015385395850265e-05, 'numerical': -2.701538520942479e-05, 'absolute_error': 1.864254735826909e-13}, {'group': 'opacity_logits', 'active': True, 'index': [1], 'analytic': -3.348501207650439e-06, 'numerical': -3.348501207638376e-06, 'absolute_error': 1.2063019718322118e-17}]
Approximate 3D max error: 0.042886250447094154
Dense / tiled work: {'backend': 'dense', 'splats': 12, 'valid_splats': 12, 'pixel_splat_pairs': 9216, 'composited_pairs': 9216, 'tiles': 0, 'selected_tile_splat_pairs': 0} {'backend': 'tiled', 'splats': 12, 'valid_splats': 12, 'pixel_splat_pairs': 9192, 'composited_pairs': 3989, 'tiles': 12, 'selected_tile_splat_pairs': 144}
dense CPU float64 seconds per forward: 0.0034596199984662235
```

```text
tiled CPU float64 seconds per forward: 0.07359722000546753
One dense N*H*W float64 array: 73728 bytes
```

## One input on CPU and an Intel GPU

A separate timing fixture contains a 64 × 48 scene with 64 rotated anisotropic splats and degree-1 SH. Its target moves the first splat's world x by 0.1 units. CPU and GPU receive the same JSON scene and target; both input hashes are recorded. This measures a controlled forward/backward rendering calculation, not photographic training.

[benchmark_static_render.py](../../scripts/benchmark_static_render.py) selects a device explicitly: `cpu`, `cuda` or `xpu`. An unavailable requested GPU is an error, never a hidden CPU replacement. The saved experiment uses Intel Arc through PyTorch XPU, a separate computation path from the browser demonstration. Reading the saved results below requires no graphics card.

Both devices are compared in float32. CPU float64 separately provides a numerical reference, so precision differences are not mislabeled as device errors. Checks cover RGB and every active gradient family: centers, log scales, quaternions, opacity and SH. Constant sigmoid RGB is inactive because this scene uses SH color. Each report fixes cutoff settings and layer order.

The GPU is synchronized before timing and after computation; otherwise a timer could measure only queue submission. Warm-up precedes repeated measurements, retaining every sample plus mean, median, minimum and maximum. Forward time is separated from loss and backward. GPU memory and whole CPU-process working set are reported separately because they have different scopes.

The chart uses milliseconds on a logarithmic vertical axis. Values 1, 10 and 100 ms are equally spaced because each grows tenfold. These measurements belong to this machine, implementation and workload size.

```python
report_dir=ROOT/'data'/'static-training-example'
report_names=['benchmark-cpu-dense.json','benchmark-xpu-dense.json',
              'benchmark-cpu-tiled.json','benchmark-xpu-tiled.json']
reports=[json.loads((report_dir/name).read_text(encoding='utf-8'))
         for name in report_names if (report_dir/name).exists()]
assert any(r['device']['type']=='cpu' for r in reports)
assert any(r['device']['type']=='xpu' for r in reports)
assert all(r['status']=='completed' for r in reports)
assert len({r['scene_sha256'] for r in reports})==1
assert len({r['target_scene_sha256'] for r in reports})==1
assert len({r['dtype'] for r in reports})==1
for backend in {r['render_options']['backend'] for r in reports}:
    paired=[r for r in reports if r['render_options']['backend']==backend]
    assert len({json.dumps(r['render_options'],sort_keys=True) for r in paired})==1
for r in reports:
    check=r['against_same_dtype_cpu_backend']
    max_gradient=max((g['max_absolute_error'] for g in check['gradients'].values() if g['active']),default=0)
    print(r['device'],r['render_options']['backend'],r['dtype'],'torch',r['torch_version'],
          'RGB / gradient max error:',check['max_rgb_error'],max_gradient,
          'median total ms:',1000*r['timing']['total']['median_seconds'])
    print('Error against dense CPU float64:',r['against_cpu_float64_dense']['max_rgb_error'])
    print('memory:',r['memory'])
    print('runtime warnings:',r.get('runtime_warnings',[]))
fig,axes=plt.subplots(1,2,figsize=(11,4))
labels=[r['device']['type'].upper()+'\n'+r['render_options']['backend'] for r in reports]
for ax,key,title in zip(axes,['forward','loss_and_backward'],['Forward, ms','Loss + backward, ms']):
    values=[1000*r['timing'][key]['median_seconds'] for r in reports]
    ax.bar(labels,values,color=['#425cd6' if r['device']['type']=='cpu' else '#d77a49' for r in reports])
    ax.set(title=title,yscale='log')
    for i,v in enumerate(values):ax.text(i,v,f'{v:.2f}',ha='center',va='bottom')
plt.tight_layout();plt.show()
```

```text
{'type': 'cpu', 'name': 'Intel64 Family 6 Model 197 Stepping 2, GenuineIntel', 'available': True} dense float32 torch 2.15.0+xpu RGB / gradient max error: 0.0 0.0 median total ms: 75.61080000596121
Error against dense CPU float64: 4.536700286550399e-07
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 457318400, 'process_lifetime_peak_working_set_bytes': 467693568, 'private_bytes': 965664768}, 'process_after': {'working_set_bytes': 457129984, 'process_lifetime_peak_working_set_bytes': 467693568, 'private_bytes': 965664768}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.'}
runtime warnings: []
{'type': 'xpu', 'index': 0, 'available': True, 'name': 'Intel(R) Arc(TM) 140T GPU (16GB)'} dense float32 torch 2.15.0+xpu RGB / gradient max error: 3.5762786865234375e-07 6.693881005048752e-10 median total ms: 26.371799991466105
Error against dense CPU float64: 4.897110011947703e-07
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 4149706752, 'process_lifetime_peak_working_set_bytes': 4251250688, 'private_bytes': 4602380288}, 'process_after': {'working_set_bytes': 4149719040, 'process_lifetime_peak_working_set_bytes': 4251250688, 'private_bytes': 4602380288}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.', 'gpu_max_allocated_bytes': 11415552, 'gpu_max_reserved_bytes': 33554432}
runtime warnings: []
{'type': 'cpu', 'name': 'Intel64 Family 6 Model 197 Stepping 2, GenuineIntel', 'available': True} tiled float32 torch 2.15.0+xpu RGB / gradient max error: 0.0 0.0 median total ms: 596.2398999836296
Error against dense CPU float64: 0.011133221049099973
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 453558272, 'process_lifetime_peak_working_set_bytes': 502976512, 'private_bytes': 963960832}, 'process_after': {'working_set_bytes': 459485184, 'process_lifetime_peak_working_set_bytes': 502976512, 'private_bytes': 970891264}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.'}
runtime warnings: []
{'type': 'xpu', 'index': 0, 'available': True, 'name': 'Intel(R) Arc(TM) 140T GPU (16GB)'} tiled float32 torch 2.15.0+xpu RGB / gradient max error: 1.7881393432617188e-07 1.0550138540565968e-10 median total ms: 4713.034200016409
Error against dense CPU float64: 0.011133221049099973
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 4347293696, 'process_lifetime_peak_working_set_bytes': 4462637056, 'private_bytes': 4789518336}, 'process_after': {'working_set_bytes': 4349624320, 'process_lifetime_peak_working_set_bytes': 4462637056, 'private_bytes': 4793131008}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.', 'gpu_max_allocated_bytes': 6327808, 'gpu_max_reserved_bytes': 8388608}
runtime warnings: []
```

![Figure 2](../../assets/learning6/en/figure-02.png)

In this run, a complete pass on the Intel Arc 140T took 26.37 ms against 75.61 ms on CPU. “Complete” includes rendering, loss and backward; these are medians of five repeats after two warm-ups. The tiled path reversed the result: 4713.03 ms on GPU against 596.24 ms on CPU. Readable Python loops launch many small operations and check conditions between them. On a GPU, kernel launches and synchronizations add overhead to useful arithmetic. The result is consistent with those costs, but their individual shares were not profiled. Moving tensors onto a GPU does not turn this code into a fused rasterization kernel.

CPU and GPU nearly agree when comparing **the same path**. Maximum RGB-channel error was $3.58\cdot10^{-7}$ for dense and $1.79\cdot10^{-7}$ for tiled. The largest relative gradient difference across active groups was $1.76\cdot10^{-5}$. Switching from dense to tiled with radius 3 and transmittance threshold 0.001, however, produced RGB error 0.0111332 and a much larger derivative change. For log scales, the gradient-difference length was 0.000106135 while the reference-gradient length was 0.0000572769:

```math
\frac{\lVert g_{\mathrm{tiled}}-g_{\mathrm{dense}}\rVert_2}{\lVert g_{\mathrm{dense}}\rVert_2}
=\frac{0.000106135}{0.0000572769}\approx1.853.
```

Here $g$ collects derivatives for all log scales, and length $\lVert v\rVert_2$ means the square root of the sum of squared coordinates. Matching units in numerator and denominator cancel. Multiplying by 100 gives 185.3%. The corresponding relative difference for centers was 94.1%. The reference here is dense CPU float64; changing dense itself to float32 changed gradients by at most about $10^{-5}$ relatively. The large tiled discrepancy therefore belongs to the rendering approximation, not a GPU failure. Both visibility weights and the loss that starts backward changed. Fairly similar pictures can still suggest substantially different parameter updates.

Peak allocated GPU tensor memory was 10.89 MiB for dense and 6.03 MiB for tiled; allocator reserves were 32 and 8 MiB. One MiB equals $1024^2=1048576$ bytes. The peak includes tensors saved for backward, the model and target. Peak working set for the **whole CPU process** was 446.03 and 479.68 MiB; processes loading XPU libraries reached 4054.31 and 4255.90 MiB. These counters include the interpreter, loaded libraries, reference calculations and caches. They do not mean one rendering pass needs several gigabytes of tensors, and they cannot be compared directly to allocated GPU memory. The reports retain every original counter.

## Why GPU execution needs another arrangement

A dense $N\times H\times W$ weight array stores a value for every pair. For 24 splats, 32 × 24 pixels and float64, that is $24\cdot32\cdot24\cdot8=147456$ bytes, or 144 KiB. The RGB image itself takes $32\cdot24\cdot3\cdot8=18432$ bytes. As $N$ grows, the first quantity grows much faster. Gradients and saved intermediate tensors add their own storage; one array-size formula is not a process peak-memory measurement.

A GPU performs many similar operations in parallel. Tiles let a group of threads reuse a splat list while each thread maintains its own pixel and transmittance. A splat can be duplicated into several tile lists. A sorting key combines tile index and depth; adjacent records then define that tile's range. During backward, several pixels can contribute to the same parameter. Concurrent sums need coordination, for example atomic addition. Their order can change low float32 bits.

This describes the mechanism of the [original rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization), but our Python path remains readable PyTorch and the browser path remains CPU JavaScript. Loops and tensor creation have overhead. Fewer pairs can take **more** time on a small scene. The small 12-layer CPU experiment above times forward rendering only. The separate 64-splat CPU/XPU comparison also measures loss and backward. Adam updates are outside those timings, and optimizer state occupies additional memory.

Before replacing a reference with a faster path, the comparison keeps one input file, the same camera and color space, explicit tail/filter/termination settings, selected pixels, loss and derivatives for every active group. A float64-to-float32 change is tested separately. If error grows, infinite tails are restored first and early exit disabled next, isolating the approximation responsible.

### A different budget

The frame grows to 64 × 48 with the same 24 splats. How much does the dense weight array grow? Does a fourfold reduction in pair checks guarantee fourfold lower time? Does an early-exit bound $\tau=0.002$ cover an image whose tails were also truncated?

<details>
<summary>Discussion</summary>

Pixel count grows fourfold, so the float64 array occupies $24\cdot64\cdot48\cdot8=589824$ bytes, or 576 KiB. RGB, gradients and intermediates are still additional. Time need not scale with pair count: constructing and sorting lists, scheduling and memory access also cost time.

The 0.002 bound applies to replacing a suffix with the same previously computed prefix and RGB in 0–1. Truncated tails change that prefix and add another error; the two causes are measured separately. The bound says still less about gradients near a cutoff boundary.

</details>

[L07](learning-07-en.md) joins these mechanisms in one training run: shared input data, saved settings, intermediate scenes and measurable causes of change.
