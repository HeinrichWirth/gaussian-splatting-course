[Jupyter notebook](../../notebooks/en/learning-05.ipynb)


# L05. Why splats appear and disappear

[Course programme](../../CURRICULUM.md) · [Русский](../ru/learning-05.md)

A broad splat covers two bright details but leaves excess color between them. Moving its center merely moves the problem. Reducing its width fits one detail and loses the other. The limitation now concerns element count, not just an unfortunate optimizer step.

Cloning and splitting add degrees of freedom; pruning frees space. These are discrete operations, not ordinary gradient subtraction from an array of unchanged size. Changing that array also changes the Adam state from L03.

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

## A scene change is visible before the next update

In a one-dimensional slice, a bright profile on black consists of three splats: broad, small and almost transparent. The target has two nearby details and another on the left. Each footprint contributes local opacity $\alpha_i(x)=o_i\exp(-(x-\mu_i)^2/(2s_i^2))$; final brightness is $1-\prod_i(1-\alpha_i)$. Here $o_i$ is peak opacity from 0 to 1 and $s_i>0$ is width in pixels.

Black is the target, orange the initial scene, and blue the selected mutation. No hidden fitting occurs between them. The state table shows a numerical moment example; a separate experiment below mutates an **actual** training 3D model.

```python
grid=np.linspace(-3,3,121);initial=density_scene();target=density_target(grid)
fig,axes=plt.subplots(1,3,figsize=(12,3.4))
for ax,operation in zip(axes,['clone','split','reset']):
    after=density_change(initial,operation)
    ax.plot(grid,target,color='black',label='Target')
    ax.plot(grid,density_profile(initial,grid),color='#d77a49',label='Before')
    ax.plot(grid,density_profile(after,grid),color='#425cd6',label='After')
    ax.set(title=dict(clone='Clone',split='Split',reset='Reset')[operation],xlabel='x, px',ylim=(0,1));ax.legend()
    print(operation,'MSE before / after',np.mean((density_profile(initial,grid)-target)**2),np.mean((density_profile(after,grid)-target)**2))
plt.tight_layout();plt.show()
```

```text
clone MSE before / after 0.03866866149827061 0.10740186963890677
split MSE before / after 0.03866866149827061 0.04818278659290421
reset MSE before / after 0.03866866149827061 0.14707479462155057
```

![Figure 1](../../assets/learning5/en/figure-01.png)

## A signal that shape may be missing

Whole-image loss does not identify which splat needs a companion. For every visible splat we retain the loss derivative with respect to its **screen-space** center $p_i=(u_i,v_i)$, measured in pixels. With $g_i=(\partial L/\partial u_i,\partial L/\partial v_i)$, its length is:

```math
\lVert g_i\rVert=\sqrt{g_{u,i}^2+g_{v,i}^2}.
```

For example, derivatives $(0.006,-0.008)$ give $\sqrt{0.000036+0.000064}=0.01$ loss units per pixel. This is sensitivity, not a prescribed displacement of 0.01 px. The actual update still passes through projection, parameter groups and Adam.

Across three observations, lengths 0.01, 0.03 and 0.02 sum to 0.06. The count is 3 and the mean is 0.02. An invisible view adds neither a fictitious zero nor an observation. A splat with no observations is not selected by this criterion. Norms are taken **before** accumulation: vectors $(0.01,0)$ and $(-0.01,0)$ would otherwise cancel although both cameras demand changes.

The trainer computes this length after each camera's backward pass and undoes minibatch gradient averaging for this diagnostic. The image loss itself remains averaged over pixels and channels. Consequently a threshold depends on resolution, loss normalization, visibility and data. A value borrowed without those conditions has no universal meaning.

A high mean gradient signals a problem; it does not prove insufficient splat count. An incorrect camera pose or highlight can create the same signal. Splitting there may create floating color instead of repairing the cause.

```python
stats=screen_gradient_stats(initial)
print('Gradients on three shifted sample grids:')
print(stats['per_view'])
print('Mean of magnitudes:',stats['mean_magnitude'])
print('Magnitude of the mean:',np.abs(stats['per_view'].mean(axis=0)))
print('Cancellation example:',np.mean(np.abs([.01,-.01])),abs(np.mean([.01,-.01])))
```

```text
Gradients on three shifted sample grids:
[[ 0.00785041  0.02562164 -0.00004289]
 [ 0.00857701  0.02562602 -0.00003445]
 [ 0.00929511  0.02572577 -0.00003199]]
Mean of magnitudes: [0.00857418 0.02565781 0.00003644]
Magnitude of the mean: [0.00857418 0.02565781 0.00003644]
Cancellation example: 0.01 0.0
```

## A clone does not preserve the old picture

A small splat can be copied with the same center, color, shape and opacity. The original stays and the new element receives independent parameters. At one splat's center $\alpha=0.6$. Two coincident splats have combined opacity:

```math
\alpha_{\mathrm{pair}}=0.6+(1-0.6)0.6=0.84.
```

Copying has already changed the image. Preserving opacity for **two completely coincident** footprints would require another value $a$: $1-(1-a)^2=0.6$, so $a=1-\sqrt{0.4}\approx0.3675445$. That center equality does not preserve the whole Gaussian profile with a constant peak opacity, and no longer applies when centers separate. The trainer uses an ordinary clone with unchanged opacity; the resulting error remains visible in its log.

Identical clones need not separate immediately. Fully symmetric parameters and states can receive identical gradients. Here the old element keeps its Adam moments while the new one gets zeros, so their histories differ. This still does not guarantee useful separation. A clone adds capacity; later observations and updates determine its use.

## A broad splat splits along its own axis

For a broad element, another copy at the same position does not expose two details. The course trainer selects the largest **local** scale $s_k$ and its world-space axis, column $R_{:,k}$ of the rotation matrix. The two new centers are:

```math
\mu_- =\mu-0.5s_kR_{:,k},\qquad
\mu_+ =\mu+0.5s_kR_{:,k}.
```

With $\mu=(1,2,4)$, $s_k=0.4$ and axis $(0,1,0)$, offsets are $(0,\pm0.2,0)$. The centers become $(1,1.8,4)$ and $(1,2.2,4)$. Each child's three scales are divided by 1.6; scale 0.4 becomes 0.25. In stored log scale, this subtracts $\ln(1.6)$ because $\ln(s/1.6)=\ln s-\ln1.6$.

The parent is removed. Rotation, color and opacity are copied. This is a deterministic symmetric policy for a reproducible course; the original 3DGS implementation samples offsets from a Gaussian. Adaptive density control is part of the [3D Gaussian Splatting method](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).

In the slice, initial $\mu=0$, $s=1.4$ gives centers −0.7 and 0.7 with scales 0.875. MSE can **increase** immediately: extra model capacity does not automatically provide good new parameters. Comparisons therefore distinguish the mutation event from the subsequent fitting.

The clone-versus-split threshold compares the largest world-space scale, not screen radius. Project A has unknown physical scale; the threshold belongs to this reconstruction's numerical coordinate scale. A different normalization requires a corresponding threshold change.

## Pruning, reset and Adam rows

A splat below the opacity pruning threshold contributes little at its peak but still costs memory and work. This policy uses peak opacity. It is a heuristic: many weak layers can have a visible combined effect, and a broad low peak covers many pixels. Image differences and new-camera checks help assess removal. A zero gradient is not proof of uselessness either: the splat may be occluded or absent from the current minibatch.

A reset caps opacity, for example at 0.01. Opacity 0.6 becomes 0.01, while 0.003 stays unchanged. The stored logit becomes $\ln(0.01/0.99)\approx-4.59512$. The scene becomes temporarily more transparent, allowing previously hidden layers to receive gradients. Resetting too often prevents details from settling. Only **changed rows in the opacity group** have their moments cleared; other groups retain theirs.

Suppose the original row IDs are A, B, C. Removing B and splitting A produces C, A−, A+. Centers, scales, quaternions, opacity and color all use **the same** row mapping. C's moments $m,v$ come from its old C row. New A− and A+ moments are zero, not inherited parent history. An unchanged row must not accidentally acquire the removed neighbor's momentum.

Adam's step counter belongs to the whole parameter tensor. A child created at step 20 keeps that counter at 20. On its next update with new gradient $g=0.1$ and zero moments:

```math
\begin{aligned}
m&=0.9\cdot0+0.1\cdot0.1=0.01,\\
v&=0.999\cdot0+0.001\cdot0.1^2=0.00001,\\
\hat m&=\frac{0.01}{1-0.9^{21}},\qquad
\hat v=\frac{0.00001}{1-0.999^{21}}.
\end{aligned}
```

This is not a first Adam update with powers of 1 in the bias correction. New rows have no separate age. The checkpoint records this contract and resume tests verify it; silently resetting the shared counter would also change every surviving element's update.

```python
print('New row update factor at global step 21:',(.01/(1-.9**21))/(np.sqrt(.00001/(1-.999**21))+1e-8))
# A genuine 3D fit creates nonzero optimizer state before mutation.
base=manual_scene()
for s in base['splats']:s['color_linear']=[.8,.15,.2] if s['id']=='red' else [.1,.2,.8]
truth=copy.deepcopy(base)
truth['splats'][0]['center'][0]=-.35;truth['splats'][0]['scales']=[.22,.5,.25]
child=copy.deepcopy(truth['splats'][0]);child['id']='right';child['center'][0]=.45
truth['splats'].append(child)
target3d=render(GaussianModel.from_scene(truth)).image.detach()
frame={'id':'synthetic','split':'train','target_linear':target3d}
trainer=StaticTrainer(GaussianModel.from_scene(base),TrainingConfig(train_groups=('centers','log_scales','opacity_logits','color_logits')))
for _ in range(3):trainer.step([frame])
checkpoint=trainer.checkpoint()
split_trainer=StaticTrainer.from_checkpoint(checkpoint)
event=split_trainer.topology(split=[0])
after=split_trainer.checkpoint()
print('Before IDs / after IDs:',checkpoint['ids'],after['ids'])
print('Before center m:',np.array(checkpoint['optimizer']['centers']['exp_avg']))
print('After center m:',np.array(after['optimizer']['centers']['exp_avg']))
print('Global Adam step:',checkpoint['optimizer']['centers']['step'],after['optimizer']['centers']['step'])
assert np.allclose(after['optimizer']['centers']['exp_avg'][0],checkpoint['optimizer']['centers']['exp_avg'][1])
assert np.count_nonzero(np.array(after['optimizer']['centers']['exp_avg'])[1:])==0
without=StaticTrainer.from_checkpoint(checkpoint); histories={}; images={}
for name,branch in [('Same count',without),('Split',split_trainer)]:
    values=[]
    for k in range(31):
        image=render(branch.model).image
        values.append(float(image_loss(image,target3d).detach()))
        if k<30:branch.step([frame])
    histories[name]=values;images[name]=render(branch.model).image.detach().numpy()
    print(name,'MSE before / after 30 updates',values[0],values[-1])
fig,axes=plt.subplots(1,3,figsize=(11,3.3))
axes[0].imshow(target3d.numpy());axes[0].set_title('Target')
axes[1].imshow(images['Split']);axes[1].set_title('Split + 30 updates')
for name,values in histories.items():axes[2].plot(values,label=name)
axes[2].set(xlabel='Updates after branching',ylabel='MSE');axes[2].legend()
plt.tight_layout();plt.show()
```

```text
New row update factor at global step 21: 0.5119970334938136
```

```text
Before IDs / after IDs: ['red', 'blue'] ['blue', 'red.s1', 'red.s2']
Before center m: [[-0.00028191  0.          0.00003416]
 [-0.00009128  0.          0.00000943]]
After center m: [[-0.00009128  0.          0.00000943]
 [ 0.          0.          0.        ]
 [ 0.          0.          0.        ]]
Global Adam step: 3.0 3.0
```

```text
Same count MSE before / after 30 updates 0.0010696556896979952 0.0009770988373326234
```

```text
Split MSE before / after 30 updates 0.0013983054253377033 0.00027347895220479734
```

![Figure 2](../../assets/learning5/en/figure-02.png)

## When the automatic rule fires

In the full L07 run, at configured update intervals the trainer first marks overly transparent rows. Among survivors, it selects observed elements whose mean screen-gradient norm exceeds the threshold. Largest world scale separates clone and split candidates. A per-event growth budget and total count limit prevent one bad frame from expanding the model without bound.

Statistics are cleared after the event: new centers and shapes need their own observations. A parent's old average sensitivity is not a new measurement of its child. Update count, view order, events, parameters and moments are stored together; otherwise resuming changes the algorithm as well as its elapsed time.

The two branches above received the same 30 updates after a common checkpoint. Their operation counts differ because their splat counts differ. Equal updates do not imply equal time. The real L07 comparison records time, count and train/validation/test errors together. Better fitting accompanied by worse unseen views is not a density-control success.

### A different state check

Three elements A, B, C have center moments $m=(0.02,-0.03,0.04)$ and $v=(0.001,0.002,0.003)$. B is removed and A is cloned. What are the resulting id, m, v and Adam step values if the previous step was 40? What happens when nearly transparent C is removed over a white background and its maximum opacity is 0.003?

<details>
<summary>Discussion</summary>

Surviving rows A, C come first, followed by new A-clone. The arrays are id=(A,C,A-clone), $m=(0.02,0.04,0)$ and $v=(0.001,0.003,0)$. The shared step stays 40. Color, center, log scales and all other arrays use the same order. Permuting geometry alone would attach the wrong Adam state to a correct forward image.

For one removed layer and RGB within 0–1, each channel's absolute error is at most $T\alpha\leq0.003$. Multiple removals accumulate; one hundred coincident layers of this opacity have combined opacity $1-0.997^{100}\approx0.2595$, not 0.003. A check must therefore cover the whole image after the complete operation.

</details>

[L06](learning-06-en.md) next reduces the cost per element. Its checks will cover both the image and the backward pass.

```python
print('Combined opacity of 100 weak layers:',1-.997**100)
reset=StaticTrainer.from_checkpoint(checkpoint)
old=reset.checkpoint();event=reset.reset_opacity(.1);new=reset.checkpoint()
print('Reset event:',event)
assert old['raw_parameters']['centers']==new['raw_parameters']['centers']
assert old['optimizer']['centers']==new['optimizer']['centers']
print('Only opacity values and changed opacity moments were reset.')
```

```text
Combined opacity of 100 weak layers: 0.2595157404602174
Reset event: {'kind': 'opacity_reset', 'step': 3, 'maximum': 0.1, 'rows': [0, 1], 'moments': 'reset only changed rows'}
Only opacity values and changed opacity moments were reset.
```
