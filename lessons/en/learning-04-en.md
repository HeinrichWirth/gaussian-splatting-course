[Jupyter notebook](../../notebooks/en/learning-04.ipynb)


# L04. When one loss is not enough

[Course programme](../../CURRICULUM.md) · [Русский](../ru/learning-04.md)

L03 supplied parameter updates and a way to resume from the same state. The update direction still depends on what counts as an error. A blurred edge and one overly bright pixel can produce similar average numbers, although they need different repairs.

We will begin with three samples of one channel. The same operations will then move across image windows, and a splat's constant color will become direction-dependent. Geometry and the photograph split stay fixed in a comparison; otherwise a change cannot be attributed to the mechanism being tested.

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

## Three values expose the difference

The target is $b=(0.1,0.5,0.9)$ and the prediction is $a=(0.2,0.55,0.7)$. These are unitless **linear** intensities from 0 to 1. A JPEG is decoded from sRGB first; comparing its encoded numbers would define a different experiment. Index $i$ identifies a sample, not a splat.

The upper experiment changes the middle predicted sample. The lower experiment independently fits SH coefficients to synthetic directions. Separating the tasks prevents bad geometry from being hidden by the choice of loss.

```python
a=np.array([.2,.55,.7]); b=np.array([.1,.5,.9])
trace=loss_trace(a,b)
fig,axes=plt.subplots(1,2,figsize=(10,3.2))
axes[0].plot(b,'o-',label='Target'); axes[0].plot(a,'o-',label='Prediction')
axes[0].set(xlabel='Sample',ylabel='Linear intensity',ylim=(0,1));axes[0].legend()
axes[1].bar(['L1','MSE','1-SSIM'],[trace['l1'],trace['mse'],1-trace['ssim']])
axes[1].set(ylabel='Loss (different definitions)')
plt.tight_layout();plt.show()
print({key:trace[key] for key in ['l1','mse','ssim']})
```

![Figure 1](../../assets/learning4/en/figure-01.png)

```text
{'l1': 0.1166666666666667, 'mse': 0.017500000000000012, 'ssim': 0.8857796433942413}
```

## Residual, absolute value and square

Residual $r_i=a_i-b_i$ keeps its sign. Here $r=(0.1,0.05,-0.2)$: the first two predictions are too high, the last too low. Their sum, $-0.05$, nearly hides the errors through cancellation. Absolute values and squares prevent that:

```math
\begin{aligned}
L_1&=\frac{|0.1|+|0.05|+|-0.2|}{3}=0.1166667,\\
L_{\mathrm{MSE}}&=\frac{0.1^2+0.05^2+(-0.2)^2}{3}
=\frac{0.01+0.0025+0.04}{3}=0.0175.
\end{aligned}
```

For a three-channel $H\times W$ image the denominator is $N=3HW$. MSE has squared intensity units; L1 has intensity units. The value 0.0175 does not make MSE “better” than L1 at 0.1167: they are different definitions.

The MSE derivative with respect to one prediction is $2r_i/N$. For the last sample it is $2(-0.2)/3=-0.1333333$. Subtracting this gradient increases the intensity. The L1 derivative is $\mathrm{sign}(r_i)/N$, giving $(1/3,1/3,-1/3)$. Sign returns −1, 0 or 1 according to its input. Absolute value has a corner at zero; the code chooses the allowed subgradient 0 there. L1 therefore gives the same derivative magnitude to small and large nonzero residuals, whereas MSE emphasizes large ones.

This does not make L1 a cure for incorrect cameras. It changes their contribution to an update. As a residual shrinks, a large L1 step can jump across zero; the step size from L03 remains part of the experiment.

## A window keeps brightness and pattern

SSIM compares local means, variation and co-variation. Its motivation and quality assessment are described in [Wang et al.](https://www.cns.nyu.edu/pub/eero/wang03-reprint.pdf). The arithmetic here uses our own small window.

The means are $\mu_a=(0.2+0.55+0.7)/3=0.4833333$ and $\mu_b=0.5$. Subtracting them gives deviations $(-0.2833333,0.0666667,0.2166667)$ and $(-0.4,0,0.4)$. Mean squared deviation is variance. For the first window:

```math
v_a=\frac{0.0802778+0.0044444+0.0469444}{3}=0.0438889.
```

For the target, $v_b=(0.16+0+0.16)/3=0.1066667$. The divisor is 3, not 2: this is a weighted moment of this window, not an unbiased estimate of an unknown population variance. Co-variation gives covariance:

```math
c_{ab}=\frac{(-0.2833333)(-0.4)+(0.0666667)(0)+(0.2166667)(0.4)}{3}=0.0666667.
```

Positive products mean that bright and dark positions deviate in matching directions. Reversing one pattern makes some products negative.

Small constants $C_1=0.01^2=0.0001$ and $C_2=0.03^2=0.0009$ protect dark or constant windows against division by zero. They assume range 1. On a 0–255 scale the corresponding constants would be $(0.01\cdot255)^2$ and $(0.03\cdot255)^2$.

```math
S=\frac{(2\mu_a\mu_b+C_1)(2c_{ab}+C_2)}
{(\mu_a^2+\mu_b^2+C_1)(v_a+v_b+C_2)}.
```

The first ratio compares mean brightness. The second compares joint variation with separate variances. Our numerator is $0.4834333\cdot0.1342333$, and the denominator is $0.4837111\cdot0.1514556$. This gives $S=0.8857796$ and structural loss $1-S=0.1142204$. Identical windows have $S=1$. Negative covariance can produce negative SSIM; clipping it to zero would change the gradient.

## The derivative passes through statistics

Sample $a_j$ has weight $w_j$; weights are nonnegative and sum to 1. In our three-sample window every weight is $1/3$. Writing $\mu_a=\sum_iw_ia_i$, $v_a=\sum_iw_ia_i^2-\mu_a^2$ and $c_{ab}=\sum_iw_ia_ib_i-\mu_a\mu_b$ exposes each operation:

```math
\frac{\partial\mu_a}{\partial a_j}=w_j,\qquad
\frac{\partial v_a}{\partial a_j}=2w_j(a_j-\mu_a),\qquad
\frac{\partial c_{ab}}{\partial a_j}=w_j(b_j-\mu_b).
```

Only one summand changes in the first formula. In the second, the square contributes $2w_ja_j$, and the subtracted squared mean contributes $2\mu_aw_j$. Their difference gives the result. In the third, the target is fixed, leaving $w_jb_j-\mu_bw_j$.

The four SSIM brackets are now called $A,B,C,D$, in their previous order. Thus $S=AB/(CD)$. A prime below means a derivative with respect to the selected $a_j$:

```math
S'=\frac{A'B+AB'}{CD}-S\left(\frac{C'}C+\frac{D'}D\right).
```

The first term changes the numerator product; the second accounts for the changing denominator. For the middle sample $j=2$, $A'=1/3$, $B'=0$, $C'=0.3222222$ and $D'=0.0444444$. Substitution gives $S'=-0.23923335$. Raising this already excessive sample reduces similarity. The derivative of $1-S$ has the opposite sign, $+0.23923335$.

The trainer defines the mixed loss exactly as:

```math
L=(1-\lambda)L_1+\lambda(1-\overline S),\qquad 0\leq\lambda\leq1.
```

The bar is an average across valid windows and channels. There is no extra division by 2. With $\lambda=0.2$, our example gives $L=0.1161774$, and the middle-sample derivative is $0.8/3+0.2\cdot0.23923335=0.31451334$. Choosing weights defines a fitting objective; it does not turn SSIM into a physical error.

```python
epsilon=1e-6
plus=a.copy();minus=a.copy();plus[1]+=epsilon;minus[1]-=epsilon
numerical=(loss_trace(plus,b)['ssim']-loss_trace(minus,b)['ssim'])/(2*epsilon)
print('SSIM derivative: analytic / finite difference',trace['ssim_gradient'][1],numerical)
print('Mixed loss',.8*trace['l1']+.2*(1-trace['ssim']))
assert abs(numerical-trace['ssim_gradient'][1])<1e-8
# Valid 7x7 Gaussian window: its weights are visible, not implicit.
y,x=np.mgrid[:9,:9];reference=np.repeat((.1+.7*(x>=4))[...,None],3,axis=2)
predicted=torch.tensor(reference*.9+.03,dtype=torch.float64,requires_grad=True)
stats=ssim_statistics(predicted,reference)
loss=image_loss(predicted,reference,'mixed');loss.backward()
print('SSIM map shape:',tuple(stats['map'].shape),'weight sum:',float(stats['weights'].sum()))
print('Mixed image loss:',float(loss.detach()),'center gradient:',predicted.grad[4,4].numpy())
fig,axes=plt.subplots(1,3,figsize=(10,3));axes[0].imshow(reference);axes[0].set_title('Target')
axes[1].imshow(predicted.detach().numpy());axes[1].set_title('Prediction')
axes[2].imshow(stats['map'].detach().numpy()[...,0],vmin=0,vmax=1);axes[2].set_title('Valid SSIM map')
plt.tight_layout();plt.show()
```

```text
SSIM derivative: analytic / finite difference -0.23923335261325063 -0.23923335273901003
Mixed loss 0.1161774046544851
SSIM map shape: (3, 3, 3) weight sum: 0.9999999999999998
Mixed image loss: 0.03062396930109622 center gradient: [-0.00466154 -0.00466154 -0.00466154]
```

![Figure 2](../../assets/learning4/en/figure-02.png)

## From a triple to an image

The full calculation weights a 7 × 7 window with a Gaussian of width 1.5 px. Along one axis, positions relative to the center are −3, −2, −1, 0, 1, 2, 3. First $g_i=\exp(-i^2/(2\cdot1.5^2))$ is evaluated; each value is then divided by the sum of the seven values. A two-dimensional weight is the product of horizontal and vertical weights, again summing to 1.

Repeating a weighted sum while moving the window is convolution. The three RGB channels are processed independently. `valid` boundaries keep the whole window inside the image: a 9 × 9 image yields a 3 × 3 map. If an image is smaller than 7 px, the code explicitly reduces the window to the largest fitting odd side. This SSIM differs from a zero-padded boundary implementation; window size and boundary rules belong in the experiment log.

Structural loss connects neighboring pixels but knows neither correct geometry nor unseen cameras. Blurred texture can look smooth while an average number improves. The image, residual map and several metrics are therefore retained for the same frames.

## Directional color receives a gradient too

In S07 color was a sum of directional maps. For one channel:

```math
c(d)=0.5+\sum_{k=0}^{K-1}a_kY_k(d),\qquad K=(\ell+1)^2.
```

$d$ is the unit direction from camera to splat center in world coordinates; $Y_k$ is a known map value, $a_k$ a trainable coefficient, and $\ell$ a degree from 0 to 3. Degree 0 has one coefficient; degree 1 has four. All terms in the color sum are unitless.

Suppose a pixel residual is $r=0.1$, the splat's visibility factor is $T\alpha=0.25$, and the loss is this single squared residual. Then $\partial L/\partial c=2rT\alpha=0.05$. For the constant map $Y_0=1/\sqrt{4\pi}=0.2820948$, the coefficient gradient is $0.05\cdot0.2820948=0.0141047$. A step size of 0.1 reduces the coefficient by 0.00141047. Another map only changes the basis value at this direction.

Clipping final RGB to 0–1 keeps a valid color, but its derivative outside that interval is zero. An excessive step can push coefficients into that region. In L02 constant RGB used sigmoid parameters; switching to SH changes both coefficient count and parameterization. The L07 photographic ablations therefore use degree-0 SH for every constant-color case; switching to degree 2 adds directional maps while retaining the same parameterization of the constant term.

Direction depends on the splat center. A center update receives a gradient through both footprint geometry and SH direction. Detaching the latter path would leave the forward image correct but the update wrong. The full trainer keeps both paths in the computation graph.

This normalization repeats L02 in three coordinates. With $v=\mu-C$, $\rho=\lVert v\rVert>0$ and $d=v/\rho$, the direction derivative with respect to the center is:

```math
\frac{\partial d}{\partial\mu}=\frac{I-dd^T}{\rho}.
```

$I$ is the 3 × 3 identity matrix; entry $i,j$ of $dd^T$ is $d_id_j$. Subtraction removes change along the direction itself: moving straight along a ray does not rotate it. At $v=(0,0,4)$, a world-x displacement changes $d_x$ at rate $1/4$ per world unit. Map $Y_3=-0.4886025d_x$ with coefficient $a_3=0.2$ contributes color derivative $0.2(-0.4886025)/4=-0.0244301$ per world unit. Visibility and the loss derivative then multiply this color path.

```python
direction_color=lambda x:float(.5+.2*sh_basis(torch.tensor([x,0.,4.],dtype=torch.float64),degree=1)[3])
epsilon=1e-5
center_color_derivative=(direction_color(epsilon)-direction_color(-epsilon))/(2*epsilon)
print('SH color derivative through direction:',center_color_derivative)
assert abs(center_color_derivative-(-.2*np.sqrt(3/(4*np.pi))/4))<1e-10
def directions(n,phase=0.,equator=False):
    z=np.zeros(n) if equator else 1-2*(np.arange(n)+.5)/n
    phi=np.arange(n)*2.399963229728653+phase
    return np.column_stack([np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z])
def known_color(d):return .45+.2*d[:,2]+.12*d[:,0]*d[:,1]
train_dirs=directions(12);held_dirs=directions(72,.37)
observed=known_color(train_dirs)+.02*np.sin(2.3*np.arange(12))
fig,axes=plt.subplots(1,2,figsize=(10,3.3))
for degree in [0,1,2,3]:
    Y=real_sh_basis(train_dirs,degree);Yh=real_sh_basis(held_dirs,degree);coef=np.zeros(Y.shape[1]);history=[]
    for step in range(201):
        residual=.5+Y@coef-observed
        history.append([np.mean(residual**2),np.mean((.5+Yh@coef-known_color(held_dirs))**2)])
        if step<200:coef-=.8*(2*Y.T@residual/len(residual))
    history=np.array(history)
    for ax,column in zip(axes,[0,1]):ax.plot(history[:,column],label=f'degree {degree}')
    print(degree,'coefficients / rank:',Y.shape[1],np.linalg.matrix_rank(Y),'train / held MSE:',history[-1])
axes[0].set(title='12 fitting directions',xlabel='Gradient steps',ylabel='MSE')
axes[1].set(title='72 held-out directions',xlabel='Gradient steps',ylabel='MSE')
for ax in axes:ax.legend();ax.set_yscale('log')
plt.tight_layout();plt.show()
```

```text
SH color derivative through direction: -0.024430125597496574
0 coefficients / rank: 1 1 train / held MSE: [0.01462095 0.01429172]
1 coefficients / rank: 4 4 train / held MSE: [0.00097222 0.00112547]
2 coefficients / rank: 9 9 train / held MSE: [0.0000017  0.00017946]
3 coefficients / rank: 16 12 train / held MSE: [0.         0.00137407]
```

![Figure 3](../../assets/learning4/en/figure-03.png)

## Same capture, different reasons for improvement

The synthetic plot has a known color between observations. Its vertical axis is logarithmic: $10^{-3}=0.001$ and $10^{-4}=0.0001$; equal axis distances mean equal multipliers, not equal additions. After 200 updates, degree 2 has held-out MSE about 0.00017946, while degree 3 has 0.00137407. Yet degree 3 almost exactly fits all 12 training values: it has 16 coefficients and observation rank 12. Its tiny training loss hides ambiguity and fitting of measurement errors. Real photographs supply held-out views instead. Every L07 comparison starts with the same points, cameras and initial parameters, uses the same update budget and frame order, and introduces constant color, SH and mixed loss separately. Different losses are not ranked by their training objective values: shared MSE, L1 and SSIM are recomputed for every case.

For series A, 17 frames supply RGB gradients, 3 select settings, and DSC_4040 is reserved for final evaluation. SfM cameras and points used all first 20 images: the three validation views are independent of RGB training, but not of geometry reconstruction. Even the final frame's pose was fitted from matched features; it is not a completely unknown camera. The split describes the actual experiment, not a stronger test.

If training improves while held-out views deteriorate as SH degree grows, the extra maps are adapting to available directions. If both are poor and residuals follow edges as the camera moves, poses and shape deserve checking before SH. A whole-frame brightness change can come from exposure; spherical harmonics do not replace an exposure model.

### A changed window

The prediction becomes $(0.3,0.5,0.7)$ with the same target. The means now agree. Does SSIM reach 1? What if both windows are identical and constant, for example $(0.4,0.4,0.4)$?

<details>
<summary>Calculation</summary>

The first mean is 0.5, variance is $(0.04+0+0.04)/3=0.0266667$, and covariance with the target is $(0.08+0+0.08)/3=0.0533333$. The mean ratio is 1, but the second factor gives:

<div align="center">

$`\displaystyle \frac{0.1066667+0.0009}{0.0266667+0.1066667+0.0009}=0.8013410.`$

</div>

 Contrast shrank although average brightness is correct. L1 is 0.1333333 and MSE is 0.0266667.

For identical constant windows, variances and covariance are zero. The first factor is 1 and the second is $C_2/C_2=1$. SSIM remains 1 without an undefined 0/0. This is one reason to keep the constants in the full calculation.

</details>

[L05](learning-05-en.md) changes the number of splats carrying the error, rather than the definition of error.

```python
changed=loss_trace([.3,.5,.7],[.1,.5,.9])
constant=loss_trace([.4,.4,.4],[.4,.4,.4])
print('Changed window:',{k:changed[k] for k in ['l1','mse','ssim']})
print('Identical constant windows:',constant['ssim'])
assert abs(constant['ssim']-1)<1e-12
```

```text
Changed window: {'l1': 0.13333333333333333, 'mse': 0.026666666666666672, 'ssim': 0.8013409485969701}
Identical constant windows: 1.0
```
