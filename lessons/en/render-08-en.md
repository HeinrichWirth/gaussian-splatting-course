[Jupyter notebook](../../notebooks/en/render-08.ipynb)


# S08. A pixel has area

A tiny splat moves smoothly across the screen, yet the image flickers. It is bright at a pixel center and almost disappears between centers. Geometry does not jump. A measurement taken at just one point does.

In C01, a pixel occupied a finite area. That property now returns to the renderer. We compare three specific operations on the same footprint: a center sample, an average within a square, and Gaussian filtering. Every image below is computed from the specified splat; these are not photographs or comparisons with an unknown reference.

```python
%matplotlib inline
from pathlib import Path
import sys
course_root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'render_appearance.py').is_file())
if str(course_root) not in sys.path:
    sys.path.insert(0, str(course_root))
import math
import numpy as np
import matplotlib.pyplot as plt
import render_appearance as ra
np.set_printoptions(precision=7, suppress=True)
```

## One pixel, two very different quantities

Pixel centers have integer coordinates. Pixel $(0,0)$ covers the square from −0.5 to 0.5 along both axes. Screen coordinates are in pixels and variance in squared pixels. A circular splat has width $\sigma=0.12$ px, center $\mu=(0,0)$ and peak opacity $o=1$:

```math
g(x,y)=\exp\!\left(-\frac{(x-\mu_x)^2+(y-\mu_y)^2}{2\sigma^2}\right).
```

The denominator is $2\cdot0.12^2=0.0288$ px². At $x=y=0$, the exponent is zero and $g=1$. Moving the center 0.5 px right changes the old center's exponent to $-0.25/0.0288=-8.68056$ and its value to $0.00016986$. The neighboring center is also 0.5 px away and measures the same value. The splat between them has not vanished, but both samples almost miss it.

A physical pixel collects light over an area, also affected by optics, filters and exposure time. Here only an ideal square spatial response remains. For an isolated splat with constant color and background, average alpha is:

```math
\overline\alpha_{ij}=\frac{o}{A}\int_{j-1/2}^{j+1/2}\int_{i-1/2}^{i+1/2}g(x,y)\,dx\,dy,\qquad A=1\;\mathrm{px}^2.
```

Again, the integral means a sum of increasingly small contributions. Values are multiplied by small rectangle areas before addition. Division by pixel area gives a dimensionless average. A different physical pixel area would require another divisor; in our screen units it is 1.

An $n\times n$ approximation samples the centers of small squares. For $n=4$, there are 16 samples, each covering $1/16$ px², so their sum is divided by 16. This is supersampling. At $n=1$, the old center sample remains. At $n=32$, spacing is $1/32=0.03125$ px, putting almost four intervals inside the 0.12 px width. An even narrower splat may need more samples.

```python
sigma = np.array([.12,.12])
covariance = np.diag(sigma**2)
for phase in [0.,.25,.5]:
    center = [phase,0.]
    point = ra.gaussian_footprint([0,0],center,covariance)
    box = ra.axis_aligned_pixel_average([0,0],center,sigma)
    print('shift, px:',phase,'center sample:',point,'box mean:',box)
print('subsamples per axis / box estimate:')
for n in [1,2,4,8,16,32,64]:
    print(n,ra.gaussian_pixel_average([0,0],[.37,.13],covariance,n))
print('analytic box:',ra.axis_aligned_pixel_average([0,0],[.37,.13],sigma))
```

```text
shift, px: 0.0 center sample: 1.0 box mean: 0.09047227542246365
shift, px: 0.25 center sample: 0.11416176000968695 box mean: 0.08879129230437148
shift, px: 0.5 center sample: 0.00016985667656141068 box mean: 0.04523753593985311
subsamples per axis / box estimate:
1 0.004794538708996755
2 0.09297770591205887
4 0.08626538443197451
8 0.07886553328543551
16 0.0780498948750941
32 0.07785577074922853
64 0.07780780026097835
analytic box: 0.07779185882016966
```

## An independent check of the average

For an unrotated splat, the exponential separates into two one-dimensional bells. The double integral becomes a product of two integrals, each evaluated using erf:

```math
\begin{aligned}
\mathrm{erf}(t)&=\frac{2}{\sqrt\pi}\int_0^t e^{-v^2}\,dv,\\
I_x&=\sigma_x\sqrt{\frac{\pi}{2}}\left[\mathrm{erf}\!\left(\frac{b-\mu_x}{\sqrt2\sigma_x}\right)-\mathrm{erf}\!\left(\frac{a-\mu_x}{\sqrt2\sigma_x}\right)\right],\\
\overline g&=I_x I_y/A.
\end{aligned}
```

erf names the accumulated area under $e^{-v^2}$ with the stated normalization. Its argument $t$ is dimensionless; $a,b$ are the pixel's left and right boundaries. Substituting $v=(x-\mu_x)/(\sqrt2\sigma_x)$ gives $dx=\sqrt2\sigma_x\,dv$. Multiplication by the definition's $\sqrt\pi/2$ leaves the factor $\sigma_x\sqrt{\pi/2}$. Subtracting two accumulated areas keeps the interval from $a$ to $b$. The vertical calculation is identical.

For center $(0,0)$ and width 0.12 px, $I_x=I_y\approx0.300786$, giving an average around 0.090472. The point sample was 1 because it measures height at one location. The average accounts for most of the pixel area lying outside the narrow peak.

This reference is independent of the supersampling grid. For a rotated ellipse, the product of two erf terms no longer applies: off-diagonal covariance couples coordinates. Grids with, for example, 32, 64 and 128 samples per axis can then be compared. Convergence establishes numerical accuracy for that scene; a fixed 32 is not a universal reference.

```python
pixels_x,pixels_y=np.meshgrid(np.arange(-3,4),np.arange(-3,4))
pixels=np.stack([pixels_x,pixels_y],axis=-1)
phases=np.linspace(0,1,101)
point_mass=[]; box_mass=[]
for phase in phases:
    point_mass.append(ra.gaussian_footprint(pixels,[phase,0],covariance).sum())
    box_mass.append(ra.axis_aligned_pixel_average(pixels,[phase,0],sigma).sum())
fig,axes=plt.subplots(1,2,figsize=(11,3.8),constrained_layout=True)
axes[0].plot(phases,point_mass,label='sum of center samples')
axes[0].plot(phases,box_mass,label='sum of box averages')
axes[0].axhline(2*np.pi*np.prod(sigma),ls=':',color='black',label='continuous integral')
axes[0].set(xlabel='horizontal shift, px',ylabel='sum over pixels')
axes[0].legend()
for phase in [0,.25,.5]:
    axes[1].plot(np.arange(-2,3),ra.axis_aligned_pixel_average(np.column_stack([np.arange(-2,3),np.zeros(5)]),[phase,0],sigma),'o-',label=f'shift {phase}')
axes[1].set(xlabel='pixel center x',ylabel='box average');axes[1].legend()
plt.show()
```

![Figure 1](../../assets/render8/en/figure-01.png)

## A Gaussian filter: similar averaging, a different shape

A square filter assigns equal weight throughout a pixel and zero outside. A Gaussian filter favors nearby points and gradually reduces weight farther away. Their variances can match while their shapes remain different.

The uniform interval from −0.5 to 0.5 has mean coordinate zero. Its variance is the average squared distance from zero:

```math
v=\int_{-1/2}^{1/2}x^2\,dx
=\left[\frac{x^3}{3}\right]_{-1/2}^{1/2}
=\frac{1}{12}\approx0.083333\;\mathrm{px}^2.
```

Interval width is 1, hiding the extra divisor in the mean. Both axes have this variance and their mixed product averages to zero. Filter covariance is $F=vI$, where $I$ is the $2\times2$ identity. This is our second-moment Gaussian approximation to a square pixel, not an exact box filter or a mandatory parameter for every implementation.

Convolution filtering multiplies nearby footprint values by filter weights and adds them for each location. The filter integrates to 1, preserving a constant image. Convolving two Gaussians gives another Gaussian, with covariances added. One interpretation is the sum of independent displacements $X+E$: mixed mean deviations vanish, so variances add. Normalized Gaussians describe those displacement distributions.

Our footprint has peak 1, not integral 1. Its continuous integral is $2\pi\sqrt{\det\Sigma}$. Along ellipse axes this is the product of two one-dimensional areas: $\sqrt{2\pi}\sigma_1\cdot\sqrt{2\pi}\sigma_2$. The determinant is $\sigma_1^2\sigma_2^2$ in px⁴; its square root is $\sigma_1\sigma_2$ in px². Broadening while preserving area therefore requires a lower peak:

```math
\begin{aligned}
\Sigma'&=\Sigma+vI,\\
r&=\sqrt{\frac{\det\Sigma}{\det\Sigma'}},\\
o'&=or,\\
\alpha_f(p)&=o'\exp\!\left[-\frac12(p-\mu)^{\mathsf T}(\Sigma')^{-1}(p-\mu)\right].
\end{aligned}
```

The dimensionless $r$ lies between 0 and 1 for positive definite $\Sigma$ and $v\ge0$. It is 1 at $v=0$. Our circular footprint has variance $0.0144$ px²; the new variance is $0.0144+0.083333=0.097733$ px², giving width $0.312623$ px. The area ratio is $0.0144/0.097733\approx0.147340$. Peak drops from 1 to about 0.147340. The continuous integral remains: $0.147340\cdot2\pi\cdot0.097733\approx2\pi\cdot0.0144$.

Yet the exact box result at the center is about 0.090472. This difference measures the cost of replacing the square filter with a Gaussian. Conserving a continuous integral also does not guarantee an identical sum of sparse point samples: after filtering we still sample pixel centers. A Gaussian still has no strict upper spatial-frequency cutoff.

```python
filtered = ra.filter_covariance(covariance)
print('filtered covariance, px^2:',filtered['covariance'])
print('peak multiplier:',filtered['amplitude_scale'])
print('integral before:',2*np.pi*np.sqrt(np.linalg.det(covariance)))
print('integral after:',filtered['amplitude_scale']*2*np.pi*np.sqrt(np.linalg.det(filtered['covariance'])))
fig,axes=plt.subplots(1,3,figsize=(10,3.3),constrained_layout=True)
center=[.27,.1]
images=[ra.gaussian_footprint(pixels,center,covariance),
        ra.axis_aligned_pixel_average(pixels,center,sigma),
        filtered['amplitude_scale']*ra.gaussian_footprint(pixels,center,filtered['covariance'])]
for ax, image, name in zip(axes,images,['center sample','box average','Gaussian approximation']):
    ax.imshow(image,cmap='magma',vmin=0,vmax=.2,interpolation='nearest',extent=[-3.5,3.5,3.5,-3.5])
    ax.set(title=name,xlabel='x, px',ylabel='y, px')
    ax.plot(center[0],center[1],'+',color='cyan')
plt.show()
```

```text
filtered covariance, px^2: [[0.0977333 0.       ]
 [0.        0.0977333]]
peak multiplier: 0.14733969986357434
integral before: 0.09047786842338605
integral after: 0.09047786842338605
```

![Figure 2](../../assets/render8/en/figure-02.png)

## Scale and flicker

Doubling focal length at fixed depth doubles local screen width and quadruples covariance. Moving the camera away shrinks the footprint. This is S05's geometric transformation. Screen pixel width remains 1 px, so the filter does not scale with the footprint: their relative widths change.

A point-sample grid resolves a limited frequency range. A frequency of 0.5 cycles per pixel has two samples per cycle; faster changes may resemble different, slower ones. This is aliasing, already encountered with C01's stripes. Smooth motion changes the phase of missed detail, turning the error into flicker. Averaging attenuates rapid changes before sampling. Interpolating a finished flickering frame cannot recover the missed area.

The graph compares one isolated footprint at different widths. Radius truncation and alpha thresholds are disabled; they would add their own discontinuities. In a real image, error visibility also depends on contrast, background and overlaps.

```python
zooms=np.geomspace(.5,8,70)
curves={name:[] for name in ['center sample','box average','Gaussian filtered','uncompensated dilation .3']}
for zoom in zooms:
    s=sigma*zoom; cov=np.diag(s*s); center=[.35,0.]
    filt=ra.filter_covariance(cov)
    curves['center sample'].append(ra.gaussian_footprint([0,0],center,cov))
    curves['box average'].append(ra.axis_aligned_pixel_average([0,0],center,s))
    curves['Gaussian filtered'].append(filt['amplitude_scale']*ra.gaussian_footprint([0,0],center,filt['covariance']))
    curves['uncompensated dilation .3'].append(ra.gaussian_footprint([0,0],center,cov+.3*np.eye(2)))
fig,ax=plt.subplots(figsize=(8,4))
for name,values in curves.items():ax.plot(zooms,values,label=name)
ax.set(xscale='log',xlabel='width multiplier at fixed subpixel phase',ylabel='pixel (0,0), unit peak opacity')
ax.legend();plt.show()
```

![Figure 3](../../assets/render8/en/figure-03.png)

## Why averaging each layer's alpha is also an approximation

Compositing contains products. A product's average need not equal a product of averages. For example, a front red layer is opaque in the left half of a pixel and transparent in the right half. A rear blue layer does the reverse. Each half shows one opaque color, so the true average RGB is $(0.5,0,0.5)$.

Averaging both alphas first gives 0.5 for each. Compositing on black then assigns red weight 0.5 and blue weight $0.5\cdot0.5=0.25$, giving $(0.5,0,0.25)$. The last quarter wrongly goes to the black background. Multiplying averages lost information about where the layers overlap.

A full-frame supersampling reference must evaluate ordering, local alphas and compositing at each small sample, then average completed linear RGB. Integrating each splat separately is exact for one constant-color layer on a constant background; it does not guarantee the exact multilayer result. `gaussian_pixel_average` evaluates an isolated footprint. The distinction matters especially with dense overlap and sharp visibility changes.

```python
# Two spatial samples, with complementary coverage.
red_alpha=np.array([1.,0.]);blue_alpha=np.array([0.,1.])
red=np.array([1.,0.,0.]);blue=np.array([0.,0.,1.])
per_sample=red_alpha[:,None]*red+(1-red_alpha[:,None])*blue_alpha[:,None]*blue
exact=per_sample.mean(axis=0)
ar,ab=red_alpha.mean(),blue_alpha.mean()
average_first=ar*red+(1-ar)*ab*blue
print('composite then average:',exact)
print('average alpha then composite:',average_first)
```

```text
composite then average: [0.5 0.  0.5]
average alpha then composite: [0.5  0.   0.25]
```

## The whole frame through the same renderer

The S06 scene now has two narrow footprints. The front splat at depth 4 has transverse width 0.06 world units and focal length 8 px. Its screen width is about $8\cdot0.06/4=0.12$ px. A world-center shift of 0.135 moves the projection by $8\cdot0.135/4=0.27$ px. The second splat at depth 6 has width 0.09, again giving 0.12 px. These teaching units have no specified physical scale.

`point` takes a center sample, `gaussian` broadens each footprint with compensation, and `box` averages **completed RGB after compositing**. The figure is sRGB encoded; numbers and differences are computed before encoding in linear RGB. Comparing 32 and 64 subsamples per axis checks reference convergence rather than agreement with a new method. This is the same S06 forward renderer, with no separate hidden filtering implementation.

```python
import render_scene as renderer
scene = renderer.manual_scene()
scene['background_linear'] = [0,0,0]
scene['splats'][0].update(center=[.135,0,4],scales=[.06,.06,.005],opacity=.9)
scene['splats'][1].update(center=[.30,0,6],scales=[.09,.09,.005],opacity=.8)
frames = {mode:renderer.render_image(scene,filter_mode=mode,samples=32) for mode in ['point','box','gaussian']}
reference = renderer.render_image(scene,filter_mode='box',samples=64)
print('max change, 32 to 64:',np.max(np.abs(frames['box']['linear']-reference['linear'])))
fig,axes=plt.subplots(1,3,figsize=(10,3),constrained_layout=True)
for ax,(mode,frame) in zip(axes,frames.items()):
    ax.imshow(frame['srgb'],interpolation='nearest')
    ax.set(title=mode,xticks=[],yticks=[])
    print(mode,'pixel (4,3):',frame['linear'][3,4], 'max error versus 64:',np.max(np.abs(frame['linear']-reference['linear'])))
plt.show()

```

```text
max change, 32 to 64: 2.4299904829654106e-05
point pixel (4,3): [0.071605  0.        0.0028714] max error versus 64: 0.031211961673631553
box pixel (4,3): [0.0792053 0.        0.0341077] max error versus 64: 2.4299904829654106e-05
gaussian pixel (4,3): [0.0913255 0.        0.0472418] max error versus 64: 0.013158439802559353
```

![Figure 4](../../assets/render8/en/figure-04.png)

## What this changes in 3DGS, and what it does not do yet

The baseline original 3DGS rasterizer adds 0.3 px² to the screen covariance diagonal. Keeping peak amplitude unchanged increases the integral: the broader splat covers more area at the same height. This is dilation. [Screen covariance and pixel processing in the original rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu).

Our experiment uses **screen-space** smoothing with variance $1/12$ px² and determinant compensation. It does not implement all of Mip-Splatting. [Mip-Splatting](https://niujinshuchong.github.io/mip-splatting/) also includes a 3D smoothing filter: the resolving power of training cameras constrains spatial frequencies in the Gaussian primitives themselves. That helps when zooming in makes previously unconstrained 3D detail large. The screen-space Mip filter addresses a different part: finite pixel coverage, particularly during zoom-out.

A screen filter alone cannot repair wrong geometry, missing views, a layer-order switch or a sharp directional highlight. Increasing its width may hide a problem through blur. Evaluation on a new scene therefore separates causes: identical camera and scene settings are compared with dense supersampling, then phase, scale and visibility order change. Integration error, geometry error and missing observations leave different evidence.

## Changed conditions

Splat width increases from 0.12 to 1.2 px. Why does compensation approach one? What happens if covariance grows while opacity remains unchanged?

<details><summary>Discussion</summary>

Variance becomes $1.2^2=1.44$ px², making $1/12$ a small addition. A circular footprint's peak factor is $1.44/(1.44+1/12)\approx0.945295$. At width 0.12 it was about 0.147340. Without compensation, the integral multiplies by the reciprocal: about 1.05787 for the large splat and 6.78704 for the small one. Thus the same addition changes a tiny footprint's mass much more strongly.

</details>

Increasing supersampling from 32 to 64 changes the image visibly. Can 32 be treated as an exact reference for the filter comparison?

<details><summary>Discussion</summary>

No: the numerical integral estimate itself is still changing. A denser grid checks convergence. For an unrotated isolated footprint, erf supplies an independent reference. Full frames average after compositing, not each alpha separately. The difference between two unconverged grids cannot be attributed entirely to the Gaussian filter approximation.

</details>
