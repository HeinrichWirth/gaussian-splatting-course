[Jupyter notebook](../../notebooks/en/render-06.ipynb)


# S06. A scene becomes a pixel

[Course programme](../../CURRICULUM.md) · [Русский](../ru/render-06.md)

In [R09](sfm-06-en.md), photographs gave us cameras and a point cloud. In the previous experiments, a point gained a volumetric shape and the camera turned it into an ellipse. Those pieces can now produce an image.

We will start with two splats and a frame only 9 × 7 pixels wide. Each splat remains visible, and any pixel's color fits into a small table. After the hand calculation, the same renderer will accept the R09 cloud. Its geometry is real, but opacity and width are set by hand: this is an initial view of the points, not a trained scene.

This brings together [S02: plane weights](render-02-en.md), [S03: light blending](render-03-en.md), [S04: volume](render-04-en.md) and [S05: projection](render-05-en.md). When camera motion changes the image, the table identifies the part of the chain that changed.

```python
from pathlib import Path
import sys, json, copy
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path.cwd() if (Path.cwd() / 'render_scene.py').exists() else Path.cwd().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from render_scene import (manual_scene, pixel_ledger, render_image, pixel_average,
                          scene_dumps, scene_loads, scene_from_sfm)
from render_geometry import covariance_from_scale_rotation, project_gaussian
np.set_printoptions(precision=6, suppress=True)
scene = manual_scene()
```

## One scene, several visible changes

The red and blue footprints share a center. The red splat is closer to the camera. Moving the camera right shifts both footprints left, with the nearer one moving farther. Moving the red splat behind the blue one changes their contributions even though the footprint centers still coincide.

The experiment's $u$, $v$ fields or a click on the image set the inspected pixel. The table records depth, shape-relative distance, weight, local opacity and remaining visibility. “Cloud from R09” applies the same calculations to the recovered points. Pixel-area modes belong to [S08](render-08-en.md); the hand calculation below uses a center sample.

```python
moved = copy.deepcopy(scene)
moved['camera']['center'][0] = .5
behind = copy.deepcopy(scene)
behind['splats'][0]['center'][2] = 7
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, case, label in zip(axes, [scene, moved, behind], ['Initial', 'Camera x = 0.5', 'Red depth = 7']):
    ax.imshow(render_image(case)['srgb'], interpolation='nearest')
    ax.plot(4, 3, marker='s', markersize=20, markerfacecolor='none', markeredgecolor='black')
    ax.set(title=label, xlabel='u, px', ylabel='v, px', xticks=range(9), yticks=range(7))
plt.tight_layout(); plt.show()
```

![Figure 1](../../assets/render6/en/figure-01.png)

## What the scene actually stores

Camera axes point right, down and forward. Pixel centers have integer coordinates: $(0,0)$ at the top left and $(8,6)$ at the bottom right. The camera sits at the world origin without rotation. No physical meter has been assigned; every distance shares one arbitrary world unit.

| Quantity | Red splat | Blue splat |
|---|---|---|
| Center, world units | $(0,0,4)$ | $(0,0,6)$ |
| Principal-axis scales, world units | $(0.5,0.5,0.25)$ | $(0.75,0.75,0.3)$ |
| Quaternion, wxyz order | $(1,0,0,0)$ | $(1,0,0,0)$ |
| Constant linear RGB | $(1,0,0)$ | $(0,0,1)$ |
| Center opacity $o$ | $0.5$ | $0.5$ |

All three scales are strictly positive. A zero scale would make the shape matrix non-invertible. The quaternion has unit length; here it means no rotation. Opacity lies between 0 and 1. The color channels in this experiment also range from 0 to 1, and the background is white: $(1,1,1)$.

Camera intrinsics are $f_x=f_y=8$ px, $c_x=4$ px and $c_y=3$ px. The near plane sits at 0.05 world units. This is a boundary of the computational experiment, not a lens property. A center at or behind that depth is excluded before division by depth.

A splat stores **shape and color**. It is not a surface with an established normal or a material for physical light tracing. Opacity is a model parameter; it cannot automatically be interpreted as particle concentration per cubic meter.

## From three widths to two

First we square each red scale. With no rotation, the squares remain on the diagonal:

```math
\Sigma_w=\mathrm{diag}(0.5^2,0.5^2,0.25^2)
=\mathrm{diag}(0.25,0.25,0.0625)\quad[\text{unit}^2].
```

The subscript $w$ means world coordinates. The camera frame currently matches the world frame, so the camera-space center is unchanged and $\Sigma_c=\Sigma_w$. S05's projection gives $u=8\cdot0/4+4=4$ and $v=8\cdot0/4+3=3$ px.

Rows of the Jacobian $J$ describe screen $u$ and $v$; its columns describe spatial $x,y,z$ displacements. Its entries have units of px/world unit. On the optical axis, the third column is zero:

```math
J=\begin{bmatrix}8/4&0&-8\cdot0/4^2\\0&8/4&-8\cdot0/4^2\end{bmatrix}
=\begin{bmatrix}2&0&0\\0&2&0\end{bmatrix}.
```

The product $J\Sigma_cJ^T$ carries covariance into screen coordinates. Its first diagonal entry, for example, is $2\cdot0.25\cdot2=1$ px². The cross term is zero. This gives the identity matrix $I_2$: ones on the diagonal and zeros elsewhere.

```math
\Sigma_{px}=J\Sigma_cJ^T=\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad[\text{px}^2].
```

The blue splat is 1.5 times farther away, but its transverse scales are also 1.5 times larger. Its screen variance is $(8/6)^2\cdot0.75^2=1$ px². Two different volumes therefore produce identical footprints. A single footprint does not uniquely determine depth and volumetric shape.

```python
for splat in scene['splats']:
    covariance = covariance_from_scale_rotation(splat['scales'], splat['rotation_wxyz'])
    projected = project_gaussian(splat['center'], covariance, intrinsics=scene['camera']['intrinsics'])
    print(splat['id'], '\nworld covariance:', covariance, '\nJ:', projected['jacobian'],
          '\nscreen covariance:', projected['covariance'])
```

```text
red
world covariance: [[0.25   0.     0.    ]
 [0.     0.25   0.    ]
 [0.     0.     0.0625]]
J: [[ 2.  0. -0.]
 [ 0.  2. -0.]]
screen covariance: [[1. 0.]
 [0. 1.]]
blue
world covariance: [[0.5625 0.     0.    ]
 [0.     0.5625 0.    ]
 [0.     0.     0.09  ]]
J: [[ 1.333333  0.       -0.      ]
 [ 0.        1.333333 -0.      ]]
screen covariance: [[1. 0.]
 [0. 1.]]
```

## Weight, opacity and color are different quantities

We use the center pixel $p=(4,3)$. Its displacement $d=p-\mu_{px}$ is $(0,0)$ px. The inverse screen covariance is again $I_2$, now in px⁻². Units cancel in $q=d^T\Sigma_{px}^{-1}d$: px × px⁻² × px = 1. Thus $q=0$ and the weight is $w=\exp(-q/2)=1$.

Weight is dimensionless and measures distance from the center relative to the shape. Local opacity $\alpha=ow$ is dimensionless too. Here it is $0.5\cdot1=0.5$. A neighboring pixel has the same parameter $o$ but a different weight, hence a different $\alpha$.

Depth sorting places 4 before 6. Initial visibility is $T_0=1$: nothing is covered yet. The red splat adds $T_0\alpha_1c_1=(0.5,0,0)$ and leaves $T_1=1\cdot(1-0.5)=0.5$.

Blue contributes only $0.5\cdot0.5\cdot(0,0,1)=(0,0,0.25)$. A fraction $T_2=0.5\cdot(1-0.5)=0.25$ reaches the white background, whose contribution is $(0.25,0.25,0.25)$.

```math
C=(0.5,0,0)+(0,0,0.25)+(0.25,0.25,0.25)=(0.75,0.25,0.5).
```

This is **linear** RGB. The encoding from [C06](camera-06-en.md) yields sRGB approximately $(0.880825,0.537099,0.735357)$, or $(225,137,188)$ after multiplication by 255 and rounding. Confusing the two spaces changes the color even with correct geometry.

For an arbitrary number of splats the notation gets shorter, but the operations stay the same:

```math
\begin{aligned}
T_0&=1,\\
C&=\sum_{i=1}^{N}T_{i-1}\alpha_i c_i+T_Nc_{bg},\\
T_i&=T_{i-1}(1-\alpha_i).
\end{aligned}
```

$i$ is the position after near-to-far sorting; $N$ is the number of participating splats. The summation sign means adding the individual RGB contributions. $c_{bg}$ is background RGB. All effective splat weights plus $T_N$ sum to one: here $0.5+0.25+0.25=1$. This helps catch a missing background or the wrong multiplication order.

```python
ledger = pixel_ledger(scene, [4, 3])
for row in ledger['layers']:
    print(row['id'], 'weight', row['weight'], 'alpha', row['alpha'],
          'T before', row['transmittance_before'], 'RGB contribution', row['contribution'])
print('Background:', ledger['background_contribution'])
print('Linear RGB:', ledger['color_linear'], 'sRGB:', ledger['color_srgb'])
assert np.allclose(ledger['color_linear'], [.75, .25, .5])
assert np.isclose(ledger['weight_sum'], 1)
```

```text
red weight 1.0 alpha 0.5 T before 1.0 RGB contribution [0.5, 0.0, 0.0]
blue weight 1.0 alpha 0.5 T before 0.5 RGB contribution [0.0, 0.0, 0.25]
Background: [0.25, 0.25, 0.25]
Linear RGB: [0.75, 0.25, 0.5] sRGB: [0.8808250210902997, 0.5370987304831942, 0.7353569830524495]
```

## A neighboring pixel tests the whole chain

At pixel $(5,3)$, the displacement is $d=(1,0)$ px. Now $q=1^2+0^2=1$, the weight is $w=e^{-1/2}\approx0.606531$, and each splat's local opacity is $a=0.5w\approx0.303265$. Here $a$ abbreviates the equal values $\alpha_1$ and $\alpha_2$.

After red, $1-a\approx0.696735$ remains. Blue's contribution is $(1-a)a\approx0.211295$. The background fraction is $(1-a)^2\approx0.485439$. Therefore:

```math
\begin{aligned}
C_R&=a+(1-a)^2\approx0.788705,\\
C_G&=(1-a)^2\approx0.485439,\\
C_B&=(1-a)a+(1-a)^2=1-a\approx0.696735.
\end{aligned}
```

The subscripts $R,G,B$ identify red, green and blue channels. Green is especially useful as a check: neither splat contains it, so all green comes from the background. If the program still gives green 0.25 here, the distance from the center has been lost somewhere.

```python
a = .5*np.exp(-.5)
manual_neighbor = [a+(1-a)**2, (1-a)**2, 1-a]
neighbor = pixel_ledger(scene, [5, 3])
print('Hand:', np.array(manual_neighbor))
print('Renderer:', np.array(neighbor['color_linear']))
assert np.allclose(neighbor['color_linear'], manual_neighbor)
```

```text
Hand: [0.788705 0.485439 0.696735]
Renderer: [0.788705 0.485439 0.696735]
```

## The camera moves half a world unit

Let the camera center become $C=(0.5,0,0)$ without changing rotation. Subtraction $P_c=P_w-C$ gives red center $(-0.5,0,4)$ and blue center $(-0.5,0,6)$. On screen:

```math
u_r=4+8(-0.5)/4=3,\qquad u_b=4+8(-0.5)/6=3.333333.
```

The nearer splat moves a whole pixel, the farther one two thirds of a pixel. Both $v$ coordinates remain 3. But the center is not the only change. The first row of the red Jacobian gains a third entry: $-f_xx/z^2=-8(-0.5)/16=0.25$ px/world unit. Depth scale now affects the horizontal footprint:

```math
\Sigma_{px,xx}=2^2\cdot0.25+0.25^2\cdot0.0625=1.00390625\quad[\text{px}^2].
```

The corresponding blue calculation gives 1.00111111 px². At the original pixel $(4,3)$, red's squared relative distance becomes $1^2/1.00390625\approx0.996109$ and blue's becomes $(2/3)^2/1.00111111\approx0.443951$. The resulting weights are 0.607712 and 0.800935, giving opacities 0.303856 and 0.400467.

The first contribution is $(0.303856,0,0)$, the second $(0,0,0.278783)$, and the background $(0.417361,0.417361,0.417361)$. Their sum is linear RGB approximately $(0.721217,0.417361,0.696144)$. Geometry and occlusion explain this color change completely. Directional color is still disabled.

```python
changed = pixel_ledger(moved, [4, 3])
for row in changed['layers']:
    print(row['id'], 'center', row['center_px'], 'covariance', row['covariance_px2'],
          'q', row['squared'], 'alpha', row['alpha'])
print('Moved color:', changed['color_linear'])
assert np.allclose(changed['color_linear'], [.7212169460311526, .4173610314930316, .696144085461879])
```

```text
red center [3.0, 3.0] covariance [[1.00390625, 0.0], [0.0, 1.0]] q 0.9961089494163424 alpha 0.30385591453812105
blue center [3.3333333333333335, 3.0] covariance [[1.001111111111111, 0.0], [0.0, 1.0]] q 0.44395116537180895 alpha 0.40046746038771547
Moved color: [0.7212169460311526, 0.4173610314930316, 0.696144085461879]
```

## What changes when the splats trade places

With the original camera, we move the red center from depth 4 to depth 7. Both center-pixel weights remain one. Blue is now first. The sum becomes

```math
(0,0,0.5)+(0.25,0,0)+(0.25,0.25,0.25)=(0.5,0.25,0.75).
```

Away from the center, size changes the result too: red's world scale stays fixed but its screen scale becomes $8\cdot0.5/7\approx0.571429$ px. Swapping **finished layers** and physically moving a splat are therefore different experiments. The center pixel temporarily separated these causes.

For equal depths, the code preserves file order. This makes the result reproducible, not physically exact. Long, intersecting volumes may have different front-to-back relationships along different rays. Sorting one center per splat cannot describe that. Camera motion can cause a jump when two centers exchange order.

This renderer does not integrate physical density along a ray. It projects a local shape, computes two-dimensional weights and composites them in depth order. That defines the particular image model whose parameters can later be fitted.

```python
swapped = pixel_ledger(behind, [4, 3])
print('Order:', [row['id'] for row in swapped['layers']])
print('Color:', swapped['color_linear'])
assert np.allclose(swapped['color_linear'], [.5, .25, .75])
outside = copy.deepcopy(scene)
outside['splats'] = outside['splats'][:1]
outside['splats'][0]['center'][0] = -2.5
edge = pixel_ledger(outside, [0, 3])
print('Outside center:', edge['layers'][0]['center_px'], 'visible edge alpha:', edge['layers'][0]['alpha'])
assert edge['layers'][0]['center_px'][0] < -.5 and edge['layers'][0]['alpha'] > 0
```

```text
Order: ['blue', 'red']
Color: [0.5, 0.25, 0.75]
Outside center: [-1.0, 3.0] visible edge alpha: 0.31706033410920076
```

## Where a fast renderer saves work

Our code visits every positive-depth splat at every pixel. Two splats and 63 pixels require just 126 shape evaluations. A million splats at 1920 × 1080 would require over two trillion such pairs. Most add almost nothing.

[3DGS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) divides the screen into small tiles. Projection associates each splat only with tiles reached by its bounded footprint. Lists are sorted by depth, and each tile's pixels use its relevant list. This organizes the same contribution calculation, with extra approximations for speed. The [rasterization code](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu) explicitly contains small-contribution thresholds, an opacity cap and early termination based on remaining visibility.

The teaching renderer has no hidden versions of these thresholds. A center outside the frame does not imply zero contribution: a tail can still reach the image, as in the preceding calculation. A Gaussian does not mathematically end after three scales. A $3\sigma$ contour is a chosen display or acceleration boundary, not an object's edge.

The original fast method also expands screen-space shapes. Here, “At the center” adds nothing to covariance. Amplitude-compensated filtering is explicitly enabled and explained in S08. A matching-looking scene therefore does not promise byte-for-byte agreement with another GPU renderer.

## The R09 cloud follows the same path

The open example contains 1353 reconstructed points. For a quick view, we take up to 256 points evenly along the sorted identifiers. This is display selection, not quality-based pruning. Camera poses, coordinates and the source-photograph connection remain intact. Physical scale is still unknown.

The first frame shrinks from 1000 × 665 to 96 × 64. Axis scales differ slightly: $s_x=96/1000=0.096$ and $s_y=64/665\approx0.096241$. Each focal length uses its axis scale; the principal point accounts for pixel boundaries:

```math
c'_x=(c_x+0.5)s_x-0.5=47.5,\qquad c'_y=(c_y+0.5)s_y-0.5=31.5.
```

The initial preview uses a spherical shape with scale

```math
s=\frac{rZ}{\sqrt{f'_xf'_y}},\qquad r=1.2\;\text{px}.
```

$Z$ is point depth in the selected initial camera; $s$ is scale in world units. The product of focal lengths has units px², so its square root returns px. Dividing $rZ$ by that root returns world units. When $f'_x,f'_y$ are similar and a point is close to the optical axis, its footprint scale is near 1.2 px. Away from the axis, depth scale also enters $J$, so the equality is not exact.

These volumetric scales are stored and remain fixed when the camera moves. Recomputing them would change the scene itself, not just the view. All selected splats have opacity 0.6. Cloud colors are divided by 255, then decoded from sRGB to linear RGB.

Holes between points, blurred details and incorrect density are expected. Cameras and a cloud do not yet solve the task of fitting shape, color and splat count to images. The held-out frame is not used for such fitting; this experiment has no training at all.

```python
from PIL import Image
sfm = json.loads((ROOT/'data/sfm-example/scene.json').read_text(encoding='utf8'))
initial = scene_from_sfm(sfm, width=96, max_points=256)
image = render_image(initial)
print(initial['provenance'])
print('Camera:', initial['camera']['intrinsics'])
photo = Image.open(ROOT/'data/sfm-example/images'/initial['provenance']['source_view'])
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].imshow(photo); axes[0].set_title('Source photograph')
axes[1].imshow(image['srgb']); axes[1].set_title('Untrained point preview')
for ax in axes: ax.axis('off')
plt.tight_layout(); plt.show()
```

```text
{'kind': 'untrained-sfm-preview', 'source_view': 'DSC_4031.jpg', 'world_scale': 'unknown', 'selection': 'evenly spaced point IDs', 'radius_px': 1.2, 'source_points': 1353, 'rendered_points': 256}
Camera: [np.float64(61.074388796915656), np.float64(61.22745744051695), np.float64(47.5), np.float64(31.5)]
```

![Figure 2](../../assets/render6/en/figure-02.png)

## The scene survives closing the page

The `gs-course-render-v1` format stores image dimensions, background, camera and a splat list. Each splat has a stable identifier, world center, positive scales, wxyz quaternion, opacity and linear RGB. The `color_space` and `camera_axes` fields fix the conventions. Loading stops if these are unknown instead of guessing what the numbers mean.

The web experiment saves JSON and PNG. JSON reopens in the same experiment and is accepted by Python's `scene_loads`. The R09 preview retains `untrained-sfm-preview` provenance, its starting view, selection method and unknown scale. A filename cannot turn the result into a trained model.

The next example writes and reads an actual temporary file. It checks the reloaded image, not just equality of JSON text. The same format can also store the directional-color coefficients introduced in S07; those replace constant RGB during evaluation rather than being added to it a second time.

```python
import tempfile
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)/'gaussian-render-scene.json'
    path.write_text(scene_dumps(initial), encoding='utf8')
    restored = scene_loads(path.read_text(encoding='utf8'))
    difference = np.max(np.abs(render_image(restored)['linear']-image['linear']))
    print('Reloaded splats:', len(restored['splats']), 'maximum linear RGB difference:', difference)
    assert difference < 1e-12
```

```text
Reloaded splats: 256 maximum linear RGB difference: 0.0
```

## A changed case: what remains behind red

In the original scene, red opacity becomes 0.8 while blue stays 0.5. What linear color appears at the center pixel? What changes at its neighbor? These questions separate a splat parameter from its local weight.

<details>
<summary>Calculation</summary>

At the center, both weights are 1. Red contributes $(0.8,0,0)$. A fraction 0.2 reaches blue, so it adds $(0,0,0.1)$. The background contributes $(0.1,0.1,0.1)$. The result is $(0.9,0.1,0.2)$.

At the neighboring pixel, weight is $e^{-1/2}$. Red's local opacity is $0.8e^{-1/2}\approx0.485225$ and blue's is $0.5e^{-1/2}\approx0.303265$. The background receives $(1-0.8e^{-1/2})(1-0.5e^{-1/2})$, not a fixed fraction of 0.1. That product is the green channel.

</details>

An unexpected image can be checked in the same order as the calculation: camera conventions → projected center → covariance and units → weight → order → remaining visibility → linear RGB → display encoding. The projection approximation becomes unreliable for large nearby volumes; a $3\sigma$ shell crossing the near plane produces a warning. Center-based rejection is not exact clipping of that volume.

Each pixel now has an explainable path from scene parameters. In [S07](render-07-en.md), one splat will gain different colors from different directions; [S08](render-08-en.md) will distinguish a center sample from light over a pixel's whole area.

```python
altered = copy.deepcopy(scene)
altered['splats'][0]['opacity'] = .8
print('Center:', pixel_ledger(altered, [4, 3])['color_linear'])
print('Neighbor:', pixel_ledger(altered, [5, 3])['color_linear'])
assert np.allclose(pixel_ledger(altered, [4, 3])['color_linear'], [.9, .1, .2])
w = np.exp(-.5)
assert np.isclose(pixel_ledger(altered, [5, 3])['color_linear'][1], (1-.8*w)*(1-.5*w))
```

```text
Center: [0.9, 0.09999999999999998, 0.19999999999999996]
Neighbor: [0.8438864466122602, 0.3586619188421534, 0.5147754722298932]
```
