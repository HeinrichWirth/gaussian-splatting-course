[Jupyter notebook](../../notebooks/en/render-03.ipynb)


# S03. Color, transparency and remaining visibility

A red spot lies in front of a blue one. Their centers coincide, each has opacity 0.5, and the background is white. Simply adding the colors says nothing about which lies in front. An image also needs the fraction that reaches each layer.

Here the list defines the order: the nearest layer is first. Depth geometry arrives in S06; the flat scene isolates compositing itself. Unlike the early editor, all calculations here use the linear RGB introduced in C06; sRGB encoding happens only when displaying the image.

```python
%matplotlib inline
from pathlib import Path
import sys
import math
import json
import copy
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "render_foundations.py").is_file())
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
import render_foundations as rf
from camera_math import linear_to_srgb, srgb_to_linear
LANG = 'en'
t = lambda ru, en: en if LANG == 'en' else ru
np.set_printoptions(precision=6, suppress=True)
```

```python
scene = {
    "format": rf.FLAT_FORMAT,
    "size_px": [9, 7],
    "background_linear": [1, 1, 1],
    "layers": [
        {"name": "Red", "center_px": [4, 3], "scales_px": [1, 1], "angle_deg": 0,
         "color_linear": [1, 0, 0], "opacity": .5},
        {"name": "Blue", "center_px": [4, 3], "scales_px": [1, 1], "angle_deg": 0,
         "color_linear": [0, 0, 1], "opacity": .5},
    ],
}
reverse = copy.deepcopy(scene)
reverse['layers'].reverse()
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
for ax, data, title in zip(axes, [scene, reverse],
                         [t('Красное спереди', 'Red in front'), t('Синее спереди', 'Blue in front')]):
    ax.imshow(linear_to_srgb(rf.flat_scene_image(data)), interpolation='nearest')
    ax.scatter([4], [3], marker='+', color='black', s=90)
    ax.set(title=title, xlabel='x, px', ylabel='y, px', xticks=range(9), yticks=range(7))
fig.tight_layout(); plt.show()
display(rf.flat_scene_pixel(scene, [4, 3]))
```

![Figure 1](../../assets/render3/en/figure-01.png)

```text
{'color_linear': [0.75, 0.25, 0.5],
 'layers': [{'index': 0,
   'alpha': 0.5,
   'transmittance_before': 1.0,
   'effective_weight': 0.5,
   'contribution': [0.5, 0.0, 0.0],
   'transmittance_after': 0.5,
   'name': 'Red',
   'gaussian_weight': 1.0,
   'opacity': 0.5},
  {'index': 1,
   'alpha': 0.5,
   'transmittance_before': 0.5,
   'effective_weight': 0.25,
   'contribution': [0.0, 0.0, 0.25],
   'transmittance_after': 0.25,
   'name': 'Blue',
   'gaussian_weight': 1.0,
   'opacity': 0.5}],
 'transmittance': 0.25,
 'background_contribution': [0.25, 0.25, 0.25],
 'weight_sum': 1.0}
```

## Color is stored separately from shape

A color $c=(r,g,b)$ contains three unitless numbers: red, green and blue channels. Each lies between 0 and 1 in this scene. Red is $(1,0,0)$, blue $(0,0,1)$, white $(1,1,1)$ and black $(0,0,0)$. Multiplication by 0.5 acts channel by channel: $0.5(1,0,0)=(0.5,0,0)$. Addition is channelwise too: $(0.5,0,0)+(0,0,0.25)=(0.5,0,0.25)$.

In C06, the number 0.5 had two distinct meanings. Linear 0.5 means half the relative channel light. An sRGB code of 0.5 represents about 0.214041 linear light. The encoding changes, not the red or blue primary. Scene fields therefore explicitly say `color_linear` and `background_linear`.

Shape separately provides $G(x,y)$ between 0 and 1. Opacity $o$ is one number from 0 to 1 for the whole spot. Their product gives **local alpha**:

```math
\alpha(x,y)=o\,G(x,y).
```

$\alpha$ (“alpha”) is unitless. At the center $G=1$, so opacity $o=0.5$ gives alpha 0.5. At one local width, $G\approx0.606531$ and $\alpha\approx0.303265$. Moving the query pixel changes local alpha while preserving the whole spot’s opacity parameter.

Here $o$ is a rendering parameter, not a measured thickness or physical material density. Equating Gaussian weight directly with opacity, without a separate $o$, would make every peak fully opaque. Changing $o$ leaves angle, size and color unchanged.

```python
xx = np.linspace(0, 8, 501)
weight = rf.gaussian_1d(xx, 4, 1)
fig, ax = plt.subplots(figsize=(8.5, 3.5))
ax.plot(xx, weight, label='G(x, 3)')
ax.plot(xx, .5*weight, label='α(x, 3) = 0.5 G')
ax.axvline(5, color='gray', alpha=.4)
ax.set(xlabel='x, px', ylabel=t('Доля', 'Fraction'), ylim=(0,1.05))
ax.grid(alpha=.2); ax.legend(); plt.show()
print(t('Соседний пиксель:', 'Neighbor pixel:'), rf.flat_scene_pixel(scene, [5, 3]))
```

![Figure 2](../../assets/render3/en/figure-02.png)

```text
Neighbor pixel: {'color_linear': [0.7887045304365439, 0.48543920058022716, 0.6967346701436833], 'layers': [{'index': 0, 'alpha': 0.3032653298563167, 'transmittance_before': 1.0, 'effective_weight': 0.3032653298563167, 'contribution': [0.3032653298563167, 0.0, 0.0], 'transmittance_after': 0.6967346701436833, 'name': 'Red', 'gaussian_weight': 0.6065306597126334, 'opacity': 0.5}, {'index': 1, 'alpha': 0.3032653298563167, 'transmittance_before': 0.6967346701436833, 'effective_weight': 0.21129546956345613, 'contribution': [0.0, 0.0, 0.21129546956345613], 'transmittance_after': 0.48543920058022716, 'name': 'Blue', 'gaussian_weight': 0.6065306597126334, 'opacity': 0.5}], 'transmittance': 0.48543920058022716, 'background_contribution': [0.48543920058022716, 0.48543920058022716, 0.48543920058022716], 'weight_sum': 1.0}
```

## One layer first shares its contribution with the background

One layer over an opaque background gives:

```math
C=\alpha c+(1-\alpha)B.
```

$C$ is the resulting triplet, $c$ is the layer color, and $B$ the background. All colors are linear. Alpha sets the layer’s fraction; $1-\alpha$ is the remaining background fraction. A red layer with alpha 0.5 over white gives:

```math
C=0.5(1,0,0)+0.5(1,1,1)=(1,0.5,0.5).
```

The full background is not simply added. That would give $(1.5,1,1)$ and cease to be a weighted mixture. A black layer with alpha 1 is also different from an absent layer: its RGB contribution is zero, but it blocks everything behind it. A layer with alpha 0 adds nothing and blocks nothing.

## Two layers: blue receives a fraction of what remains

Call **remaining visibility** $T$. Before the first layer, $T_1=1$: the whole pixel contribution is still available. Layer one receives fraction $T_1\alpha_1$, leaving $T_2=T_1(1-\alpha_1)$ afterward.

At the center of our scene, both Gaussian weights are 1 and both alphas are 0.5. The calculation becomes:

| Layer | G | α | T before | Fraction Tα | Color contribution | T after |
|---|---:|---:|---:|---:|---|---:|
| Red | 1 | 0.5 | 1 | 0.5 | (0.5, 0, 0) | 0.5 |
| Blue | 1 | 0.5 | 0.5 | 0.25 | (0, 0, 0.25) | 0.25 |
| White background | — | — | 0.25 | 0.25 | (0.25, 0.25, 0.25) | — |

The second row has $0.5\cdot0.5=0.25$: blue receives half of the **remaining** half. The result is:

```math
C=(0.5,0,0)+(0,0,0.25)+(0.25,0.25,0.25)=(0.75,0.25,0.5).
```

The fractions 0.5, 0.25 and 0.25 sum to 1. Encoding this triplet into sRGB makes the displayed image lighter than directly displaying the numbers 0.75, 0.25 and 0.5.

After swapping layers, blue receives 0.5, red 0.25 and the background the same 0.25. The result is $(0.5,0.25,0.75)$. Background visibility is order-independent because the product $(1-\alpha_1)(1-\alpha_2)$ is unchanged by swapping its factors. Color contributions do depend on order: the nearer color claims the available fraction first.

## Any number of layers, the same operation ledger

For layer $i$, calculate local alpha, its contribution and the new remainder:

```math
\begin{aligned}
\alpha_i&=o_iG_i,\\
w_i&=T_i\alpha_i,\\
\Delta C_i&=w_ic_i,\\
T_{i+1}&=T_i(1-\alpha_i),\qquad T_1=1.
\end{aligned}
```

$w_i$ is the layer’s final fraction of the pixel; it differs from both Gaussian weight $G_i$ and local alpha. $\Delta C_i$ is the color contribution. The triangular letter “delta” names the triplet being added, not a separate operation on it. The last remainder multiplies the background, then all triplets are added.

Repeating the same update gives a compact notation:

```math
T_i=\prod_{j=1}^{i-1}(1-\alpha_j),\qquad
C=\sum_{i=1}^{N}T_i\alpha_ic_i+T_{N+1}B.
```

The $\prod$ sign means multiplication over entries, just as $\sum$ means addition. Index $j$ visits only layers preceding the current one. Before the first layer there are no factors; an empty product is defined as 1. $N$ is the layer count. An empty scene has nothing to sum and leaves only the background.

Why do all fractions sum to 1? The update $T_{i+1}=T_i-T_i\alpha_i$ implies $w_i=T_i-T_{i+1}$. Adding these differences cancels neighboring remainders:

```math
\sum_{i=1}^{N}w_i+T_{N+1}
=(T_1-T_2)+(T_2-T_3)+\cdots+(T_N-T_{N+1})+T_{N+1}=T_1=1.
```

This is a useful implementation check: omitting the background leaves a sum below 1, and reusing a layer’s fraction can produce a wrong sum. Our ledger shows every intermediate remainder; `weight_sum` checks the total.

Stored colors are not multiplied by alpha in advance: they are straight RGB. A color already multiplied by alpha is called premultiplied. Mixing conventions darkens the image: a red contribution of 0.5 multiplied by 0.5 again becomes 0.25. [W3C describes both alpha-compositing notations](https://www.w3.org/TR/compositing-1/#simplealphacompositing). In this lesson alpha is applied exactly once, in fraction $w_i$.

```python
center = rf.flat_scene_pixel(scene, [4, 3])
neighbor = rf.flat_scene_pixel(scene, [5, 3])
assert np.allclose(center['color_linear'], [.75, .25, .5])
assert np.isclose(center['weight_sum'], 1)
for point, ledger in [([4, 3], center), ([5, 3], neighbor)]:
    print('pixel', point)
    for row in ledger['layers']:
        print(row['name'], {key: row[key] for key in ('gaussian_weight', 'alpha', 'transmittance_before',
                                                     'effective_weight', 'contribution', 'transmittance_after')})
    print('background', ledger['background_contribution'])
    print('linear', ledger['color_linear'], 'sRGB', linear_to_srgb(ledger['color_linear']))
```

```text
pixel [4, 3]
Red {'gaussian_weight': 1.0, 'alpha': 0.5, 'transmittance_before': 1.0, 'effective_weight': 0.5, 'contribution': [0.5, 0.0, 0.0], 'transmittance_after': 0.5}
Blue {'gaussian_weight': 1.0, 'alpha': 0.5, 'transmittance_before': 0.5, 'effective_weight': 0.25, 'contribution': [0.0, 0.0, 0.25], 'transmittance_after': 0.25}
background [0.25, 0.25, 0.25]
linear [0.75, 0.25, 0.5] sRGB [0.880825 0.537099 0.735357]
pixel [5, 3]
Red {'gaussian_weight': 0.6065306597126334, 'alpha': 0.3032653298563167, 'transmittance_before': 1.0, 'effective_weight': 0.3032653298563167, 'contribution': [0.3032653298563167, 0.0, 0.0], 'transmittance_after': 0.6967346701436833}
Blue {'gaussian_weight': 0.6065306597126334, 'alpha': 0.3032653298563167, 'transmittance_before': 0.6967346701436833, 'effective_weight': 0.21129546956345613, 'contribution': [0.0, 0.0, 0.21129546956345613], 'transmittance_after': 0.48543920058022716}
background [0.48543920058022716, 0.48543920058022716, 0.48543920058022716]
linear [0.7887045304365439, 0.48543920058022716, 0.6967346701436833] sRGB [0.900653 0.725684 0.852536]
```

## Encoding happens after mixing

An equal mixture of white and black makes the encoding difference visible. The linear result is $0.5\cdot1+0.5\cdot0=0.5$ in each channel. Display uses the function from C06. For a linear channel $L>0.0031308$ it is:

```math
E=1.055L^{1/2.4}-0.055.
```

$E$ is the sRGB code. For $L=0.5$, the power is about 0.749154, multiplication by 1.055 gives about 0.790357, and subtracting 0.055 gives 0.735357. The rounded 8-bit image code is $255\cdot0.735357\approx188$. Small $L$ uses the linear branch $E=12.92L$ so behavior near black is not governed by the power. Each color channel is converted separately; alpha is never passed through this curve.

Averaging the white and black **codes** instead gives 0.5, about 128 in 8 bits. Decoding that value yields only 0.214041 linear light. The image is visibly darker; this is not a layer-order error. The diagnostic is that fractions still sum to 1, but blending happened in the wrong color space.

The complete path decodes input sRGB once, performs geometry and compositing with linear colors, then encodes the output once. A real photograph may already include camera processing, tone mapping and local edits; removing the standard sRGB curve does not undo those operations. This experiment establishes an explicit color convention, not recovery of an unknown RAW image.

```python
linear_mid = .5
correct_display = float(linear_to_srgb(linear_mid))
code_mid = .5
fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
for ax, value, title in zip(axes, [correct_display, code_mid],
                         [t('Смешивание света: код 188', 'Light mixing: code 188'),
                          t('Смешивание кодов: код 128', 'Code mixing: code 128')]):
    ax.imshow(np.full((30, 50, 3), value), vmin=0, vmax=1)
    ax.set_title(title); ax.axis('off')
plt.show()
print('linear -> sRGB:', linear_mid, correct_display)
print('sRGB -> linear:', code_mid, float(srgb_to_linear(code_mid)))
```

![Figure 3](../../assets/render3/en/figure-03.png)

```text
linear -> sRGB: 0.5 0.7353569830524495
sRGB -> linear: 0.5 0.21404114048223255
```

## A flat-scene file preserves its conventions

The editor changes the selected spot’s center, two widths, rotation, linear channels and opacity. Reordering the list changes overlap. A separate query point moves the crosshair and ledger while preserving the image. The background participates in the calculation, so changing it affects only the fraction left by the layers.

The `gs-course-flat-linear-v1` file stores image size, background and an ordered list of spots. Pixel centers use integer coordinates: a 9 × 7 image has centers from 0 to 8 horizontally and 0 to 6 vertically. A geometric shape center may be fractional. `scales_px` contains local scales, not variances. `angle_deg` uses degrees with a positive down-right rotation. Colors are linear and not premultiplied; the first list entry is in front.

Serialization and reading below verify that the same pixels return. This describes a flat scene. There is no camera, depth, spherical harmonics or training state yet; renaming a file extension cannot make it a 3D model. S06 will reproduce the same little image using a spatial scene and a camera.

```python
scene_json = rf.flat_scene_dumps(scene)
restored = rf.flat_scene_loads(scene_json)
assert np.array_equal(rf.flat_scene_image(scene), rf.flat_scene_image(restored))
print(scene_json)
print(t('Наибольшее расхождение после чтения:', 'Maximum difference after reading:'),
      np.max(np.abs(rf.flat_scene_image(scene) - rf.flat_scene_image(restored))))
```

```text
{
  "format": "gs-course-flat-linear-v1",
  "size_px": [
    9,
    7
  ],
  "background_linear": [
    1.0,
    1.0,
    1.0
  ],
  "layers": [
    {
      "name": "Red",
      "center_px": [
        4.0,
        3.0
      ],
      "scales_px": [
        1.0,
        1.0
      ],
      "angle_deg": 0.0,
      "color_linear": [
        1.0,
        0.0,
        0.0
      ],
      "opacity": 0.5
    },
    {
      "name": "Blue",
      "center_px": [
        4.0,
        3.0
      ],
      "scales_px": [
        1.0,
        1.0
      ],
      "angle_deg": 0.0,
      "color_linear": [
        0.0,
        0.0,
        1.0
      ],
      "opacity": 0.5
    }
  ]
}
Maximum difference after reading: 0.0
```

## A different pixel and diagnostic failure cases

At neighboring pixel $(5,3)$, both weights are $\exp(-0.5)\approx0.606531$. Both alphas are therefore about 0.303265. Red receives fraction 0.303265, leaving 0.696735. Blue receives the product of 0.696735 and 0.303265, about 0.211296. About 0.485439 remains for the background. The resulting linear RGB is approximately $(0.788704,0.485439,0.696735)$. The spot has weakened toward its edge, so more white background comes through.

If red becomes fully opaque **at the center**, blue must disappear from that pixel. Blue still showing suggests a missing remainder $T$. If swapping two different translucent colors changes nothing, ordinary addition may have replaced compositing. If the image is too dark despite correct weight sums, color encoding or repeated alpha multiplication is suspect. These are different failures with different diagnostic experiments.

The algorithm has limits too. A flat layer list cannot describe intersecting surfaces with complex visibility. A Gaussian is not refractive glass: no ray direction changes here. Infinite tails can introduce faint color far from a center. A value at a pixel center also differs from the average over its area, especially for narrow spots. Depth and filtering will return to these issues while preserving the compositing arithmetic already checked.

### Blue is less opaque, and the background is black

At the center, red alpha remains 0.5 and blue alpha becomes 0.25. The background is now $(0,0,0)$. What linear color results, and what fraction still belongs to the background?

<details>
<summary>Calculation</summary>

Red receives $1\cdot0.5=0.5$, leaving 0.5. Blue receives $0.5\cdot0.25=0.125$. The remainder is $0.5\cdot0.75=0.375$. Black has a nonzero fraction but a zero color contribution: $0.375(0,0,0)=(0,0,0)$.

The result is $(0.5,0,0.125)$; the fractions sum to $0.5+0.125+0.375=1$. A white background would add 0.375 to each channel, giving $(0.875,0.375,0.5)$. Swapping the layers over black gives $(0.375,0,0.25)$, with the same background fraction 0.375.

</details>

```python
changed = rf.composite_front_to_back([[1, 0, 0], [0, 0, 1]], [.5, .25], [0, 0, 0])
assert np.allclose(changed['color_linear'], [.5, 0, .125])
assert np.isclose(changed['transmittance'], .375)
assert np.isclose(changed['weight_sum'], 1)
print(changed)
```

```text
{'color_linear': [0.5, 0.0, 0.125], 'layers': [{'index': 0, 'alpha': 0.5, 'transmittance_before': 1.0, 'effective_weight': 0.5, 'contribution': [0.5, 0.0, 0.0], 'transmittance_after': 0.5}, {'index': 1, 'alpha': 0.25, 'transmittance_before': 0.5, 'effective_weight': 0.125, 'contribution': [0.0, 0.0, 0.125], 'transmittance_after': 0.375}], 'transmittance': 0.375, 'background_contribution': [0.0, 0.0, 0.0], 'weight_sum': 1.0}
```
