[Jupyter notebook](../../notebooks/en/learning-01.ipynb)


# L01. An image starts fitting its splats

In S06, parameters already produced an image. Centers and sizes, however, stayed where they had been placed by hand. Now there is a specific target: a red disk and a blue rectangle on white. Splats paint their version, and the difference suggests the next adjustment.

The first fit stays on a plane. Layer order is fixed and angles are zero. Each splat has a trainable center, two scales, three color components and opacity: eight numbers in total. Cameras and depth enter in L02. Here the movement of a parameter remains easy to follow.

The experiment shows the target, current image and error history. Count and placement change the starting scene; the rate multiplier can change during training. “One step” performs an actual derivative calculation and update. “Train” repeats it. Colors inside the calculation are linear; display applies the sRGB encoding from C06.

```python
%matplotlib inline
LANG = 'en'
from pathlib import Path
import sys, math, json, copy, tempfile
import numpy as np
import matplotlib.pyplot as plt
root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "static_learning_math.py").is_file())
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
import static_learning_math as lm
from camera_math import linear_to_srgb
from render_foundations import flat_scene_image, flat_scene_dumps, flat_scene_loads
t = lambda ru, en: ru if LANG == "ru" else en
```

```python
target = lm.flat_target(24)
initial = lm.flat_initial(target, count=16)
fit = lm.flat_fit(target, count=16, steps=150)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
for ax, image, title in zip(axes, [target, flat_scene_image(initial), fit["image"]],
                            [t("Образец", "Target"), t("Начало", "Initial"), t("150 шагов", "150 steps")]):
    ax.imshow(linear_to_srgb(image), origin="upper", interpolation="nearest")
    ax.set_title(title); ax.set_xlabel("x, px"); ax.set_ylabel("y, px")
plt.tight_layout(); plt.show()
print("initial/final MSE:", fit["history"][0]["loss"], fit["history"][-1]["loss"])
```

![Figure 1](../../assets/learning1/en/figure-01.png)

```text
initial/final MSE: 0.06862919652447272 0.02625297087520772
```

## The loss belongs to the whole image

The frame has width $W=24$ and height $H=24$ pixels. Coordinates $x,y$ point right and down; the upper-left pixel center is $(0,0)$. Each pixel has three color numbers: R, G and B. That gives $24\cdot24\cdot3=1728$ scalar measurements.

Let $C_{p,c}$ be a predicted color and $I_{p,c}$ its target. Index $p$ identifies a pixel and $c$ a channel. The residual $r_{p,c}=C_{p,c}-I_{p,c}$ can be negative. Squaring removes the sign; averaging prevents the loss from growing merely because more pixels were included:

```math
L=\frac{1}{3WH}\sum_{p=1}^{WH}\sum_{c=1}^{3}(C_{p,c}-I_{p,c})^2.
```

$L$ is one number, the mean squared error, MSE. Colors are dimensionless, so the loss is dimensionless too. An exact match gives $L=0$. For example, predicting $(0.7,0.2,0.1)$ instead of $(0.6,0.3,0.1)$ gives residuals $(0.1,-0.1,0)$, squares $(0.01,0.01,0)$, and mean $0.02/3\approx0.006667$.

The code averages **once over every pixel and channel**. Dividing the gradient by that count again would make movement 1728 times weaker. Such a mistake becomes particularly visible when a tiny calculation grows into a full frame.

## One pixel explains why a center moves

For a moment there is one gray channel and one splat. The sample is at $x=1$ px, center at $\mu=0$ px and scale $s=1$ px. Opacity is $o=0.5$, splat color $c=0.2$, white background $b=1$, and target color $I=0.6$. S03 already multiplied opacity by spatial weight. The same chain gives:

```math
\begin{aligned}
d&=x-\mu=1-0=1\ \mathrm{px},\\
G&=\exp[-d^2/(2s^2)]=\exp(-0.5)\approx0.606531,\\
\alpha&=oG=0.5\cdot0.606531\approx0.303265,\\
C&=\alpha c+(1-\alpha)b\approx0.757388,\\
r&=C-I\approx0.157388,\\
L&=r^2\approx0.0247709.
\end{aligned}
```

The prediction is too bright. Moving the center right brings the dark splat closer to the pixel and reduces its brightness. A derivative measures this change locally. It follows the chain backward:

```math
\frac{\partial L}{\partial\mu}=
\frac{\partial L}{\partial C}
\frac{\partial C}{\partial\alpha}
\frac{\partial\alpha}{\partial G}
\frac{\partial G}{\partial\mu}.
```

The symbol $\partial$ means a change with respect to one parameter while the others stay fixed. The first three factors are $2(C-I)$, $c-b$ and $o$. The last one also breaks apart: differentiating the exponential gives $G$, differentiating its exponent $-d^2/(2s^2)$ with respect to $d$ gives $-d/s^2$, and differentiating $d=x-\mu$ with respect to $\mu$ gives $-1$. The two minus signs cancel:

```math
\frac{\partial G}{\partial\mu}=G\frac{x-\mu}{s^2}.
```

Substituting every value:

```math
\begin{aligned}
\frac{\partial L}{\partial\mu}
&\approx0.314775\cdot(-0.8)\cdot0.5\cdot0.606531\cdot1\\
&\approx-0.0763684\ \mathrm{px}^{-1}.
\end{aligned}
```

The negative derivative says that a small rightward center shift reduces the loss. An update subtracts the derivative multiplied by learning rate $\eta$:

```math
\mu_{\mathrm{new}}=\mu-\eta\frac{\partial L}{\partial\mu}.
```

With $\eta=1\ \mathrm{px}^2$, the new center is $0.0763684$ px and a new render gives loss about $0.0192922$. Units agree: $\mathrm{px}^2\cdot\mathrm{px}^{-1}=\mathrm{px}$. A color parameter uses different units, so the same numerical learning rate does not mean the same motion for every parameter group.

```python
chain = lm.one_pixel_chain()
for name, value in chain.items():
    print(name, value)
for eta in (1, 10, 30):
    new_center = -eta * chain["gradient_center"]
    print("eta, center, new loss:", eta, new_center,
          lm.one_pixel_chain(center=new_center)["loss"])
epsilon = 1e-5
finite = (lm.one_pixel_chain(center=epsilon)["loss"]
          - lm.one_pixel_chain(center=-epsilon)["loss"]) / (2*epsilon)
assert np.isclose(finite, chain["gradient_center"], atol=1e-10)
```

```text
displacement 1.0
weight 0.6065306597126334
alpha 0.3032653298563167
prediction 0.7573877361149466
residual 0.1573877361149466
loss 0.02477089947938807
gradient_center -0.07636838993318114
factors [0.3147754722298932, -0.8, 0.5, 0.6065306597126334, 1.0]
eta, center, new loss: 1 0.07636838993318114 0.019292238357088157
eta, center, new loss: 10 0.7636838993318114 0.00012132067099635678
eta, center, new loss: 30 2.2910516979954343 0.05115448132559457
```

## The remaining parameters change the same pixel

For a flat unrotated splat, displacements $d_x=x-\mu_x$ and $d_y=y-\mu_y$ are measured in pixels. Scales $s_x,s_y$ are positive. The weight is:

```math
G=\exp\left[-\frac12\left(\frac{d_x^2}{s_x^2}+\frac{d_y^2}{s_y^2}\right)\right].
```

Each center derivative is $Gd_x/s_x^2$ or $Gd_y/s_y^2$. The scale derivative adds one small step: the derivative of $s_x^{-2}$ is $-2s_x^{-3}$. Together with $-1/2$, this gives a plus sign:

```math
\frac{\partial G}{\partial s_x}=G\frac{d_x^2}{s_x^3},\qquad
\frac{\partial G}{\partial s_y}=G\frac{d_y^2}{s_y^3}.
```

At $d_x=1$, $s_x=1$, $d_y=0$, the derivative with respect to $s_x$ is $0.606531$: widening increases the weight at a neighboring pixel. At the exact center both displacements vanish, so changing width does not change peak weight. The image and the derivative tell the same story.

For one layer, $\partial C_c/\partial c_c=\alpha$ and $\partial C_c/\partial o=G(c_c-b_c)$. Opacity collects its influence on all three channels. Red, green and blue are separate parameters, each receiving its own residual.

With several layers, overlap matters. Let $B_i$ be the color of everything **behind** splat $i$, already composited with the background. Let $T_i$ be the fraction transmitted through all layers **before** it. Then:

```math
\frac{\partial C_c}{\partial\alpha_i}=T_i(c_{i,c}-B_{i,c}),\qquad
\frac{\partial C_c}{\partial c_{i,c}}=T_i\alpha_i.
```

$B_i$, not just the white background, describes what a more opaque splat replaces. An almost opaque foreground gives $T_i$ near zero: a hidden layer receives a weak gradient. A white foreground on white can also have little signal until another color appears behind it.

The reverse pass starts from the background, accumulates $B_i$ from back to front, and uses the saved $T_i$. Each parameter collects contributions from all pixels. The factor $2(C-I)/(3WH)$ already includes the loss average.

```python
scene = lm.flat_initial(lm.flat_target(8), count=2, placement="random")
small_target = lm.flat_target(8)
result = lm.flat_loss_gradient(scene, small_target)
epsilon = 1e-5
for name in ("center_px", "scales_px", "color_linear", "opacity"):
    plus, minus = copy.deepcopy(scene), copy.deepcopy(scene)
    if name == "opacity":
        plus["layers"][0][name] += epsilon
        minus["layers"][0][name] -= epsilon
        analytic = result["gradients"][0][name]
    else:
        plus["layers"][0][name][0] += epsilon
        minus["layers"][0][name][0] -= epsilon
        analytic = result["gradients"][0][name][0]
    numerical = (lm.flat_loss_gradient(plus, small_target)["loss"]
                 - lm.flat_loss_gradient(minus, small_target)["loss"]) / (2*epsilon)
    print(name, "analytic:", analytic, "finite difference:", numerical)
    assert abs(analytic-numerical) < 2e-9
```

```text
center_px analytic: -0.0009033702092205386 finite difference: -0.0009033702091931771
scales_px analytic: -0.0007524335483652227 finite difference: -0.0007524335481068344
color_linear analytic: 0.0006431052433670957 finite difference: 0.0006431052440580842
opacity analytic: -0.003135366052185162 finite difference: -0.00313536605150988
```

## Count, initialization and step size

The update here is ordinary gradient descent, SGD. Each step uses the whole small image, so no random pixel selection occurs. Numerical base rates are 20 for centers, 5 for scales, and 3 for RGB and opacity. The slider multiplies all four. These are settings for this experiment, not universal Gaussian Splatting constants.

Parameters are bounded after an update: scales stay at least 0.25 px, and RGB and opacity remain between 0 and 1. Centers may leave the frame; their range extends from minus one to twice the largest image dimension. This projection is a separate operation after differentiation, not part of the smooth renderer. L02 replaces the scale and opacity limits with a parameterization.

The same 150 steps with 4, 16 and 36 splats give MSE about 0.035888, 0.026253 and 0.016433. More splats help describe boundaries here, but introduce more unknowns. Even 36 soft splats need not reproduce a sharp edge exactly.

For 16 splats, a grid gives 0.026253, random placement with seed 7 gives 0.023819, and a central cluster gives 0.030533. That ranking belongs to this image and budget. Initial colors are sampled at the initial centers, so placement also changes the starting palette. The remaining rules are identical.

A zero multiplier leaves parameters still. A small step moves slowly; a large one need not reduce the loss after every update. In the one-pixel example, rate 30 moves the center to 2.29105 px and raises loss from 0.02477 to 0.05115. A derivative describes a small neighborhood, not a promise about an arbitrary jump.

```python
runs = {}
for count in (4, 16, 36):
    runs[f"N={count}, grid"] = lm.flat_fit(target, count=count, steps=150)
for placement in ("random", "center"):
    runs[f"N=16, {placement}"] = lm.flat_fit(target, count=16, steps=150, placement=placement)
fig, ax = plt.subplots(figsize=(8, 3.6))
for label, result in runs.items():
    ax.plot([r["step"] for r in result["history"]],
            [r["loss"] for r in result["history"]], label=label)
    print(label, result["history"][-1]["loss"])
ax.set_xlabel(t("шаг", "step")); ax.set_ylabel("MSE, linear RGB"); ax.legend()
plt.tight_layout(); plt.show()
```

```text
N=4, grid 0.03588789268235774
N=16, grid 0.02625297087520772
N=36, grid 0.016432589910321874
N=16, random 0.023819192291705333
N=16, center 0.030533073653092182
```

![Figure 2](../../assets/learning1/en/figure-02.png)

## The scene survives closing the experiment

A PNG stores finished pixels, while scene JSON stores splats. The `gs-course-flat-linear-v1` format preserves frame size, linear background, ordered layers, centers, scales, angle, RGB and opacity. Rendering after reopening should match the original.

In the experiment, “Download scene JSON” saves the current model and the file control opens it again. Training here requires 24×24 and zero angles. The S03 editor also displays other valid flat scenes. The Python example writes a real file in a temporary directory, reads it, and compares every color. The directory disappears only after the check finishes.

This JSON is sufficient for viewing. It does not yet store the state of a more elaborate optimizer; the difference between a scene and a checkpoint becomes important in L03.

```python
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "learned-flat-scene.json"
    path.write_text(flat_scene_dumps(fit["scene"]), encoding="utf-8")
    reopened = flat_scene_loads(path.read_text(encoding="utf-8"))
    restored_image = flat_scene_image(reopened)
    difference = np.max(np.abs(restored_image-fit["image"]))
    print("maximum pixel difference after reopening:", difference)
    assert difference == 0
```

```text
maximum pixel difference after reopening: 0.0
```

## A changed example

The one-pixel chain now uses splat color 0.9 instead of 0.2, with all other values unchanged. Should the center still move right? What if a fully opaque layer appears in front of it?

<details><summary>Calculation</summary>

Now:

<div align="center">

$`\displaystyle C=0.303265\cdot0.9+0.696735\cdot1\approx0.969673.`$

</div>

The residual is $r\approx0.369673$. The factor $c-b=-0.1$ stays negative, hence the center derivative stays negative too: about $-0.0224218\ \mathrm{px}^{-1}$. Moving right still darkens the pixel, but a splat with color 0.9 cannot produce 0.6 on white at any valid opacity. Perfect placement alone cannot repair the wrong color.

A fully opaque foreground makes $T_i=0$, so the hidden splat receives zero gradient. The image can have a large error without every parameter receiving a useful direction. Visibility and color explain this better than increasing the number of steps.

</details>

For another image, count, placement and learning rate can be compared separately at the same budget, followed by inspection of where the residual remains. Soft boundaries, hidden layers and almost-white splats impose different limits. The next transition adds cameras, making insufficient observations another source of ambiguity.

```python
changed = lm.one_pixel_chain(color=.9)
print("changed prediction/gradient:", changed["prediction"], changed["gradient_center"])
assert changed["gradient_center"] < 0
```

```text
changed prediction/gradient: 0.9696734670143683 -0.02242182918264812
```
