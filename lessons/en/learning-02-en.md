[Jupyter notebook](../../notebooks/en/learning-02.ipynb)


# L02. Several cameras share one scene

The flat image in L01 could move a splat directly toward a desired pixel. In space there is one center, but different footprints in different photographs. A correction that helps the first camera can hurt the second. Training now changes shared 3D parameters and collects loss across several images.

The renderer is still the S06 renderer: 3D covariance, camera transform, local projection, screen footprint, opacity and linear color. Parameter storage changes, and a backward pass appears. The small experiment uses a synthetic scene with known parameters. The real R09 series enters the combined L07 run; a synthetic example isolates the mechanism.

Both images show one elongated Gaussian. Camera A is at the origin; camera B is translated 0.8 units to the right. “Along the ray” multiplies the center and all scales by the same number. Image A stays unchanged. Image B shows why one image is insufficient.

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
import torch
import static_training as st
from render_scene import manual_scene, render_image
```

```python
fig, axes = plt.subplots(2, 2, figsize=(8, 5.2))
for row, ray_scale in enumerate((1., 1.6)):
    for col, camera_x in enumerate((0., .8)):
        scene = lm.parameter_scene({"ray_scale": ray_scale}, camera_x)
        axes[row, col].imshow(render_image(scene)["srgb"], interpolation="nearest")
        axes[row, col].set_title(f"camera x={camera_x}, ray scale={ray_scale}")
        axes[row, col].set_xlabel("u, px"); axes[row, col].set_ylabel("v, px")
plt.tight_layout(); plt.show()
print("MSE A/B:", lm.parameter_loss({"ray_scale":1.6}))
```

![Figure 1](../../assets/learning2/en/figure-01.png)

```text
MSE A/B: {'per_camera': [1.189835452822039e-33, 0.0028130897773968274], 'mean': 0.0014065448886984137}
```

## One camera sees ratios

Camera A has focal length $f_x=16$ px and principal point $c_x=8$ px. The splat center has $X=0.15$, $Z=4$ in arbitrary world units. Its screen coordinate is:

```math
u_A=f_x\frac{X}{Z}+c_x=16\frac{0.15}{4}+8=8.6\ \mathrm{px}.
```

Multiplying coordinates by $k=1.6$ gives $X'=0.24$, $Z'=6.4$. Ratio $0.24/6.4$ equals $0.15/4$, so $u_A$ is still 8.6 px. Scales are multiplied by $k$ too. Covariance grows by $k^2$, while the projection Jacobian shrinks by $k$. Screen covariance therefore stays unchanged:

```math
\Sigma'_{2D}=\left(\frac{J}{k}\right)(k^2\Sigma)\left(\frac{J^T}{k}\right)=J\Sigma J^T.
```

Camera B stays at its original position, $C_x=0.8$. Before the scene changes, the center appears at:

```math
u_B=16\frac{0.15-0.8}{4}+8=5.4\ \mathrm{px}.
```

Afterward:

```math
u'_B=16\frac{0.24-0.8}{6.4}+8=6.6\ \mathrm{px}.
```

The 1.2 px shift produces a nonzero second-view error. At $k=1.6$, camera A's MSE is at numerical roundoff level, while B's is about 0.00281309. A zero residual in one image does not establish correct depth.

The cameras are fixed in this experiment. Scaling **both** the scene and all camera centers would restore global scale ambiguity. R09 did not recover a physical ruler: its units remain arbitrary, and color fitting does not turn them into meters.

## The cloud provides a start, not a finished surface

Each R09 point can initialize a Gaussian center. The L07 run recomputes its initial color from training observations only, after decoding sRGB into linear RGB. A stored COLMAP point color can include views reserved for validation, so it is not automatically reused for training. An initial width is needed too: near-pointlike splats influence few pixels, while huge splats cover one another's details.

A useful geometric guide is distance to nearby points. For points $p_i$ and $p_j$:

```math
d_{ij}=\sqrt{(X_i-X_j)^2+(Y_i-Y_j)^2+(Z_i-Z_j)^2}.
```

The point itself and duplicate positions are excluded from its neighbors. Widths use the complete source cloud even if a later CPU preview keeps only some splats. In a small example, the three nearest distances are 0.1, 0.2 and 0.3 units. Averaging their **squares**, then taking a square root, gives:

```math
\begin{aligned}
\overline{d^2}&=(0.01+0.04+0.09)/3\approx0.0466667,\\
s_0&=\sqrt{\overline{d^2}}\approx0.216025.
\end{aligned}
```

This is a root-mean-square distance, not the mean distance $(0.1+0.2+0.3)/3=0.2$. All three initial scales can equal $s_0$ and later train independently. A separate multiplier makes initialization narrower or wider; it is an initialization choice, not the true object size.

Distances are small on a dense surface and larger in a sparse cloud. An isolated wrong point can produce an excessively large splat. The current loader uses up to three nearest distinct positions and an explicit `scale_factor`; when fewer neighbors exist, it uses those available. It does not clamp sizes to a minimum or maximum. Adding such bounds would change the method and require comparison on the same scene. Transferring to another scene starts with checking the cloud and its scale, rather than copying a numerical coordinate learning rate.

```python
points = np.array([[0.,0.,0.],[.1,0.,0.],[0.,.2,0.],[0.,0.,.3],[2.,0.,0.]])
distances = np.linalg.norm(points[1:] - points[0], axis=1)
nearest = np.sort(distances)[:3]
scale0 = np.sqrt(np.mean(nearest**2))
print("neighbors:", nearest, "initial isotropic scale:", scale0)
assert np.isclose(scale0, .21602468994692867)
```

```text
neighbors: [0.1 0.2 0.3] initial isotropic scale: 0.21602468994692867
```

## A positive scale from any raw number

L01 clipped an undersized scale back to a boundary after an update. The spatial trainer instead stores a free parameter $\ell$ and obtains the physical scale as $s=\exp(\ell)$. With units written explicitly, $s=s_{\mathrm{ref}}\exp(\ell)$, where $s_{\mathrm{ref}}$ is one selected world unit. The logarithm applies to dimensionless ratio $s/s_{\mathrm{ref}}$, not to “meters” themselves.

Starting at $s=0.5$ units means raw parameter $\ell=\ln(0.5)\approx-0.693147$. Adding 0.1 gives:

```math
s'=\exp(-0.693147+0.1)=0.5\exp(0.1)\approx0.552585.
```

The same log-space increment gives the same relative growth. Every mathematically finite $\ell$ produces a positive scale. On a computer, very large values can still overflow the exponential; parameterization does not replace finite-value checks and sensible learning rates.

The exponential derivative from S01 completes the backward chain:

```math
\frac{\partial L}{\partial\ell}=\frac{\partial L}{\partial s}\frac{\partial s}{\partial\ell}
=\frac{\partial L}{\partial s}s.
```

If $\partial L/\partial s=0.4$ per world unit at $s=0.5$, then $\partial L/\partial\ell=0.2$. Rate 0.1 decreases $\ell$ by 0.02 and gives $s'=0.5\exp(-0.02)\approx0.490099$. It does not subtract 0.02 directly from the scale.

## Opacity stays between zero and one

Opacity $o$ is computed from raw number $a$ through a sigmoid:

```math
o=\frac{1}{1+\exp(-a)}.
```

At $a=0$, the exponential is 1, the denominator is 2 and $o=0.5$. At $a=\ln3\approx1.098612$, the exponential is $1/3$, so $o=1/(1+1/3)=0.75$. The inverse operation is called a logit:

```math
a=\ln\frac{o}{1-o},\qquad 0<o<1.
```

Exact endpoints 0 and 1 would require infinite logits. Boundary colors and opacities are therefore moved slightly into the valid interval when a trainable model is created. This is an explicit difference from the renderer, which can represent exact 0 and 1.

The derivative also consists of familiar steps. If $t=\exp(-a)$, then $dt/da=-t$. If $o=(1+t)^{-1}$, then $do/dt=-(1+t)^{-2}$. Their product is:

```math
\frac{do}{da}=\frac{t}{(1+t)^2}=o(1-o).
```

At $o=0.5$ it is 0.25; at $o=0.99$ it is 0.0099. Given outer gradient $\partial L/\partial o=0.2$, the raw gradient is 0.05 or 0.00198 respectively. Nearly saturated opacity responds weakly. A large image error alone does not enlarge this local derivative.

In constant-RGB mode, each color component uses the same logit parameterization. L04 switches directional color to SH coefficients, which form a different path from parameter to color.

## Four free numbers produce a valid rotation

The raw quadruple $u=(u_w,u_x,u_y,u_z)$ has no fixed length. Rendering first computes its norm $r$ and unit quaternion $q$:

```math
r=\sqrt{u_w^2+u_x^2+u_y^2+u_z^2},\qquad q_i=u_i/r.
```

The zero quadruple is invalid because division by zero is undefined. For $u=(2,0,0,1)$, the norm is $\sqrt5\approx2.236068$ and $q\approx(0.894427,0,0,0.447214)$. S04 already connects these numbers to a rotation matrix and covariance.

Normalization couples the components. Changing $u_z$ changes both $q_z$ and the denominator of all four coordinates. The norm derivative is $\partial r/\partial u_j=u_j/r=q_j$. In product $q_i=u_i r^{-1}$, the first part contributes $\delta_{ij}/r$ and the second $-u_iq_j/r^2$. Here $\delta_{ij}$ equals 1 for matching indices and 0 otherwise. Substituting $u_i=q_i r$ gives:

```math
\frac{\partial q_i}{\partial u_j}=\frac{\delta_{ij}-q_iq_j}{r}.
```

In our example:

```math
\begin{aligned}
\frac{\partial q_z}{\partial u_z}&=\frac{1-0.447214^2}{2.236068}\approx0.357771,\\
\frac{\partial q_w}{\partial u_z}&=-\frac{0.894427\cdot0.447214}{2.236068}\approx-0.178885.
\end{aligned}
```

If the backward pass brings $\partial L/\partial q_w=0.1$ and $\partial L/\partial q_z=0.3$, with the other components zero, the raw gradient for $u_z$ is:

```math
0.1(-0.178885)+0.3(0.357771)\approx0.0894427.
```

 Updating only $q_z$ without differentiating the norm would lose the second path.

A sphere with three equal scales has rotation-independent covariance. A zero rotation gradient is correct there, but does not exercise the rotation implementation. The check below therefore uses an elongated shape and nonzero quaternion components.

```python
trace = lm.parameter_trace()
print("scale / opacity:", trace["scale"], trace["opacity"])
print("normalized quaternion:", trace["quaternion"])
Jq = np.array(trace["normalization_jacobian"])
print("dq_w/du_z, dq_z/du_z:", Jq[0,3], Jq[3,3])
print("raw u_z gradient:", .1*Jq[0,3]+.3*Jq[3,3])
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3))
raw = np.linspace(-5, 5, 201)
sigmoid = 1/(1+np.exp(-raw))
axes[0].plot(raw, sigmoid, label=t("непрозрачность", "opacity"))
axes[0].plot(raw, sigmoid*(1-sigmoid), label=t("производная", "derivative"))
axes[0].set_xlabel(t("сырой параметр a", "raw a")); axes[0].legend()
axes[1].plot(raw[raw<1], np.exp(raw[raw<1]))
axes[1].set_xlabel(t("логарифм ширины", "raw log scale")); axes[1].set_ylabel(t("ширина, ед. мира", "scale, world units"))
plt.tight_layout(); plt.show()
```

```text
scale / opacity: 0.5 0.5
normalized quaternion: [0.8944271909999159, 0.0, 0.0, 0.4472135954999579]
dq_w/du_z, dq_z/du_z: -0.17888543819998315 0.35777087639996635
raw u_z gradient: 0.08944271909999159
```

![Figure 2](../../assets/learning2/en/figure-02.png)

## The backward pass keeps the geometry

A center has several paths to the image. Moving it changes the projected center through perspective division, but also changes Jacobian $J$ and therefore the screen shape. Holding screen covariance fixed while moving the 3D center would differentiate a different, simplified model.

For example, with $u=f_xX/Z+c_x$, the local derivatives are $\partial u/\partial X=f_x/Z$ and $\partial u/\partial Z=-f_xX/Z^2$. At $f_x=16$, $X=0.15$, $Z=4$, these are 4 px per world unit and −0.15 px per depth unit. The projected-center contribution is only one part of the depth gradient. Other paths pass through entries of $J$, the footprint shape and then the pixels.

PyTorch records operations and multiplies their local derivatives in reverse order. When one parameter affects several paths, their contributions add. This is the M03 chain rule applied to the entire graph. [PyTorch's autograd explanation](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) describes that mechanism and gradient accumulation.

A check goes beyond observing that a program returned a number. A central difference changes one **raw** parameter by $+\varepsilon$ and $-\varepsilon$, rerenders the entire scene twice and divides the loss difference by $2\varepsilon$. The test uses float64 and $\varepsilon=10^{-5}$. Too large an interval is no longer local; too small an interval subtracts nearly identical numbers.

The constant 0.6 comparison image below is a diagnostic target chosen to give all active groups a signal. The check covers centers, log scales, raw quaternions, opacity logits and RGB logits. SH is disabled: its absent gradient does not count as directional-color validation. That comes in L04.

Depth sorting and clipping behind the camera are discrete decisions. The ordinary backward pass describes the current ordering and visible set. Swapping two depths or crossing the near plane changes a branch; a central difference across such a boundary need not match a local gradient.

## From covariance change to pixel loss

Before the automatic check, the shape path can be expanded by hand. Let $\Sigma$ be world covariance and $A=JW$ the product of the projection Jacobian and world-to-camera rotation. Matrix $A$ has shape $2\times3$ and maps a small spatial displacement to the screen. Screen covariance $S=A\Sigma A^T$ has units px². Its inverse $Q=S^{-1}$ has units px⁻². For pixel offset $e$ from the projected center, measured in pixels, the squared relative distance is $\rho=e^TQe$. Here $\rho$ is one dimensionless number, not a quaternion.

Notation $d$ now enters the calculation. In $dS$, it means the **linear part of a matrix change** under a very small parameter change. If parameter $p$ receives increment $dp$, then $dS=(\partial S/\partial p)dp$. It describes sensitivity, not another scene matrix. Terms containing two small increments do not belong to the first derivative.

The inverse is defined by $QS=I$. Temporarily write complete finite increments as $\Delta Q,\Delta S$: $\Delta$ denotes the new value minus the old. Then:

```math
\begin{aligned}
(Q+\Delta Q)(S+\Delta S)&=I,\\
QS+Q\,\Delta S+\Delta Q\,S+\Delta Q\,\Delta S&=I.
\end{aligned}
```

Extracting the linear part removes the product of increments $\Delta Q\,\Delta S$. The linear parts of the remaining increments are $dQ,dS$. The old $QS=I$ cancels, leaving $Q\,dS+dQ\,S=0$. Multiplication **on the right** by $Q$ removes $S$ from the second term because $SQ=I$:

```math
dQ=-Q\,(dS)\,Q.
```

Order matters: matrices generally cannot be swapped. This rule explains why widening a covariance reduces its inverse, rather than treating inversion as an unexplained library operation.

The projection of shape now follows the product rule for three factors:

```math
dS=(dA)\Sigma A^T+A(d\Sigma)A^T+A\Sigma(dA)^T.
```

A size or rotation change keeps the center and $A$ fixed, leaving the middle term. A depth change also changes $J$, hence $A$: the outer terms must remain. This split distinguishes the full geometry gradient from movement of only a projected center.

## Every step down to a raw log scale

The camera is at the origin with axes aligned to the world. Focal lengths are $f_x=f_y=8$ px and the splat center is $(0,0,4)$ in world units. Its $x,y$ scales are 0.5 and its $z$ scale is 0.25, without rotation. On the optical axis:

```math
A=J=\begin{bmatrix}2&0&0\\0&2&0\end{bmatrix},\qquad
\Sigma=\begin{bmatrix}0.25&0&0\\0&0.25&0\\0&0&0.0625\end{bmatrix}.
```

The 2 in $A$ is $8/4$ px per world unit. Multiplication gives $S=\mathrm{diag}(1,1)$ px² and $Q=\mathrm{diag}(1,1)$ px⁻². The queried pixel is one pixel right of the center: $e=(1,0)$. Thus $\rho=1$ and $G=\exp(-1/2)\approx0.606531$.

Use one gray channel: $o=0.5$, $c=0.2$, white background $b=1$ and target $I=0.6$. As in L01, $\alpha=oG\approx0.303265$, $C=\alpha c+(1-\alpha)b\approx0.757388$, residual $r=C-I\approx0.157388$ and loss $L=r^2\approx0.0247709$. This loss is for **one pixel and one channel**, without another whole-frame average.

The backward path from loss to $\rho$ is:

```math
\begin{aligned}
\frac{\partial L}{\partial\rho}
&=\frac{\partial L}{\partial C}
\frac{\partial C}{\partial\alpha}
\frac{\partial\alpha}{\partial G}
\frac{\partial G}{\partial\rho}\\
&=2r\,(c-b)\,o\,\left(-\frac12G\right)\\
&\approx0.314775\cdot(-0.8)\cdot0.5\cdot(-0.303265)\\
&\approx0.0381842.
\end{aligned}
```

Only raw $x$ log scale $\ell_x$ now changes. Since $s_x=\exp(\ell_x)$, its square is $s_x^2=\exp(2\ell_x)$, with derivative $2s_x^2=0.5$. Every other world-covariance entry remains fixed:

```math
\frac{\partial\Sigma}{\partial\ell_x}=
\begin{bmatrix}0.5&0&0\\0&0&0\\0&0&0\end{bmatrix}.
```

Multiplying on both sides by $A$ transfers the change to the screen. Its only nonzero entry becomes $2\cdot0.5\cdot2=2$:

```math
\frac{\partial S}{\partial\ell_x}=
A\frac{\partial\Sigma}{\partial\ell_x}A^T=
\begin{bmatrix}2&0\\0&0\end{bmatrix}.
```

The inverse-matrix rule now acts on concrete numbers:

```math
\frac{\partial Q}{\partial\ell_x}=
-Q\frac{\partial S}{\partial\ell_x}Q=
\begin{bmatrix}-2&0\\0&0\end{bmatrix}.
```

Offset $e=(1,0)$ has not changed, so $\partial\rho/\partial\ell_x=e^T(\partial Q/\partial\ell_x)e=-2$. The final factor connects shape to loss:

```math
\frac{\partial L}{\partial\ell_x}=0.0381842\cdot(-2)\approx-0.0763684.
```

The negative sign requests a larger log scale: a wider dark splat covers more of the excessively bright neighboring pixel. An ordinary rate-0.1 step gives $\ell_x\approx-0.68551034$ instead of $\ln0.5\approx-0.69314718$. Scale becomes about 0.503833, and a full rerender gives loss 0.02419333. No step is missing between inverse covariance and the actual trainable number.

## Depth changes loss even when the screen center stays still

The same center lies on the optical axis, with $X=Y=0$. Changing $Z$ leaves its projected center at the principal point. The $u,v$ path therefore contributes zero. Yet a distant splat appears narrower, so the neighboring pixel's loss still changes.

World covariance is now fixed, while $A=(8/Z)[I_2\;0]$. The derivative of $1/Z$ is $-1/Z^2$, hence $\partial A/\partial Z=-A/Z$. The two outer product-rule terms give:

```math
\begin{aligned}
\frac{\partial S}{\partial Z}
&=\left(-\frac{A}{Z}\right)\Sigma A^T
+A\Sigma\left(-\frac{A^T}{Z}\right)\\
&=-\frac{S}{Z}-\frac{S}{Z}=-\frac{2S}{Z}.
\end{aligned}
```

At $Z=4$ and $S=I_2$, this is $-0.5I_2$ px² per world unit. The remaining chain is already known:

```math
\begin{aligned}
\frac{\partial Q}{\partial Z}&=-I_2(-0.5I_2)I_2=0.5I_2,\\
\frac{\partial\rho}{\partial Z}&=(1,0)(0.5I_2)(1,0)^T=0.5,\\
\frac{\partial L}{\partial Z}&=0.0381842\cdot0.5\approx0.0190921.
\end{aligned}
```

The positive derivative has units of loss per world unit. Decreasing depth widens the splat slightly and reduces the loss. Rate 0.1 gives $Z'\approx3.99809079$ and new $L\approx0.02473446$. A backward pass through only the screen center would incorrectly return zero. Away from the optical axis, movement of $u,v$ and the other changes of $J$ contribute as well.

## Rotation: from a raw quaternion to a new pixel

The scales now differ: $(0.5,0.25,0.15)$ world units. Camera, depth and queried pixel stay the same. Normalizing raw quadruple $u=(2,0,0,1)$ gives $q_w=2/\sqrt5$, $q_z=1/\sqrt5$, with the other components zero. This rotates around $z$. In the screen plane, its rotation and squared scales after the camera's factor-two magnification are:

```math
R=\begin{bmatrix}0.6&-0.8\\0.8&0.6\end{bmatrix},\qquad
D=\begin{bmatrix}1&0\\0&0.25\end{bmatrix}.
```

The 2D notation suffices here because camera and world axes coincide, $f_x=f_y$, the center is on the optical axis, and rotation mixes only $x,y$. The full 3D renderer below checks the same numbers.

First, the forward pass:

```math
S=RDR^T=\begin{bmatrix}0.52&0.36\\0.36&0.73\end{bmatrix}.
```

Its determinant is $0.52\cdot0.73-0.36^2=0.25$. The inverse swaps diagonal entries, negates the off-diagonal entries and divides by the determinant:

```math
Q=\frac1{0.25}\begin{bmatrix}0.73&-0.36\\-0.36&0.52\end{bmatrix}
=\begin{bmatrix}2.92&-1.44\\-1.44&2.08\end{bmatrix}.
```

At $e=(1,0)$, this gives $\rho=2.92$, $G=\exp(-1.46)\approx0.23223627$, $\alpha\approx0.11611814$, $C\approx0.90710549$, $r\approx0.30710549$ and $L\approx0.09431378$. The color chain gives $\partial L/\partial\rho\approx0.028528414$.

One raw component $u_z$ changes, not a ready-made angle. The normalization above gave:

```math
\frac{\partial q_w}{\partial u_z}=-\frac{2}{5\sqrt5},\qquad
\frac{\partial q_z}{\partial u_z}=\frac{4}{5\sqrt5}.
```

The quaternion matrix has $R_{00}=R_{11}=1-2q_z^2$, $R_{01}=-2q_wq_z$ and $R_{10}=2q_wq_z$. For example:

```math
\begin{aligned}
\frac{\partial R_{00}}{\partial u_z}
&=-4q_z\frac{\partial q_z}{\partial u_z}
=-4\frac1{\sqrt5}\frac4{5\sqrt5}=-0.64,\\
\frac{\partial R_{01}}{\partial u_z}
&=-2\left(q_z\frac{\partial q_w}{\partial u_z}
+q_w\frac{\partial q_z}{\partial u_z}\right)\\
&=-2(-0.08+0.32)=-0.48.
\end{aligned}
```

The remaining entries give $\partial R_{10}/\partial u_z=0.48$ and $\partial R_{11}/\partial u_z=-0.64$. Calling this whole derivative matrix $R'$:

```math
R'=\begin{bmatrix}-0.64&-0.48\\0.48&-0.64\end{bmatrix}.
```

Shape changes on both sides of $RDR^T$. The first term and its transpose give:

```math
R'DR^T=\begin{bmatrix}-0.288&-0.584\\0.416&0.288\end{bmatrix},
```

```math
\frac{\partial S}{\partial u_z}=R'DR^T+RD(R')^T
=\begin{bmatrix}-0.576&-0.168\\-0.168&0.576\end{bmatrix}.
```

The two products in the inverse-matrix rule give:

```math
Q\frac{\partial S}{\partial u_z}=
\begin{bmatrix}-1.44&-1.32\\0.48&1.44\end{bmatrix},
```

```math
\frac{\partial Q}{\partial u_z}=-Q\frac{\partial S}{\partial u_z}Q
=\begin{bmatrix}2.304&0.672\\0.672&-2.304\end{bmatrix}.
```

The queried pixel lies on the $x$ axis, selecting the first diagonal entry: $\partial\rho/\partial u_z=2.304$. The final product is:

```math
\frac{\partial L}{\partial u_z}=0.028528414\cdot2.304\approx0.065729466.
```

An ordinary rate-0.1 step changes $u_z$ from 1 to 0.99342705. Renormalizing and rerendering gives $G\approx0.23400647$ and loss $L\approx0.09387937$. Weight at the right-hand pixel increased because the elongated footprint rotated slightly toward it. This is the full path from loss to a **raw** rotation component, with every intermediate matrix.

```python
# One pixel and one gray channel: no whole-image mean in this diagnostic.
for kind in ("scale", "depth", "rotation"):
    hand = lm.shape_backward_example(kind)
    model = st.GaussianModel.from_scene(hand["scene"], dtype=torch.float64)
    if kind == "rotation":
        # Raw norm matters to the derivative, even though rendering normalizes it.
        with torch.no_grad():
            model.quaternions[0] = torch.tensor(hand["raw_quaternion"], dtype=model.dtype)
    pixel = st.render(model).image[3, 5, 0]
    loss = (pixel-.6)**2
    loss.backward()
    parameter = getattr(model, hand["group"])
    index = tuple(hand["index"])
    automatic = parameter.grad[index].item()
    print(kind, "hand:", hand["gradient"], "autograd:", automatic)
    print("S =", np.array(hand["S"]), "dS =", np.array(hand["dS"]), sep="\n")
    print("Q =", np.array(hand["Q"]), "dQ =", np.array(hand["dQ"]), sep="\n")
    assert np.isclose(automatic, hand["gradient"], rtol=0, atol=2e-14)
    with torch.no_grad():
        parameter[index] -= .1 * automatic
        new_loss = (st.render(model).image[3,5,0]-.6)**2
    print("loss before/after:", loss.item(), new_loss.item())
    assert new_loss < loss

```

```text
scale hand: -0.07636838993318114 autograd: -0.07636838993318114
S =
[[1. 0.]
 [0. 1.]]
dS =
[[2. 0.]
 [0. 0.]]
Q =
[[1. 0.]
 [0. 1.]]
dQ =
[[-2.  0.]
 [ 0.  0.]]
loss before/after: 0.02477089947938807 0.024193325507932496
depth hand: 0.019092097483295285 autograd: 0.019092097483295285
S =
[[1. 0.]
 [0. 1.]]
dS =
[[-0.5 -0. ]
 [-0.  -0.5]]
Q =
[[1. 0.]
 [0. 1.]]
dQ =
[[0.5 0. ]
 [0.  0.5]]
loss before/after: 0.02477089947938807 0.024734462073030053
rotation hand: 0.0657294658299751 autograd: 0.06572946582997508
S =
[[0.52 0.36]
 [0.36 0.73]]
dS =
[[-0.576 -0.168]
 [-0.168  0.576]]
Q =
[[ 2.92 -1.44]
 [-1.44  2.08]]
dQ =
[[ 2.304  0.672]
 [ 0.672 -2.304]]
loss before/after: 0.09431378205453417 0.09387937396346432
```

```python
scene = manual_scene()
scene["splats"][0].update(scales=[.6,.3,.2], rotation_wxyz=[.9,.1,.2,.3],
                          color_linear=[.8,.2,.15])
scene["splats"][1]["color_linear"] = [.15,.2,.8]
model = st.GaussianModel.from_scene(scene, dtype=torch.float64)
frame = dict(camera=scene["camera"], image_size_px=scene["image_size_px"],
             target_linear=np.full((7,9,3), .6))
checks = st.gradient_check(model, frame)
for check in checks:
    print(check)
    if check["active"]:
        assert check["absolute_error"] < 1e-7
assert all(row["active"] for row in checks if row["group"] != "sh_coefficients")
```

```text
{'group': 'centers', 'active': True, 'index': [1, 2], 'analytic': 0.0054228722373759995, 'numerical': 0.005422872235982811, 'absolute_error': 1.3931885159412793e-12}
{'group': 'log_scales', 'active': True, 'index': [1, 1], 'analytic': -0.016348035098201832, 'numerical': -0.016348035100643976, 'absolute_error': 2.442143709480149e-12}
{'group': 'quaternions', 'active': True, 'index': [0, 2], 'analytic': 0.0060587762959197645, 'numerical': 0.0060587762945596415, 'absolute_error': 1.3601229517656854e-12}
{'group': 'opacity_logits', 'active': True, 'index': [1], 'analytic': -0.004651078773406487, 'numerical': -0.004651078772122119, 'absolute_error': 1.2843675775697783e-12}
{'group': 'color_logits', 'active': True, 'index': [1, 2], 'analytic': 0.0009971721606532647, 'numerical': 0.0009971721615098517, 'absolute_error': 8.565869367982426e-13}
{'group': 'sh_coefficients', 'active': False, 'index': None, 'analytic': 0.0, 'numerical': 0.0, 'absolute_error': 0.0}
```

## A shared parameter combines camera signals

For two equally sized frames, the loss is $L=(L_A+L_B)/2$. The gradient averages too: $g=(g_A+g_B)/2$. For example, $g_A=-0.06$ and $g_B=0.02$ give $g=-0.02$. The first camera requests an increase more strongly than the second requests a decrease. Equal opposing signals would cancel, prompting a check for ambiguity or inconsistent observations.

The trainer averages inside each image, then across selected cameras. Differently sized frames receive equal per-view weight; this differs from pooling all their pixels into one sum. With `batch_size=2`, both synthetic views contribute to each update. Smaller batches cycle through cameras; the step counter determines the next selection.

The following short run uses the actual shared 3D trainer. The initial scene is shifted, stretched in depth and given a different opacity. Targets come from the reference scene under two cameras. All five constant-color groups update. Adam is the chosen update mechanism for now; L03 opens every part of its arithmetic.

```python
frames = []
for index, camera_x in enumerate((0., .8)):
    reference = lm.parameter_scene(camera_x=camera_x)
    frames.append(dict(id=f"camera-{index}", camera=reference["camera"],
                       image_size_px=reference["image_size_px"],
                       target_linear=render_image(reference)["linear"]))
start = lm.parameter_scene(dict(center_x=.35, depth=4.6, log_scale=math.log(.45),
                                logit_opacity=0., quaternion_z=.5))
groups = ("centers", "log_scales", "quaternions", "opacity_logits", "color_logits")
trainer = st.StaticTrainer(st.GaussianModel.from_scene(start),
                          st.TrainingConfig(train_groups=groups, batch_size=2))
history = [trainer.step(frames) for _ in range(40)]
print("first/last pre-update MSE:", history[0]["mse"], history[-1]["mse"])
assert history[-1]["mse"] < history[0]["mse"]
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, frame in zip(axes, frames):
    result = st.render(trainer.model, frame["camera"], frame["image_size_px"])
    ax.imshow(linear_to_srgb(result.image.detach().numpy()), interpolation="nearest")
    ax.set_title(frame["id"]); ax.set_xlabel("u, px")
plt.tight_layout(); plt.show()
```

```text
first/last pre-update MSE: 0.002401342737632425 0.00029004641261799275
```

![Figure 3](../../assets/learning2/en/figure-03.png)

## What a new view actually checks

Two cameras reduce ambiguity but do not guarantee a correct surface. Their rays can be nearly parallel; a highlight can need different colors; a pose error can shift every footprint. Free geometry may partly hide a camera error by deforming the scene. A low training loss does not distinguish those causes.

In a changed example, both cameras occupy the same point. What happens to the along-ray scaling experiment? Why does doubling the raw quaternion fail to rotate the splat?

<details><summary>Discussion</summary>

Coincident cameras provide the same geometric constraint. Their image errors again fail to detect joint scaling of center and sizes along the ray. Two files do not necessarily provide two independent observations.

For $u'=2u$, the norm is $r'=2r$, hence $q'=2u/(2r)=q$. A radial change of the raw quadruple leaves rotation unchanged. Normalization has a redundant direction; this is another case where a zero gradient is not a coding error. A very small norm amplifies sensitivity through division. Starting near a normalized nonzero quaternion is more stable than starting near zero.

</details>

On another scene, coordinate conventions, frame size and intrinsics are preserved first, then multiple cameras, gradient activity and new views are compared. Abrupt sorting changes, saturated logits and incorrect poses leave different evidence. One MSE number does not explain them.
