[Jupyter notebook](../../notebooks/en/calibration-01.ipynb)


# R01. Unknown focal length and principal point

Five points have been marked in an image. Their positions relative to the camera are known: horizontal displacement, vertical displacement and depth have been measured for each point. Focal length in pixels and the principal point are still unknown. A wrong focal length stretches the image around its center. A wrong principal point shifts the whole image.

This experiment separates the two effects. The controlled geometry is only a starting point. In R03 the board poses will also be unknown and will have to be recovered together with the camera.

```python
%matplotlib inline
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "calibration_math.py").exists())
sys.path.insert(0, str(root))
from calibration_math import (project_camera, project_world, fit_intrinsics, euler_matrix,
    finite_jacobian, lm_step, refine, residual_metrics, fit_homography,
    intrinsics_from_homographies, pose_from_homography, synthetic_calibration, calibration_residual)
np.set_printoptions(precision=6, suppress=True)
LANG = "en"
def tr(ru, en):
    return ru if LANG == "ru" else en
```

## Two marks separate scale from shift

Camera axes point right, down and forward. Point coordinates $(X,Y,Z)$ are in metres; positive depth means $Z>0$. Dividing by depth gives dimensionless directions $x=X/Z$ and $y=Y/Z$. The distortion-free model from G04–G06 is

```math
u=f_xx+c_x,\qquad v=f_yy+c_y.
```

Here $u,v$ are measured pixel coordinates. Positive values $f_x,f_y$ convert direction into pixel displacement; $c_x,c_y$ locate the optical axis. Focal length in millimetres cannot be recovered from these values without the pixel size.

Two points are 2 m deep, one 0.4 m left of the axis and one 0.4 m right. Their directions are $-0.4/2=-0.2$ and $0.4/2=0.2$. Their measured pixel positions are 159.5 and 479.5:

```math
\begin{aligned}
159.5&=-0.2f_x+c_x,\\
479.5&= 0.2f_x+c_x,\\
479.5-159.5&=(0.2-(-0.2))f_x,\\
320&=0.4f_x,\\
f_x&=320/0.4=800\ \text{px},\\
c_x&=159.5-800(-0.2)=319.5\ \text{px}.
\end{aligned}
```

Subtraction removed the shared shift. Division by the difference in directions isolated the scale. Substitution recovered the shift. In general, $f_x=(u_2-u_1)/(x_2-x_1)$ and $c_x=u_1-f_xx_1$. Equal directions make the denominator zero: these two marks cannot separate focal length from shift.

Vertically, directions $-0.1$ and $0.1$ with pixels 157.5 and 321.5 give $f_y=(321.5-157.5)/0.2=820$ px and $c_y=239.5$ px. This principal point happens to coincide with the geometric center of a 640 × 480 image. That coincidence is not a general rule.

```python
camera_points = np.array([[-.4,-.2,2], [0,0,2], [.4,.2,2], [-.3,.3,3], [.3,-.3,3]])
true_k = np.array([800., 820., 319.5, 239.5])
exact = project_camera(camera_points, true_k)
directions = camera_points[:, :2] / camera_points[:, 2, None]
fx = (exact[2,0]-exact[0,0])/(directions[2,0]-directions[0,0])
cx = exact[0,0]-fx*directions[0,0]
print(tr("Направления и измерения [x,y,u,v]:", "Directions and measurements [x,y,u,v]:"))
print(np.column_stack([directions, exact]))
print("fx, cx:", fx, cx)
assert np.allclose([fx,cx], [800,319.5])
```

```text
Directions and measurements [x,y,u,v]:
[[ -0.2  -0.1 159.5 157.5]
 [  0.    0.  319.5 239.5]
 [  0.2   0.1 479.5 321.5]
 [ -0.1   0.1 239.5 321.5]
 [  0.1  -0.1 399.5 157.5]]
fx, cx: 800.0 319.5
```

## Five measurements need not lie on one line

A real corner detector has small localization errors. This experiment adds a known synthetic error of up to 1 px to each exact coordinate. Sine and cosine make it repeatable without a random generator. The true camera creates and independently checks the observations; it is not supplied to the fitting procedure.

Different pairs now suggest slightly different parameters. Instead of choosing a convenient pair, the fit minimizes squared residuals over all points. A horizontal residual is $r_i=f_xx_i+c_x-u_i$, in pixels; $i$ identifies a point. The cost $L=\frac12\sum_i r_i^2$ has units px². The factor $1/2$ does not change the minimum.

At the minimum, both partial derivatives vanish. A bar denotes a mean: $\bar{x}=\sum_i x_i/n$ and $\bar{u}=\sum_i u_i/n$, with $n=5$. Then

```math
\begin{aligned}
0&=\frac{\partial L}{\partial c_x}=\sum_i(f_xx_i+c_x-u_i),\\
c_x&=\bar{u}-f_x\bar{x},\\
0&=\frac{\partial L}{\partial f_x}=\sum_i x_i(f_xx_i+c_x-u_i),\\
f_x&=\frac{\sum_i(x_i-\bar{x})(u_i-\bar{u})}{\sum_i(x_i-\bar{x})^2}.
\end{aligned}
```

The substitution leading to the final fraction can now be expanded. The first equation already gives $c_x=\bar{u}-f_x\bar{x}$. The residual becomes $f_x(x_i-\bar{x})-(u_i-\bar{u})$, so the second equation is

```math
\begin{aligned}
0&=\sum_i x_i\bigl[f_x(x_i-\bar{x})-(u_i-\bar{u})\bigr],\\
f_x\sum_i x_i(x_i-\bar{x})&=\sum_i x_i(u_i-\bar{u}).
\end{aligned}
```

Write $x_i=(x_i-\bar{x})+\bar{x}$. Deviations from a mean sum to zero: $\sum_i(x_i-\bar{x})=0$ and $\sum_i(u_i-\bar{u})=0$. Thus the extra term $\bar{x}\sum_i(x_i-\bar{x})$ vanishes on the left, as does $\bar{x}\sum_i(u_i-\bar{u})$ on the right. This leaves

```math
f_x\sum_i(x_i-\bar{x})^2=\sum_i(x_i-\bar{x})(u_i-\bar{u}).
```

Dividing by the nonzero sum of squares on the left gives the fraction above. If that sum is zero, every direction is identical and these observations do not determine focal length.


The final ratio compares joint variation in direction and pixel position with the spread of directions. The horizontal directions here are $-0.2,0,0.2,-0.1,0.1$. Their mean is zero and their sum of squares is $0.04+0+0.04+0.01+0.01=0.10$. A small denominator amplifies noise: a tight cluster near one viewing ray constrains focal length poorly.

The same problem has a matrix whose rows are $[x_i,1]$. Least squares from M04 recovers $[f_x,c_x]$. The vertical problem uses rows $[y_i,1]$. The four estimates are then arranged as $[f_x,f_y,c_x,c_y]$.

```python
noise_amplitude = 1.0
i = np.arange(len(camera_points))
noise = noise_amplitude * np.column_stack([np.sin(i*1.7), np.cos(i*2.1)])
measured = exact + noise
x, u = directions[:,0], measured[:,0]
numerator = np.sum((x-x.mean())*(u-u.mean()))
denominator = np.sum((x-x.mean())**2)
manual_fx = numerator/denominator
manual_cx = u.mean()-manual_fx*x.mean()
fitted_k, singular = fit_intrinsics(camera_points, measured)
print(tr("Числитель, знаменатель:", "Numerator, denominator:"), numerator, denominator)
print(tr("Ручной fx,cx:", "Manual fx,cx:"), manual_fx, manual_cx)
print("[fx,fy,cx,cy] =", fitted_k)
print(tr("Сингулярные числа двух систем:", "Singular values of the two systems:"), singular)
assert np.allclose([manual_fx,manual_cx], fitted_k[[0,2]])
```

```text
Numerator, denominator: 80.09088458294127 0.1
Manual fx,cx: 800.9088458294127 319.5608844754473
[fx,fy,cx,cy] = [800.908846 820.072216 319.560884 239.597093]
Singular values of the two systems: [array([2.236068, 0.316228]), array([2.236068, 0.2     ])]
```

## Scale, shift and held-out points

Circles mark measured pixels; crosses show predictions. Each arrow runs from measurement to prediction, so its components equal the residual, prediction minus measurement. The initial camera uses $[720,750,329.5,229.5]$, with errors in both scale and shift. Fitting brings crosses closer to circles, but synthetic noise remains: one camera cannot explain arbitrary independent displacements of all five points.

The interactive experiment varies all four parameters and the noise amplitude separately. Its fitting button uses only the five marked points. Two more points lie along new directions and never enter the equation system. Their errors show how the fitted camera transfers beyond the fitting set. This checks a mathematical model with known geometry, not a real camera estimated from a photograph.

```python
initial_k = np.array([720.,750.,329.5,229.5])
heldout = np.array([[-.3,.1,1.5], [.2,-.1,2.5]])
heldout_measured = project_camera(heldout, true_k)
fig, axes = plt.subplots(1,2,figsize=(10,4))
for ax, k, title in zip(axes, [initial_k,fitted_k], [tr("Начало", "Initial"), tr("После подбора", "Fitted")]):
    prediction = project_camera(camera_points,k)
    ax.scatter(*measured.T,label=tr("Измерения", "Measurements"),facecolors="none",edgecolors="#47a5c6",s=65)
    ax.scatter(*prediction.T,marker="x",color="#e29545",label=tr("Расчёт", "Prediction"))
    ax.quiver(*measured.T, *(prediction-measured).T, angles="xy",scale_units="xy",scale=1,color="#e29545")
    ax.scatter(*project_camera(heldout,k).T,marker="s",color="#a16cc1",label=tr("Новые точки", "Held-out points"))
    ax.set(xlim=(100,550),ylim=(390,100),aspect="equal",xlabel="u, px",ylabel="v, px",title=title)
    ax.legend(fontsize=8)
    print(title, tr("подбор / новые точки RMS:", "fit / held-out RMS:"),
          residual_metrics(prediction,measured)["point_rms_px"],
          residual_metrics(project_camera(heldout,k),heldout_measured)["point_rms_px"])
plt.tight_layout(); plt.show()
```

```text
Initial fit / held-out RMS: 19.284612217324185 21.862194664661548
Fitted fit / held-out RMS: 0.9763305063824247 0.16080950986466475
```

![Figure 1](../../assets/calibration1/en/figure-01.png)

## A case where a clean plot is misleading

Suppose every point has direction $x=0.1$. The measured coordinate $u=399.5$ is explained equally well by $(f_x,c_x)=(800,319.5)$ and $(1000,299.5)$: $800\cdot0.1+319.5=1000\cdot0.1+299.5=399.5$. Zero error on these data does not establish focal length.

The matrix repeats the row $[0.1,1]$ and has rank 1 instead of 2. `fit_intrinsics` stops with an explanation. Changing depth along the same ray adds nothing: the direction is unchanged. Both horizontal and vertical directions need sufficient variation.

<details>
<summary>A new pair: 220 px and 420 px at directions −0.1 and 0.15</summary>

The pixel difference is $420-220=200$ px. The direction difference is $0.15-(-0.1)=0.25$. Thus $f_x=200/0.25=800$ px and $c_x=220-800(-0.1)=300$ px. The principal point is no longer at the image center. If the second measurement were 421 px instead, focal length would become $201/0.25=804$ px and the shift $220+80.4=300.4$ px. Error in one mark changes both parameters.

</details>

```python
degenerate_points = np.array([[.1,-.1,1],[.2,0,2],[.3,.3,3]])
try:
    fit_intrinsics(degenerate_points, project_camera(degenerate_points,true_k))
except ValueError as error:
    print(tr("Причина отказа:", "Reason for rejection:"), error)
for focal, principal in [(800,319.5),(1000,299.5)]:
    print("fx,cx,u =", focal, principal, focal*.1+principal)
```

```text
Reason for rejection: Repeated directions cannot separate focal length from principal point
fx,cx,u = 800 319.5 399.5
fx,cx,u = 1000 299.5 399.5
```
