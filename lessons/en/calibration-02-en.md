[Jupyter notebook](../../notebooks/en/calibration-02.ipynb)


# R02. Camera pose from known points

The camera intrinsics are already known. Eight marks occupy the corners of a small three-dimensional frame, and eight corresponding points have been measured in the image. The frame is fixed in the world, but its pose relative to the camera is unknown. Projection error will now be corrected by rotation and translation, rather than by changing focal length.

This is PnP, perspective-n-point: known spatial points are matched to pixels, and the unknown is pose. The experiment uses a small local solver with every update exposed. Reliable recovery from arbitrary photographs additionally needs suitable initialization, checks for ambiguous solutions and protection against incorrect matches.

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

## Six numbers and a direction of transformation

The frame measures 0.30 × 0.30 × 0.20 m. Its center is the world origin; corner coordinates are $X,Y=\pm0.15$ m and $Z=\pm0.10$ m. The camera uses $[f_x,f_y,c_x,c_y]=[800,820,319.5,239.5]$ px and zero distortion.

Pose here maps **world coordinates into camera coordinates**:

```math
P_c=RP_w+t,\qquad R=R_z(\gamma)R_y(\beta)R_x(\alpha).
```

$P_w$ contains three world coordinates, $R$ is a 3 × 3 matrix, and $t=[t_x,t_y,t_z]^T$ is translation in metres. A world point at zero becomes $t$, so this is the world origin expressed in camera coordinates, not the camera's world position. Camera axes point right, down and forward; there is no hidden axis swap or sign change.

G03 derived rotation about y separately. All three rotations are now needed. They specify a coordinate calculation, rather than a sequence of physical movements made by a photographer. Angle $\alpha$ belongs to x, $\beta$ to y, and $\gamma$ to z. Each rotation preserves one coordinate and mixes the other two using sine and cosine:

```math
R_x(\alpha)=\begin{bmatrix}
1&0&0\\
0&\cos\alpha&-\sin\alpha\\
0&\sin\alpha&\cos\alpha
\end{bmatrix}.
```

The first row preserves x; the second computes $y\cos\alpha-z\sin\alpha$, and the third computes $y\sin\alpha+z\cos\alpha$. Rotation about y preserves the second coordinate:

```math
R_y(\beta)=\begin{bmatrix}
\cos\beta&0&\sin\beta\\
0&1&0\\
-\sin\beta&0&\cos\beta
\end{bmatrix}.
```

Its new x is $x\cos\beta+z\sin\beta$ and new z is $-x\sin\beta+z\cos\beta$. Finally, rotation about z preserves depth:

```math
R_z(\gamma)=\begin{bmatrix}
\cos\gamma&-\sin\gamma&0\\
\sin\gamma&\cos\gamma&0\\
0&0&1
\end{bmatrix}.
```

It computes $x\cos\gamma-y\sin\gamma$ and $x\sin\gamma+y\cos\gamma$. The rightmost factor acts first: $R_xP_w$, then $R_y(R_xP_w)$, then $R_z(R_yR_xP_w)$. Each rotation receives already modified coordinates. Swapping factors therefore changes the answer in general.

The unknowns are ordered as $p=[\alpha,\beta,\gamma,t_x,t_y,t_z]$. Synthetic pixels were created using $[10,-15,5,0.03,-0.02,1.5]$; this pose is not passed to the solver. Controls use degrees, whereas NumPy sine and cosine take radians. Multiplication by $\pi/180$ gives 0.174533, −0.261799 and 0.087266 radians, respectively.

The first world point is $P_w=[-0.15,-0.15,-0.10]^T$ m. For the 10° rotation, $\cos\alpha\approx0.984807753$ and $\sin\alpha\approx0.173648178$. Subscript 1 means coordinates after the first rotation:

```math
\begin{aligned}
X_1&=-0.15,\\
Y_1&=0.984807753(-0.15)-0.173648178(-0.10)\\
&\approx-0.147721163+0.017364818=-0.130356345,\\
Z_1&=0.173648178(-0.15)+0.984807753(-0.10)\\
&\approx-0.026047227-0.098480775=-0.124528002.
\end{aligned}
```

Thus $R_xP_w\approx[-0.15,-0.130356345,-0.124528002]^T$ m. The y angle is now −15°: $\cos\beta\approx0.965925826$ and $\sin\beta\approx-0.258819045$. This second rotation uses the preceding $X_1,Y_1,Z_1$:

```math
\begin{aligned}
X_2&=0.965925826(-0.15)+(-0.258819045)(-0.124528002)\\
&\approx-0.144888874+0.032230219=-0.112658655,\\
Y_2&=-0.130356345,\\
Z_2&=-(-0.258819045)(-0.15)+0.965925826(-0.124528002)\\
&\approx-0.038822857-0.120284813=-0.159107670.
\end{aligned}
```

So

```math
R_yR_xP_w\approx\begin{bmatrix}-0.112658655\\-0.130356345\\-0.159107670\end{bmatrix}.
```

 m. For the last rotation, $\cos\gamma\approx0.996194698$ and $\sin\gamma\approx0.087155743$:

```math
\begin{aligned}
X_3&=0.996194698(-0.112658655)-0.087155743(-0.130356345)\\
&\approx-0.112229955+0.011361304=-0.100868651,\\
Y_3&=0.087155743(-0.112658655)+0.996194698(-0.130356345)\\
&\approx-0.009818849-0.129860300=-0.139679149,\\
Z_3&=-0.159107670.
\end{aligned}
```

Rotation is complete. Only now is translation $[0.03,-0.02,1.5]^T$ m added:

```math
\begin{aligned}
X_c&=-0.100868651+0.03=-0.070868651,\\
Y_c&=-0.139679149-0.02=-0.159679149,\\
Z_c&=-0.159107670+1.5=1.340892330.
\end{aligned}
```

Depth division then gives the observed pixel:

```math
\begin{aligned}
u&=800\frac{-0.070868651}{1.340892330}+319.5\approx277.2185\ \text{px},\\
v&=820\frac{-0.159679149}{1.340892330}+239.5\approx141.8509\ \text{px}.
\end{aligned}
```

Every point must lie in front of the camera: $Z_c>0$. Division by zero or negative depth is not made valid by a superficially plausible image. Negative intermediate values $Z_1,Z_2,Z_3$ are allowed: before translation, these are not yet the point's camera coordinates.

```python
points = np.array([[x,y,z] for z in [-.1,.1] for y in [-.15,.15] for x in [-.15,.15]])
k = np.array([800.,820.,319.5,239.5])
observation_pose = np.array([10.,-15.,5.,.03,-.02,1.5])
measured = project_world(points,k,observation_pose)
camera_point = euler_matrix(observation_pose[:3]) @ points[0] + observation_pose[3:]
print(tr("Первая точка в камере, м:", "First camera-space point, m:"), camera_point)
print(tr("Первый измеренный пиксель:", "First measured pixel:"), measured[0])
print(tr("Все соответствия [X,Y,Z,u,v]:", "All correspondences [X,Y,Z,u,v]:"))
print(np.column_stack([points,measured]))
```

```text
First camera-space point, m: [-0.070869 -0.159679  1.340892]
First measured pixel: [277.218514 141.85092 ]
All correspondences [X,Y,Z,u,v]:
[[ -0.15      -0.15      -0.1      277.218514 141.85092 ]
 [  0.15      -0.15      -0.1      442.334297 161.795246]
 [ -0.15       0.15      -0.1      256.217108 318.165469]
 [  0.15       0.15      -0.1      416.7866   328.106335]
 [ -0.15      -0.15       0.1      257.520048 133.07616 ]
 [  0.15      -0.15       0.1      404.060474 151.085433]
 [ -0.15       0.15       0.1      239.671887 288.459224]
 [  0.15       0.15       0.1      382.60315  298.650412]]
```

## Starting without the answer

The initial rotation is zero, as are x and y translation. Depth needs a rough scale estimate. If a 0.30 m-wide frame occupies approximately 150 px, the relation $w=f_xW/Z$ gives $Z\approx800\cdot0.30/150=1.6$ m. This is a coarse starting hypothesis, not the exact measured width of the rotated synthetic frame. It does not use the hidden true pose.

The first point initially projects to $(239.5,157.5)$ px. Residuals always mean **prediction minus measurement**: $r_u=239.5-277.2185=-37.7185$ px and $r_v=157.5-141.8509=15.6491$ px. The predicted mark is therefore too far left and too low.

Residuals from all eight points form a vector of 16 values: first $r_u,r_v$ for the first point, then the second, and so on. The cost $L=\frac12r^Tr$ is half the sum of the 16 squared values. Its initial value is about 3352.4798 px².

Updating six parameters together requires their effects on all pixels. The Jacobian $J$ has 16 rows and 6 columns. Each column describes how the 16 residuals change when one parameter changes.

```python
initial_pose = np.array([0.,0.,0.,0.,0.,1.6])
scales = np.array([20.,20.,20.,.2,.2,1.])
def residual(pose):
    return (project_world(points,k,pose)-measured).ravel()
print(tr("Начальные остатки, px:", "Initial residuals, px:"), residual(initial_pose))
print("L =", .5 * np.sum(residual(initial_pose)**2))
jacobian = finite_jacobian(residual,initial_pose,scales)
print("J.shape =", jacobian.shape)
print(tr("Первая строка J:", "First row of J:"),jacobian[0])
```

```text
Initial residuals, px: [-37.718514  15.64908  -42.834297  -4.295246 -16.717108   3.334531
 -17.2866    -6.606335  -8.608283  34.070899 -13.972239  16.061626
   9.239878  23.393717   7.485085  13.202529]
L = 3352.4798483540553
J.shape = (16, 6)
First row of J: [ -2.792527 -15.824319  27.925268 106.666667   0.        53.333333]
```

## A degree and a metre should not imply the same update

The raw parameters have different units. We introduce scales $s=[20,20,20,0.2,0.2,1]$: the first three are degrees, the last three metres. A dimensionless update $q$ becomes $p_{\mathrm{new}}=p+s\odot q$, where $\odot$ denotes elementwise multiplication. For example, $q_{t_x}=0.1$ means $0.2\cdot0.1=0.02$ m of translation. These scales set the size of a convenient update, not a limit on possible motion.

Two probes estimate each derivative. With $\varepsilon=10^{-5}$, parameter $j$ changes by $\pm\varepsilon s_j$:

```math
J_{ij}\approx\frac{r_i(p+\varepsilon s_je_j)-r_i(p-\varepsilon s_je_j)}{2\varepsilon}.
```

The vector $e_j$ is zero except for a one at position $j$, so only one parameter changes. An angular probe is $20\cdot10^{-5}=0.0002$ degrees; an x-translation probe is $0.2\cdot10^{-5}=0.000002$ m. The denominator refers to the dimensionless update, so columns of $J$ are pixels per unit of $q$.

For the first point at the initial pose, $Z_c=1.5$ m. The projection formula gives a derivative with respect to $t_x$ of $800/1.5=533.3333$ px/m. Multiplication by the 0.2 m scale produces 106.6667 px. The numerical Jacobian confirms this value.

The local residual model is $r(p+s\odot q)\approx r+Jq$. A Levenberg–Marquardt update minimizes $\frac12\|r+Jq\|^2+\frac\lambda2\|q\|^2$. The first term reduces pixel errors; the second limits trust in a large step of the linear approximation. Here $\lambda\ge0$ has units px² for the dimensionless $q$:

```math
\begin{aligned}
0&=J^T(r+Jq)+\lambda q,\\
(J^TJ+\lambda I)q&=-J^Tr.
\end{aligned}
```

$I$ is the 6 × 6 identity matrix. The implementation solves the equivalent augmented least-squares system with rows $[J;\sqrt\lambda I]$ and target $[-r;0]$. This avoids explicitly inverting $J^TJ$ and further worsening its conditioning.

With $\lambda=1$, the first update is approximately

```math
\begin{bmatrix}0.592311\\-0.733871\\0.337161\\0.160043\\-0.106938\\-0.052688\end{bmatrix}.
```

 For example, the new x angle is $0+20\cdot0.592311=11.8462$ degrees and x translation is $0+0.2\cdot0.160043=0.032009$ m. Full projection at the proposed pose reduces cost from 3352.4798 to 134.8712 px².

```python
damping = 1.0
r = residual(initial_pose)
augmented = np.vstack([jacobian,np.sqrt(damping)*np.eye(6)])
target = np.r_[-r,np.zeros(6)]
delta = np.linalg.lstsq(augmented,target,rcond=None)[0]
candidate = initial_pose+scales*delta
first = lm_step(residual,initial_pose,scales,damping)
print("q =",delta)
print(tr("Предложенная поза:", "Proposed pose:"),candidate)
print("L:",first["cost_before"],"->",first["cost_candidate"],tr("принят:","accepted:"),first["accepted"])
assert np.allclose(candidate,first["candidate"])
assert np.isclose(jacobian[0,3],800/1.5*.2)
fitted_pose,trace = refine(residual,initial_pose,scales)
print(tr("Итоговая поза:", "Fitted pose:"),fitted_pose)
for row in trace:
    print(row)
```

```text
q = [ 0.592311 -0.733871  0.337161  0.160043 -0.106938 -0.052688]
Proposed pose: [ 11.846228 -14.677423   6.743217   0.032009  -0.021388   1.547312]
L: 3352.4798483540553 -> 134.87116223652126 accepted: True
Fitted pose: [ 10.   -15.     5.     0.03  -0.02   1.5 ]
{'cost_before': 3352.4798483540553, 'cost_candidate': 134.87116223652126, 'accepted': True, 'damping': 1.0, 'step': 1}
{'cost_before': 134.87116223652126, 'cost_candidate': 0.11409020038524784, 'accepted': True, 'damping': 0.3333333333333333, 'step': 2}
{'cost_before': 0.11409020038524784, 'cost_candidate': 1.3521434933557318e-07, 'accepted': True, 'damping': 0.1111111111111111, 'step': 3}
{'cost_before': 1.3521434933557318e-07, 'cost_candidate': 3.500901427343616e-18, 'accepted': True, 'damping': 0.037037037037037035, 'step': 4}
{'cost_before': 3.500901427343616e-18, 'cost_candidate': 3.6350710512584224e-27, 'accepted': True, 'damping': 0.012345679012345678, 'step': 5}
```

## A proposed update is not yet an accepted update

After the linear calculation, the full projection is evaluated again. The update is accepted only if the actual cost decreases; then $\lambda$ is divided by 3. If cost rises or a depth becomes invalid, the old pose remains and $\lambda$ is multiplied by 10. The next attempt penalizes the update more strongly. This check matters especially for large rotations, where a linear approximation quickly becomes inaccurate.

The exact synthetic observations here allow five accepted steps to reduce error almost to zero. A real photograph generally does not permit zero residuals. Arrows run from measured points to predicted points: prediction minus measurement. The plot and trace show actual cost, not just the linear model's prediction. Stopping occurs after a very small accepted dimensionless update or a limit on attempts. Stopping alone does not establish that the pose is correct.

```python
fig, axes = plt.subplots(1,2,figsize=(10,4))
for pose,color,label in [(initial_pose,"#db944c",tr("Начало", "Initial")),(fitted_pose,"#8b6fbb",tr("Подбор", "Fit"))]:
    prediction = project_world(points,k,pose)
    axes[0].scatter(*prediction.T,marker="x",color=color,label=label)
    axes[0].quiver(*measured.T,*(prediction-measured).T,angles="xy",scale_units="xy",scale=1,color=color)
axes[0].scatter(*measured.T,facecolors="none",edgecolors="#3796a9",s=75,label=tr("Измерения", "Measurements"))
axes[0].set(xlabel="u, px",ylabel="v, px",aspect="equal",ylim=(370,90))
axes[0].legend(fontsize=8)
costs=[row["cost_before"] for row in trace]+[.5*np.sum(residual(fitted_pose)**2)]
axes[1].semilogy(np.maximum(costs,1e-24),"o-",color="#3796a9")
axes[1].set(xlabel=tr("Попытка", "Attempt"),ylabel="L, px²",title=tr("Полная цена", "Actual cost"))
plt.tight_layout();plt.show()
```

![Figure 1](../../assets/calibration2/en/figure-01.png)

## Translation is not the camera center

From $P_c=RP_w+t$, the inverse is $P_w=R^TP_c-R^Tt$. The camera center has zero coordinates in its own frame, so its world position is $C=-R^Tt$, not $t$. Here it is approximately $[-0.415412,-0.228136,-1.423617]$ m. The large apparent difference from $[0.03,-0.02,1.5]$ comes from reversing the transformation and rotating the axes.

Three new frame marks were excluded from fitting: $[0,-0.15,0]$, $[0.15,0,0]$, and $[0,0.15,0.1]$ m. Their projections are checked using the fitted pose without any additional refinement. Minimum depth is also checked for every original mark.

```python
rotation = euler_matrix(fitted_pose[:3])
translation = fitted_pose[3:]
center = -rotation.T @ translation
camera_points = points @ rotation.T+translation
recovered_world = camera_points @ rotation+center
heldout = np.array([[0,-.15,0],[.15,0,0],[0,.15,.1]])
heldout_error = residual_metrics(project_world(heldout,k,fitted_pose),project_world(heldout,k,observation_pose))
print("C, m =",center)
print(tr("Минимальная глубина, м:", "Minimum depth, m:"),camera_points[:,2].min())
print(tr("Новые точки:", "Held-out points:"),heldout_error)
assert np.allclose(recovered_world,points)
bad_pose = initial_pose.copy();bad_pose[5]=-.2
try:
    residual(bad_pose)
except ValueError as error:
    print(tr("Недопустимая поза:", "Invalid pose:"),error)
```

```text
C, m = [-0.415412 -0.228136 -1.423617]
Minimum depth, m: 1.340892330053724
Held-out points: {'sse': 3.2311742677852644e-27, 'component_mae_px': 9.473903143468002e-15, 'component_mse_px2': 5.385290446308774e-28, 'point_rms_px': 3.2818563180946156e-14, 'max_point_error_px': 5.684341886080802e-14}
Invalid pose: Focal lengths and all camera depths must be positive
```

## Collinear marks leave one motion invisible

If all world points lie on the x axis, rotation about that axis moves none of them. The Jacobian column for the x angle becomes zero, and one singular value vanishes. No amount of pixel precision can recover an invisible rotation from those marks.

A planar target has a different ambiguity: from some viewpoints, several poses produce very similar pixels. Spatially distributed points and tilted views help separate solutions. An incorrect mark-to-pixel correspondence adds another failure mode; local quadratic fitting cannot recognize it on its own. These cases return in calibration checks and relative-pose estimation.

<details>
<summary>Why does a negative residual not always require positive translation?</summary>

For one point with rotation fixed, increasing $t_x$ does move $u$ right: the derivative $f_x/Z_c$ is positive. But the complete residual also depends on rotation, depth and all other points. A joint update minimizes all 16 components. The sign of one error therefore does not determine the sign of every one of the six parameters.

</details>

```python
line = np.column_stack([np.linspace(-.15,.15,8),np.zeros(8),np.zeros(8)])
line_measured = project_world(line,k,observation_pose)
line_function = lambda pose: (project_world(line,k,pose)-line_measured).ravel()
line_j = finite_jacobian(line_function,observation_pose,scales)
print(tr("Сингулярные числа для прямой:", "Singular values for a line:"),np.linalg.svd(line_j,compute_uv=False))
rotated = observation_pose.copy(); rotated[0]+=40
print(tr("Изменение пикселей после +40° вокруг прямой:", "Pixel change after +40° about the line:"),
      np.max(np.abs(project_world(line,k,rotated)-line_measured)))
assert np.allclose(line_j[:,0],0)
assert np.allclose(project_world(line,k,rotated),line_measured)
```

```text
Singular values for a line: [310.296812 302.894756  95.475286  51.198349   2.923646   0.      ]
Pixel change after +40° about the line: 0.0
```
