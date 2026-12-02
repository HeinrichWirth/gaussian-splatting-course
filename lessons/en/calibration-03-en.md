[Jupyter notebook](../../notebooks/en/calibration-03.ipynb)


# R03. Full calibration from several views

So far, one part of the answer was known in advance: either point positions relative to the camera or the camera intrinsics. A photograph of a chessboard usually provides neither. What is known is the arrangement of corners on a flat board and their pixel positions. One view does not reliably separate focal length, tilt and distance.

Rotating the board supplies different constraints on the same camera. Each view first yields a transformation from the board plane to the image. Its columns then give initial intrinsics and poses. Finally, all parameters are refined together against pixel residuals. A small NumPy experiment follows that entire path before a real OpenCV photographic series puts the interpretation to work.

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

## Twenty points and four board poses

The teaching scene has 5 columns and 4 rows, spaced 0.08 m apart, with the board center at its coordinate origin. For column $j=0,1,2,3,4$ and row $i=0,1,2,3$, coordinates are $X=(j-2)0.08$, $Y=(i-1.5)0.08$, $Z=0$ m. The first point is $[-0.16,-0.12,0]$ and the last is $[0.16,0.12,0]$.

Four distinct tilts give $4\cdot20=80$ observations, each with two coordinates. They were created using $[650,670,319.5,239.5]$ px and coefficients $[k_1,k_2,p_1,p_2]=[-0.18,0.035,0.001,-0.0015]$. Repeatable noise of amplitude 0.15 px is added. Those true parameters are available only to check this synthetic experiment: no initialization or fitting step receives them as the answer.

A fifth view is reserved from the start. Its points participate in neither camera initialization nor joint refinement. The new view's partition into pose-estimation and evaluation points is also fixed before fitting.

```python
study = synthetic_calibration(.15)
board = study["board"]
observations = study["observations"]
test_pose_indices = np.array([0,2,4,5,9,15,17,19])
test_score_indices = np.array([i for i in range(20) if i not in test_pose_indices])
print(tr("Точки доски, м:", "Board points, m:"),board)
fig,axes=plt.subplots(1,4,figsize=(12,3))
for index,(ax,pixels) in enumerate(zip(axes,observations)):
    ax.scatter(*pixels.T,c=np.arange(20),cmap="viridis",s=16)
    ax.set(xlim=(0,640),ylim=(480,0),aspect="equal",title=f"{index+1}",xlabel="u, px")
axes[0].set_ylabel("v, px")
plt.tight_layout();plt.show()
```

```text
Board points, m: [[-0.16 -0.12  0.  ]
 [-0.08 -0.12  0.  ]
 [ 0.   -0.12  0.  ]
 [ 0.08 -0.12  0.  ]
 [ 0.16 -0.12  0.  ]
 [-0.16 -0.04  0.  ]
 [-0.08 -0.04  0.  ]
 [ 0.   -0.04  0.  ]
 [ 0.08 -0.04  0.  ]
 [ 0.16 -0.04  0.  ]
 [-0.16  0.04  0.  ]
 [-0.08  0.04  0.  ]
 [ 0.    0.04  0.  ]
 [ 0.08  0.04  0.  ]
 [ 0.16  0.04  0.  ]
 [-0.16  0.12  0.  ]
 [-0.08  0.12  0.  ]
 [ 0.    0.12  0.  ]
 [ 0.08  0.12  0.  ]
 [ 0.16  0.12  0.  ]]
```

![Figure 1](../../assets/calibration3/en/figure-01.png)

## Why a plane needs a 3 × 3 matrix

G04 expressed projection using $K$, rotation $R$ and translation $t$. Denote the rotation columns by $r_1,r_2,r_3$. The board has $Z=0$, so the third column is multiplied by zero and disappears:

```math
\begin{aligned}
s\begin{bmatrix}u\\v\\1\end{bmatrix}
&=K[\,r_1\ r_2\ r_3\ t\,]\begin{bmatrix}X\\Y\\0\\1\end{bmatrix},\\
&=K[\,r_1\ r_2\ t\,]\begin{bmatrix}X\\Y\\1\end{bmatrix}
=H\begin{bmatrix}X\\Y\\1\end{bmatrix}.
\end{aligned}
```

$H$ is a homography. It has 9 entries, but multiplying every entry by the same value leaves pixels unchanged: the first two output components are divided by the third. It therefore has 8 independent degrees of freedom. The scalar $s$ is the homogeneous-coordinate scale for this point, not the physical square size.

Writing the entries of $H$ as $h_{11},\ldots,h_{33}$ makes the division explicit:

```math
u=\frac{h_{11}X+h_{12}Y+h_{13}}{h_{31}X+h_{32}Y+h_{33}},\qquad
v=\frac{h_{21}X+h_{22}Y+h_{23}}{h_{31}X+h_{32}Y+h_{33}}.
```

After setting the homography scale to $h_{33}=1$, the denominator is dimensionless. Here $X,Y$ are in metres, so $h_{31},h_{32}$ have units m⁻¹. In the first two rows, the first two entries have units px/m and the final entries $h_{13},h_{23}$ are pixels. For example, $h_{11}X$ is again in pixels, matching $h_{13}$ and producing a numerator with the correct units.

This relation is exact for a planar board and an ideal pinhole camera. Distortion breaks it, so a homography fitted to distorted pixels is only an initial approximation. Lens corrections will enter joint refinement rather than being hidden inside $H$.

## One correspondence supplies two equation rows

Multiplying the first fraction by its denominator gives $u(h_{31}X+h_{32}Y+h_{33})=h_{11}X+h_{12}Y+h_{13}$. After moving everything to one side, the unknowns form the vector:

```math
h=[h_{11},h_{12},h_{13},h_{21},h_{22},h_{23},h_{31},h_{32},h_{33}]^T.
```

The following two rows represent $(X,Y)\leftrightarrow(u,v)$:

```math
\begin{aligned}
[-X,-Y,-1,0,0,0,uX,uY,u]\,h&=0,\\
[0,0,0,-X,-Y,-1,vX,vY,v]\,h&=0.
\end{aligned}
```

For example, $X=0.1$, $Y=0.05$, $u=400$, $v=280$ give the first row $[-0.1,-0.05,-1,0,0,0,40,20,400]$. With $H=[800,0,320;\ 0,800,240;\ 0,0,1]$, its dot product is $-0.1\cdot800-320+400=0$. This verifies the horizontal relation; the second row verifies the vertical one.

Twenty correspondences form a 40 × 9 matrix $A$. A zero vector solves $Ah=0$ but describes no image. The required solution is therefore a unit-length vector minimizing $\|Ah\|$. In the SVD from M04, this is the last right singular vector, associated with the smallest singular value. Noise means the residual need not vanish. This construction is DLT, the direct linear transform.

At least four nondegenerate correspondences are needed; collinear points do not determine a mapping of the entire plane. All twenty points are used here. Rank below 8 signals insufficient independent constraints.

## Metres and hundreds of pixels first receive useful scales

Without preparation, board coordinates around 0.1 coexist with pixel coordinates around 300. Products and constant terms then have very different magnitudes. Each plane is normalized separately: subtract its mean point $m$ and choose $a=\sqrt2/d$, where $d$ is the mean distance from that center:

```math
T=\begin{bmatrix}a&0&-am_x\\0&a&-am_y\\0&0&1\end{bmatrix},\qquad
\widetilde p=T[p_x,p_y,1]^T.
```

The transformed mean is zero and the mean distance is √2. The board gets $T_b$ and the image gets $T_i$. SVD operates on these dimensionless coordinates and returns $H_n$. Original units are restored by $H=T_i^{-1}H_nT_b$. Here $h_{33}\ne0$, so dividing all entries by $h_{33}$ makes the bottom-right entry one.

Normalization improves the numerical calculation but creates no information: a line remains a line after this transformation.

```python
def normalized(points):
    center = points.mean(axis=0)
    distance = np.linalg.norm(points-center,axis=1).mean()
    scale = np.sqrt(2)/distance
    transform = np.array([[scale,0,-scale*center[0]],[0,scale,-scale*center[1]],[0,0,1.]])
    return (points-center)*scale,transform

source,tb = normalized(board[:,:2])
target,ti = normalized(observations[0])
rows=[]
for (x,y),(u,v) in zip(source,target):
    rows.extend([[-x,-y,-1,0,0,0,u*x,u*y,u], [0,0,0,-x,-y,-1,v*x,v*y,v]])
a=np.asarray(rows)
_,sv,vt=np.linalg.svd(a,full_matrices=True)
hn=vt[-1].reshape(3,3)
h=np.linalg.inv(ti)@hn@tb
h/=h[2,2]
homographies=np.array([fit_homography(board[:,:2],pixels)[0] for pixels in observations])
print("Tb =",tb)
print("Ti =",ti)
print("A[0] =",a[0])
print("A.shape =",a.shape)
print(tr("Сингулярные числа A:", "Singular values of A:"),sv)
print("H =",h)
assert np.allclose(h,homographies[0])
homogeneous=np.column_stack([board[:,:2],np.ones(len(board))])@h.T
approximation=homogeneous[:,:2]/homogeneous[:,2,None]
print(tr("Остаток гомографии:", "Homography residual:"),residual_metrics(approximation,observations[0]))
```

```text
Tb = [[10.420251  0.       -0.      ]
 [ 0.       10.420251 -0.      ]
 [ 0.        0.        1.      ]]
Ti = [[ 0.014801  0.       -3.31886 ]
 [ 0.        0.014801 -2.651967]
 [ 0.        0.        1.      ]]
A[0] = [ 1.66724   1.25043  -1.        0.        0.        0.        2.092801
  1.569601 -1.255249]
A.shape = (40, 9)
Singular values of A: [9.958325 8.316467 7.529506 5.270801 4.608905 4.168414 3.375988 3.262145
 0.015105]
H = [[ 582.165982 -220.526482  220.916991]
 [ -49.632529  663.181058  177.100428]
 [  -0.426167   -0.332349    1.      ]]
Homography residual: {'sse': 3.101450020575263, 'component_mae_px': 0.21626088657417347, 'component_mse_px2': 0.07753625051438158, 'point_rms_px': 0.3937924593345626, 'max_point_error_px': 0.8122542447680898}
```

## One camera connects the different homographies

The columns of $H=[h_1,h_2,h_3]$ are proportional to $K[r_1,r_2,t]$ by a shared scalar. Columns of a true rotation are perpendicular and have equal unit length: $r_1^Tr_2=0$ and $r_1^Tr_1=r_2^Tr_2=1$. Multiplication by $K^{-1}$ turns these properties into two constraints on the camera:

```math
h_1^TBh_2=0,\qquad h_1^TBh_1-h_2^TBh_2=0,\qquad B=K^{-T}K^{-1}.
```

$K^{-T}$ means $(K^{-1})^T$: invert first, then transpose. The common homography scale cancels from both constraints. The unknown pose no longer appears in them.

With zero skew, $K=[f_x,0,c_x;\ 0,f_y,c_y;\ 0,0,1]$. Its inverse contains $1/f_x$, $1/f_y$, $-c_x/f_x$, and $-c_y/f_y$. Direct multiplication gives

```math
B=\begin{bmatrix}
1/f_x^2&0&-c_x/f_x^2\\
0&1/f_y^2&-c_y/f_y^2\\
-c_x/f_x^2&-c_y/f_y^2&1+c_x^2/f_x^2+c_y^2/f_y^2
\end{bmatrix}.
```

The matrix is symmetric and $B_{12}=0$, leaving five unknowns: $b=[B_{11},B_{22},B_{13},B_{23},B_{33}]^T$. They too are determined only up to scale. Entries of $B$ have different units: for example, $B_{11}$ has units px⁻² and $B_{13}$ px⁻¹. This is an intermediate representation of constraints, not another rotation matrix.

For columns $a=[a_1,a_2,a_3]^T$ and $d=[d_1,d_2,d_3]^T$, expansion gives

```math
a^TBd=[a_1d_1,\ a_2d_2,\ a_1d_3+a_3d_1,\ a_2d_3+a_3d_2,\ a_3d_3]b.
```

Call this row $v(a,d)$. A homography contributes $v(h_1,h_2)$ and $v(h_1,h_1)-v(h_2,h_2)$. Four views form an 8 × 5 matrix $V$. SVD again finds the direction with the smallest residual. To balance large and small columns, each column is divided by its length $n_j$. SVD finds $\widetilde b$, then column scales are restored using $b_j=\widetilde b_j/n_j$. This changes the coordinates of the unknown vector; it adds no measurements.

## Five intermediate values become four camera parameters

From the structure of $B$, $-B_{13}/B_{11}=c_x$ and $-B_{23}/B_{22}=c_y$. The unknown common scale cancels. Focal lengths require first recovering that scale:

```math
\begin{aligned}
\rho&=b_{33}-\frac{b_{13}^2}{b_{11}}-\frac{b_{23}^2}{b_{22}},\\
c_x&=-b_{13}/b_{11},\qquad c_y=-b_{23}/b_{22},\\
f_x&=\sqrt{\rho/b_{11}},\qquad f_y=\sqrt{\rho/b_{22}}.
\end{aligned}
```

For the unscaled matrix, the first line is $1+c_x^2/f_x^2+c_y^2/f_y^2-c_x^2/f_x^2-c_y^2/f_y^2=1$. Multiplying all of $B$ by 7 gives $\rho=7$, while the ratios recover the same focal lengths.

The sign of $b$ is chosen so that $b_{11}>0$. We also require $b_{22}>0$ and $\rho>0$. Negative values mean these constraints did not produce a physically valid initial camera. Taking an absolute value inside the square root would hide that failure.

For example, $[800,820,319.5,239.5]$ gives $b_{11}=1/800^2=0.0000015625$ and $b_{13}=-319.5/800^2=-0.00049921875$. Their ratio recovers 319.5 px. The current noisy scene yields an initial estimate of only $[588.4249,606.1282,309.0929,233.0800]$ px: distortion was still ignored when fitting the homographies.

```python
def constraint_row(a,d):
    return np.array([a[0]*d[0],a[1]*d[1],a[0]*d[2]+a[2]*d[0],a[1]*d[2]+a[2]*d[1],a[2]*d[2]])
rows=[]
for h in homographies:
    a,d=h[:,0],h[:,1]
    rows.extend([constraint_row(a,d),constraint_row(a,a)-constraint_row(d,d)])
v=np.asarray(rows)
column_norms=np.linalg.norm(v,axis=0)
_,singular,vt=np.linalg.svd(v/column_norms,full_matrices=False)
b=vt[-1]/column_norms
if b[0]<0: b=-b
b11,b22,b13,b23,b33=b
rho=b33-b13*b13/b11-b23*b23/b22
initial_k=np.array([np.sqrt(rho/b11),np.sqrt(rho/b22),-b13/b11,-b23/b22])
print("V.shape =",v.shape)
print("V[0] =",v[0])
print("b =",b)
print("rho =",rho)
print(tr("Сингулярные числа нормированной V:", "Singular values of scaled V:"),singular)
print("[fx,fy,cx,cy] =",initial_k)
reference_k,_,_=intrinsics_from_homographies(homographies)
assert np.allclose(initial_k,reference_k)
```

```text
V.shape = (8, 5)
V[0] = [-128383.015747  -32915.352841     -99.501276    -266.130856
       0.141636]
b = [ 0.000001  0.000001 -0.000191 -0.000136  0.304674]
rho = 0.21398650915761824
Singular values of scaled V: [1.591545 1.048184 0.92902  0.710519 0.019411]
[fx,fy,cx,cy] = [588.424945 606.128161 309.092932 233.079951]
```

## Homography columns initialize the pose

With $K$ available, compute columns $a_j=K^{-1}h_j$. The first two are proportional to rotation columns. Their lengths would ideally match; with noise, their mean determines scale:

```math
\ell=\frac{2}{\|a_1\|+\|a_2\|},\qquad
\widehat r_1=\ell a_1,\quad \widehat r_2=\ell a_2,\quad t=\ell a_3.
```

With $h_{33}=1$, columns $a_1,a_2$ have units m⁻¹: $K^{-1}$ removes the pixel scale but retains inverse length. Therefore $\ell=2/(\|a_1\|+\|a_2\|)$ is in metres. Columns $\ell a_1,\ell a_2$ become dimensionless rotation axes. The third column $a_3$ is dimensionless, so $t=\ell a_3$ is in metres. In a series with unknown physical spacing, board-square units replace metres throughout.

The sign of $\ell$ places the board in front of the camera. The third axis needs a vector perpendicular to the first two. The cross product supplies it: $\widehat r_3=\widehat r_1\times\widehat r_2$. For $a=[a_1,a_2,a_3]^T$ and $d=[d_1,d_2,d_3]^T$,

```math
a\times d=\begin{bmatrix}
a_2d_3-a_3d_2\\
a_3d_1-a_1d_3\\
a_1d_2-a_2d_1
\end{bmatrix}.
```

For example, let the first two axes be $a=[0.8,0.6,0]^T$ and $d=[-0.6,0.8,0]^T$. Both have length $\sqrt{0.64+0.36}=1$, and their dot product $0.8(-0.6)+0.6(0.8)=0$ confirms perpendicularity. The third axis is calculated component by component:

```math
\begin{aligned}
(a\times d)_1&=0.6\cdot0-0\cdot0.8=0,\\
(a\times d)_2&=0\cdot(-0.6)-0.8\cdot0=0,\\
(a\times d)_3&=0.8\cdot0.8-0.6(-0.6)=0.64+0.36=1.
\end{aligned}
```

The third axis is therefore $[0,0,1]^T$. Swapping the two input vectors would reverse its sign. With noise, the first two axes may have imperfect lengths and may not be exactly perpendicular, so the assembled matrix $\widehat R$ still needs correction.

### Why checking lengths and angles is insufficient

A matrix with orthonormal columns preserves lengths and angles but may reflect space. The **determinant**, $\det Q$, distinguishes these cases. Its magnitude is the factor by which a matrix changes the volume of a unit cube. Its sign records whether the orientation of the three axes is preserved. Zero means the cube has been flattened into a shape with no volume; a negative sign means orientation has been reversed. An ordinary rotation preserves both volume and orientation, so its determinant is +1.

For a 3 × 3 matrix $Q$, expansion along the first row computes the determinant. Each term contains a difference of two products from the remaining rows and columns:

```math
\begin{aligned}
\det Q={}&q_{11}(q_{22}q_{33}-q_{23}q_{32})\\
&-q_{12}(q_{21}q_{33}-q_{23}q_{31})\\
&+q_{13}(q_{21}q_{32}-q_{22}q_{31}).
\end{aligned}
```

The three example axes give $Q=[0.8,-0.6,0;\ 0.6,0.8,0;\ 0,0,1]$. Substitution yields $0.8(0.8\cdot1)-(-0.6)(0.6\cdot1)+0=0.64+0.36=1$. In contrast, reflection $F=\mathrm{diag}(1,1,-1)$ changes only the sign of z and also satisfies $F^TF=I$, but $\det F=1\cdot1\cdot(-1)=-1$. That is why $Q^TQ=I$ alone is insufficient.

### Correcting a noisy matrix

The “nearest rotation” means a matrix $Q$ minimizing the sum of nine squares $\sum_{i=1}^3\sum_{j=1}^3(Q_{ij}-\widehat R_{ij})^2$ among all true rotations. Each difference compares one matrix entry. This is not the pixel cost used later to refine the entire calibration.

SVD gives $\widehat R=U\Sigma V^T$ with singular values $\sigma_1\ge\sigma_2\ge\sigma_3\ge0$. Because $U,V$ are orthogonal, multiplication by them preserves the sum of squares. In their coordinates, the problem compares diagonal $\Sigma$ with orthogonal $U^TQV$. If $\det(UV^T)=1$, replacing the three diagonal scales with ones gives $Q=UV^T$.

If $\det(UV^T)=-1$, that result would be a reflection. One of the ones must become −1. Flipping direction $j$ changes its cost contribution from $(1-\sigma_j)^2$ to $(-1-\sigma_j)^2$. The increase is

```math
(-1-\sigma_j)^2-(1-\sigma_j)^2=4\sigma_j.
```

The smallest increase belongs to the smallest singular value, $\sigma_3$. For example, values 1.04, 1.01 and 0.96 give increases of 4.16, 4.04 and 3.84. The correction therefore flips the last singular direction, not an arbitrary image axis:

```math
R=U\,\mathrm{diag}(1,1,\det(UV^T))V^T.
```

$\mathrm{diag}$ means a matrix with the specified diagonal entries and zeros elsewhere. The corrected matrix satisfies $R^TR=I$ and $\det R=1$. If the smallest singular values coincide, the nearest rotation may not be unique; choosing the last direction still gives a minimum.

### Turning the matrix back into three angles

The R02 solver accepts angles, so the matrix must be converted back to the same order, $R=R_z(\gamma)R_y(\beta)R_x(\alpha)$. Multiplying the three matrices introduced in R02 gives the entries needed here:

```math
\begin{aligned}
R_{31}&=-\sin\beta,\\
R_{32}&=\cos\beta\sin\alpha,\qquad R_{33}=\cos\beta\cos\alpha,\\
R_{21}&=\sin\gamma\cos\beta,\qquad R_{11}=\cos\gamma\cos\beta.
\end{aligned}
```

In $R_{31}$, the first index means row three and the second means column one. The inverse sine, $\arcsin$, takes a sine value and returns an angle from −90° to 90°. It is not the reciprocal $1/\sin$. On the chosen branch $-90^\circ<\beta<90^\circ$, we have $\cos\beta>0$, so the common positive factor in each pair cancels:

```math
\begin{aligned}
\beta&=\arcsin(-R_{31}),\\
\alpha&=\mathrm{atan2}(R_{32},R_{33}),\\
\gamma&=\mathrm{atan2}(R_{21},R_{11}).
\end{aligned}
```

$\mathrm{atan2}(y,x)$ takes both components of a direction, vertical first and horizontal second, and returns its angle while preserving both signs. For length $d=\sqrt{x^2+y^2}>0$, that angle has sine $y/d$ and cosine $x/d$. Thus $(y,x)=(1,1)$ gives 45°, while $(-1,-1)$ gives −135°. The simple ratio $y/x$ equals 1 in both cases and loses the quadrant distinction. Two zero components specify no direction.

For the familiar R02 angles $[10,-15,5]$, the matrix is

```math
R\approx\begin{bmatrix}
0.96225019&-0.13060408&-0.23878264\\
0.08418598&0.97714318&-0.19520226\\
0.25881905&0.16773126&0.95125124
\end{bmatrix}.
```

Now $\arcsin(-0.25881905)\approx-0.261799$ radians; multiplication by $180/\pi$ recovers −15°. For x, $\mathrm{atan2}(0.16773126,0.95125124)\approx0.174533$ radians, or 10°. For z, $\mathrm{atan2}(0.08418598,0.96225019)\approx0.087266$ radians, or 5°.

At $\beta=\pm90^\circ$, cosine is zero. Both `atan2` pairs become $(0,0)$, so the other two angles cannot be recovered individually. This is an Euler-coordinate singularity, or gimbal lock; the rotation matrix itself remains valid. The experiment stays away from that boundary, and `matrix_euler` explicitly rejects it instead of assigning arbitrary angles. Positive depth is checked separately for every point.

```python
fx,fy,cx,cy=initial_k
k_matrix=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
columns=np.linalg.solve(k_matrix,homographies[0])
ell=2/(np.linalg.norm(columns[:,0])+np.linalg.norm(columns[:,1]))
if columns[2,2]<0: ell=-ell
r1,r2,translation=(columns*ell).T
approx_rotation=np.column_stack([r1,r2,np.cross(r1,r2)])
u,rotation_singular,vt=np.linalg.svd(approx_rotation)
rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
initial_poses=np.array([pose_from_homography(h,initial_k) for h in homographies])
print(tr("Длины столбцов до исправления:", "Column lengths before correction:"),np.linalg.norm(approx_rotation,axis=0))
print("R.T @ R =",rotation.T@rotation)
print("det R =",np.linalg.det(rotation))
print(tr("Начальные позы [градусы, метры]:", "Initial poses [degrees, metres]:"),initial_poses)
assert np.allclose(rotation,euler_matrix(initial_poses[0,:3]))
assert np.allclose(rotation.T@rotation,np.eye(3))
assert all(np.all((board@euler_matrix(p[:3]).T+p[3:])[:,2]>0) for p in initial_poses)
```

```text
Column lengths before correction: [1.002514 0.997486 0.999993]
R.T @ R = [[ 1.  0. -0.]
 [ 0.  1.  0.]
 [-0.  0.  1.]]
det R = 1.0
Initial poses [degrees, metres]: [[-15.95092   19.319      3.884936  -0.11659   -0.071857   0.778042]
 [ 15.057549 -22.187321  -6.386161   0.11562   -0.030961   0.867312]
 [ -8.257508 -14.168971   7.238806  -0.069565   0.088377   0.668267]
 [ 22.055984   7.125621  -3.809433   0.107604   0.080677   0.961205]]
```

## Refining 32 unknowns together

The initial camera and four poses have now been recovered from observations. Distortion coefficients start at zero. The parameter vector contains 4 intrinsics, 4 distortion coefficients and $4\cdot6=24$ pose values: 32 unknowns altogether. Each view again applies rotation, translation, depth division and the lens model from G06.

This small experiment fixes $k_3=0$. For normalized coordinates $x=X_c/Z_c$ and $y=Y_c/Z_c$,

```math
\begin{aligned}
r^2&=x^2+y^2,\qquad g=1+k_1r^2+k_2r^4,\\
x_d&=xg+2p_1xy+p_2(r^2+2x^2),\\
y_d&=yg+p_1(r^2+2y^2)+2p_2xy,\\
u&=f_xx_d+c_x,\qquad v=f_yy_d+c_y.
\end{aligned}
```

All coordinates before the last line, and all distortion coefficients, are dimensionless. The radial factor $g$ changes distance from the center; terms involving $p_1,p_2$ add tangential displacement. Here $r$ denotes directional radius; the optimizer's separate use of $r$ refers to the pixel residual vector.

There are now $4\cdot20\cdot2=160$ scalar residuals and a 160 × 32 Jacobian. LM is unchanged from R02. Parameter scales are explicit:

| Group | Scales | Units |
|---|---|---|
| $f_x,f_y,c_x,c_y$ | 600, 600, 320, 240 | px |
| $k_1,k_2,p_1,p_2$ | 0.2, 0.05, 0.01, 0.01 | dimensionless |
| Each pose: three angles | 20, 20, 20 | degrees |
| Each pose: three translations | 0.2, 0.2, 1 | m |

For example, an update of 0.02 in the $f_x$ coordinate means 12 px; the same update in $k_1$ means 0.004. Central differences use $\varepsilon=10^{-5}$. Initial damping is 1. Accepted updates divide it by 3; rejected updates multiply it by 10. Negative focal lengths or nonpositive depths reject the proposal. There are at most 35 attempts, and a sufficiently small accepted update has norm below $10^{-9}$.

The first update reduces actual cost from 66.7891 to 3.7421 px². It eventually reaches about 0.878444 px², equivalent to a per-point RMS of $\sqrt{2L/80}\approx0.148193$ px. Rejected late updates are normal: close to the minimum, a linear proposal may no longer improve the actual cost.

```python
initial=np.r_[initial_k,np.zeros(4),initial_poses.ravel()]
scales=np.r_[[600,600,320,240],[.2,.05,.01,.01],np.tile([20,20,20,.2,.2,1],4)]
objective=lambda p: calibration_residual(p,board,observations)
first=lm_step(objective,initial,scales,damping=1)
fitted,trace=refine(objective,initial,scales,steps=35,damping=1)
print("parameters / residuals / J:",len(initial),len(objective(initial)),first["jacobian_scaled"].shape)
print(tr("Первый шаг L:", "First-step cost:"),first["cost_before"],"->",first["cost_candidate"])
print(tr("Истина / начало / подбор [fx,fy,cx,cy,k1,k2,p1,p2]:", "Truth / initial / fit [fx,fy,cx,cy,k1,k2,p1,p2]:"))
print(np.vstack([np.r_[study["intrinsics_true"],study["distortion_true"]],initial[:8],fitted[:8]]))
print(tr("Принято / отклонено:", "Accepted / rejected:"),sum(t["accepted"] for t in trace),sum(not t["accepted"] for t in trace))
print(tr("Итоговая RMS на точку, px:", "Final point RMS, px:"),np.sqrt(np.mean(objective(fitted)**2)*2))
assert np.allclose(initial,study["initial"])
fig,axes=plt.subplots(1,2,figsize=(10,4))
for parameters,color,title in [(initial,"#dc944c",tr("Начало", "Initial")),(fitted,"#3c9eaf",tr("Подбор", "Fitted"))]:
    pose=parameters[8:14]
    predicted=project_world(board,parameters[:4],pose,parameters[4:8])
    error=predicted-observations[0]
    axes[0].quiver(*observations[0].T,*error.T,angles="xy",scale_units="xy",scale=.2,color=color,label=title)
axes[0].scatter(*observations[0].T,c="#777",s=8)
axes[0].set(xlabel="u, px",ylabel="v, px",aspect="equal",title=tr("Остатки ×5, первый вид", "Residuals ×5, first view"))
axes[0].invert_yaxis();axes[0].legend()
axes[1].semilogy([t["cost_before"] for t in trace],"o-",color="#3c9eaf")
for t in trace:
    if not t["accepted"]: axes[1].plot(t["step"]-1,t["cost_before"],"x",color="#c65b55",ms=9)
axes[1].set(xlabel=tr("Попытка", "Attempt"),ylabel="L, px²",title=tr("Крест: шаг отклонён", "Cross: rejected update"))
plt.tight_layout();plt.show()
```

```text
parameters / residuals / J: 32 160 (160, 32)
First-step cost: 66.78906286868133 -> 3.742106231671504
Truth / initial / fit [fx,fy,cx,cy,k1,k2,p1,p2]:
[[650.       670.       319.5      239.5       -0.18       0.035
    0.001     -0.0015  ]
 [588.424945 606.128161 309.092932 233.079951   0.         0.
    0.         0.      ]
 [649.61151  669.403157 322.065338 240.438492  -0.174707   0.011119
    0.001474  -0.000619]]
Accepted / rejected: 14 9
Final point RMS, px: 0.1481928111088508
```

![Figure 2](../../assets/calibration3/en/figure-02.png)

## The fifth view: its pose must also come from observations

Substituting the hidden true pose for the new view would solve an important part of the problem in advance. Instead, only 8 predefined corners are used: indices `0,2,4,5,9,15,17,19`. They determine six new pose parameters while fitted $K$ and distortion stay fixed. The other 12 corners do not enter this fit and provide the evaluation.

The new view starts at $[0,0,0,0,0,1]$, a front-facing board about a metre away. This separate pose search uses scales $[30,30,30,1,1,1]$ in degrees and metres. These are coarser pose-update scales, not camera parameters taken from the answer. The fifth view has no added noise, so it tests transfer of the camera recovered from four noisy views.

The recovered pose is approximately

```math
\begin{bmatrix}10.004726\\-8.251676\\5.991428\\0.016416\\-0.011297\\0.899605\end{bmatrix}.
```

 RMS on the other 12 corners is 0.023824 px. Yet the true pose used only to generate pixels was $[10,-8,6,0.02,-0.01,0.9]$. A small projection error does not imply equally small relative errors in every intrinsic parameter and translation: their errors can partly compensate.

```python
new_observations=project_world(board,study["intrinsics_true"],study["test_pose"],study["distortion_true"])
def pose_objective(pose):
    prediction=project_world(board[test_pose_indices],fitted[:4],pose,fitted[4:8])
    return (prediction-new_observations[test_pose_indices]).ravel()
new_pose,new_trace=refine(pose_objective,[0,0,0,0,0,1],[30,30,30,1,1,1])
new_prediction=project_world(board,fitted[:4],new_pose,fitted[4:8])
evaluation=residual_metrics(new_prediction[test_score_indices],new_observations[test_score_indices])
print(tr("Поза нового вида:", "New-view pose:"),new_pose)
print(tr("12 точек вне оценки позы:", "12 points excluded from pose estimation:"),evaluation)
print(tr("Число попыток:", "Attempts:"),len(new_trace))
assert len(test_pose_indices)==8 and len(test_score_indices)==12
assert not set(test_pose_indices)&set(test_score_indices)
assert evaluation["point_rms_px"]<.05
fig,ax=plt.subplots(figsize=(5,4))
for ids,marker,label in [(test_pose_indices,"s",tr("Поза: 8", "Pose: 8")),(test_score_indices,"o",tr("Оценка: 12", "Evaluation: 12"))]:
    ax.scatter(*new_observations[ids].T,marker=marker,facecolors="none",edgecolors="#3c9eaf",label=label)
error=new_prediction-new_observations
ax.quiver(*new_observations.T,*error.T,angles="xy",scale_units="xy",scale=.01,color="#cf9757")
ax.set(xlabel="u, px",ylabel="v, px",aspect="equal",title=tr("Новый вид, остатки ×100", "New view, residuals ×100"))
ax.invert_yaxis();ax.legend();plt.tight_layout();plt.show()
```

```text
New-view pose: [10.004726 -8.251676  5.991428  0.016416 -0.011297  0.899605]
12 points excluded from pose estimation: {'sse': 0.006810841031853562, 'component_mae_px': 0.015002326246199496, 'component_mse_px2': 0.0002837850429938984, 'point_rms_px': 0.023823729472687454, 'max_point_error_px': 0.035385722632550916}
Attempts: 7
```

![Figure 3](../../assets/calibration3/en/figure-03.png)

## Repeated frontal views do not replace tilt

For an untilted board, its image depends on the ratio of focal length to distance: $u=f_xX/Z+c_x$. Multiplying both $f_x$ and $Z$ by the same value preserves that view. Moving an untilted board closer or farther does not provide the independent constraints needed to recover $B$.

In the experiment below, three frontal boards at different distances cause initialization to fail. This is more informative than plausible-looking parameters with unsupported values. Real capture needs both varied tilts and positions across the frame: central observations poorly constrain distortion near the edges. With strong distortion, the initial homography can also be too inaccurate for local refinement.

```python
frontal=[]
for depth in [.8,1.,1.2]:
    pixels=project_world(board,study["intrinsics_true"],[0,0,0,0,0,depth])
    frontal.append(fit_homography(board[:,:2],pixels)[0])
try:
    intrinsics_from_homographies(frontal)
except ValueError as error:
    print(tr("Фронтальная серия отклонена:", "Frontal series rejected:"),error)
else:
    raise AssertionError("A frontal-only series must not determine this camera")
same_first=project_world(board,[650,670,319.5,239.5],[0,0,0,0,0,1.])
same_second=project_world(board,[1300,1340,319.5,239.5],[0,0,0,0,0,2.])
assert np.allclose(same_first,same_second)
print(tr("Удвоенные фокус и расстояние: максимальная разница пикселей", "Doubled focal lengths and distance: maximum pixel difference"),np.max(np.abs(same_first-same_second)))
```

```text
Frontal series rejected: Views lack independent board tilts
Doubled focal lengths and distance: maximum pixel difference 0.0
```

## Real photographs: measured corners rather than supplied cameras

The public [OpenCV 4.13.0 collection](https://github.com/opencv/opencv/tree/fe38fc608f6acb8b68953438a62305d8318f4fcd/samples/data) contains 13 images at 640 × 480. This is an external teaching series, not the author's capture or project A. Originals, Apache-2.0, the pinned commit and hashes are in the [dataset directory](../../data/calibration-example/README.md). Physical square spacing is unknown, so spacing is one `board-square`, with no conversion to metres.

The complete board has 9 × 6 inner corners: 54 points. The smaller 7 × 6 pattern in the tutorial does not describe the full board. Classical `findChessboardCorners` detects the grid in each real image; `cornerSubPix` refines positions within a **23 × 23** window. The parameter `winSize=(11,11)` is a half-size: 11 positions on each side plus the center give $2\cdot11+1=23$ along each axis, as specified in the [OpenCV documentation](https://docs.opencv.org/4.13.0/dd/d1a/group__imgproc__feature.html). The actual measured arrays are preserved for all 13 frames. They are not error-free ground-truth annotations.

Filename-based roles were fixed before fitting: left01–left09 for calibration, left11–left12 for model selection, and left13–left14 for final evaluation. `left10.jpg` is absent from the pinned source collection. Frames are not reassigned after inspecting their errors.

The nine fitting images determine one camera, distortion and nine poses. The comparison is between distortion-free pinhole and Brown with five coefficients, including $k_3r^6$ in the radial factor. This is OpenCV's complete implementation: its role is reproducible photographic fitting, while the preceding cells exposed the small solver's mathematical steps.

```python
from calibration_data import (DEFAULT_DATA,verify_assets,validate_observations,
    project_points,read_calibration,document_hash)
from PIL import Image
manifest=verify_assets()
measured_document=json.loads((DEFAULT_DATA/"observations.json").read_text(encoding="utf-8"))
photo_result=read_calibration(DEFAULT_DATA/"calibration.json")
photo_board=validate_observations(measured_document)
assert document_hash(measured_document)==photo_result["inputs"]["observations_content_sha256"]
print(tr("Разделение снимков:", "Image split:"),photo_result["split"])
print(tr("Найденные углы по кадрам:", "Detected corners per image:"),[(v["id"],len(v["corners_px"])) for v in measured_document["views"]])
view=next(v for v in measured_document["views"] if v["id"]=="left13")
pixels=np.asarray(view["corners_px"])
pose_ids=measured_document["pose_indices"]
score_ids=measured_document["score_indices"]
fig,ax=plt.subplots(figsize=(8,6))
ax.imshow(Image.open(DEFAULT_DATA/view["image"]))
ax.scatter(*pixels[pose_ids].T,marker="s",s=35,facecolors="none",edgecolors="#f4bb62",label=tr("12 углов для позы", "12 pose corners"))
ax.scatter(*pixels[score_ids].T,s=16,color="#4be2c9",label=tr("42 угла для оценки", "42 evaluation corners"))
ax.set(xlabel="u, px",ylabel="v, px",title="OpenCV left13.jpg")
ax.legend();plt.tight_layout();plt.show()
```

```text
Image split: {'fit': ['left01', 'left02', 'left03', 'left04', 'left05', 'left06', 'left07', 'left08', 'left09'], 'selection': ['left11', 'left12'], 'test': ['left13', 'left14']}
Detected corners per image: [('left01', 54), ('left02', 54), ('left03', 54), ('left04', 54), ('left05', 54), ('left06', 54), ('left07', 54), ('left08', 54), ('left09', 54), ('left11', 54), ('left12', 54), ('left13', 54), ('left14', 54)]
```

![Figure 4](../../assets/calibration3/en/figure-04.png)

## Model selection and final evaluation stay separate

A new photograph again needs its own pose. Of its 54 corners, 12 were predefined: indices `0,4,8,18,22,26,27,31,35,45,49,53`, covering columns 0, 4, 8 in rows 0, 2, 3, 5. Only those points enter `solvePnP`, with intrinsics and distortion frozen. The other 42 evaluate predictions. The same rule applies during model selection and final evaluation.

| Model | RMS on 486 fitting corners | RMS on 84 selection corners |
|---|---:|---:|
| Pinhole | 1.630855 px | 2.053211 px |
| Brown, 5 coefficients | 0.452802 px | 0.243257 px |

The choice uses only left11–left12. Parameters are not refitted on those images afterward. Only selected Brown reaches final evaluation on left13–left14: RMS 0.406444 px and maximum 2.618337 px over the 84 remaining corners. Per-image RMS values are 0.519695 and 0.245580 px. These images are independent of camera fitting, but this is not prediction without observations of the new view: 12 corners from each image were required for pose.

RMS is $\sqrt{\sum_i(\Delta u_i^2+\Delta v_i^2)/N}$, where $N$ counts points rather than scalar coordinates. For example, a residual of $(3,4)$ px has length 5 px and contributes $3^2+4^2=25$ px² to the sum. NumPy, the saved report and the browser illustration use this same definition.

The recovered camera has $f_x=537.886814$, $f_y=538.117818$, $c_x=340.134334$, $c_y=236.947498$ px. These values apply to the original 640 × 480 images. Resizing or cropping requires the conversion from G06.

```python
by_id={v["id"]:v for v in measured_document["views"]}
residuals=[]
for result_view in photo_result["test"]["views"]:
    predicted=project_points(photo_board,photo_result["camera"],result_view["pose"])
    observed=np.asarray(by_id[result_view["id"]]["corners_px"])
    difference=(predicted-observed)[score_ids]
    residuals.extend(difference)
    print(result_view["id"],"RMS:",np.sqrt(np.mean(np.sum(difference**2,axis=1))))
    assert np.allclose(predicted,result_view["predicted_px"])
recomputed_rms=np.sqrt(np.mean(np.sum(np.asarray(residuals)**2,axis=1)))
print(tr("Общая RMS, px:", "Combined RMS, px:"),recomputed_rms)
assert np.isclose(recomputed_rms,photo_result["test"]["metrics"]["rms_px"])
for candidate in photo_result["candidates"]:
    print(candidate["camera"]["model"],candidate["fit_metrics"]["rms_px"],candidate["selection"]["metrics"]["rms_px"])
print(tr("Камера:", "Camera:"),photo_result["camera"])
```

```text
left13 RMS: 0.5196954342278205
left14 RMS: 0.2455804820659236
Combined RMS, px: 0.40644379533274605
pinhole 1.630854975275834 2.053211225787143
brown5 0.4528017618928107 0.2432569906468204
Camera: {'model': 'brown5', 'K': [[537.8868144237393, 0.0, 340.1343335573479], [0.0, 538.1178179221291, 236.94749839323114], [0.0, 0.0, 1.0]], 'distortion': {'k1': -0.2769007394717336, 'k2': 0.050397058964542815, 'p1': 0.0021583875576968886, 'p2': -0.0004049978700135693, 'k3': 0.05338074167855667}}
```

## An average does not replace a residual map

Fitting image left02 stands out: RMS is 1.209808 px and its maximum residual is 4.738575 px. It remains in the fit under the predefined rule. Corner localization, board shape or model limitations could contribute; one metric cannot identify the cause. Large overlay arrows identify locations to inspect in the original photograph, rather than a reason to silently discard inconvenient points.

Coverage is uneven too. The 486 fitting corners span x=151.48…603.78 and y=49.72…431.68. Only one corner lies in the left quarter of the image; the upper two cells of that coverage column contain none. Error on the available points therefore does not establish accuracy near the left edge. Recovered board tilts range from 15.28° to 40.96°, avoiding the frontal-series degeneracy while leaving the coverage gap unresolved.

There are also no independent exact parameters for this real camera. The report measures agreement between pixels and the model on held-out data. Focus settings, lens identity, sensor size and physical square spacing are not supplied, so a claim of millimetre accuracy would be invented.

```python
bad=next(v for v in photo_result["fit_views"] if v["id"]=="left02")
measured_bad=np.asarray(by_id["left02"]["corners_px"])
predicted_bad=project_points(photo_board,photo_result["camera"],bad["pose"])
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
axes[0].imshow(Image.open(DEFAULT_DATA/by_id["left02"]["image"]))
axes[0].quiver(*measured_bad.T,*(predicted_bad-measured_bad).T,angles="xy",scale_units="xy",scale=.2,color="#f4bb62")
axes[0].set_title(tr("left02: остатки ×5", "left02: residuals ×5"))
coverage=np.asarray(photo_result["diagnostics"]["fit_coverage_grid_counts"])
axes[1].imshow(coverage,cmap="Blues",extent=[0,640,480,0],vmin=0)
for row in range(3):
    for col in range(4):
        axes[1].text((col+.5)*160,(row+.5)*160,str(coverage[row,col]),ha="center",va="center",color="#132838")
axes[1].set(xlabel="u, px",ylabel="v, px",title=tr("Число углов подбора по ячейкам", "Fitting corners per image cell"))
plt.tight_layout();plt.show()
print("left02:",bad["metrics"])
print(tr("Наклоны доски, градусы:", "Board tilt, degrees:"),photo_result["diagnostics"]["fit_board_tilt_from_frontoparallel_deg"])
```

![Figure 5](../../assets/calibration3/en/figure-05.png)

```text
left02: {'point_count': 54, 'rms_px': 1.2098077505880938, 'mean_distance_px': 0.8335985083396787, 'max_distance_px': 4.738574546726089}
Board tilt, degrees: {'left01': 18.744701032974326, 'left02': 40.96117029641332, 'left03': 19.050199409493548, 'left04': 15.280399555961706, 'left05': 27.544986636109464, 'left06': 25.92178243326246, 'left07': 19.292974328985558, 'left08': 24.462520495785437, 'left09': 26.816285861438388}
```

## Saving a camera also means saving its conventions

The `gs-course-calibration-v1` file contains `camera.K`, coefficients `k1,k2,p1,p2,k3`, original image dimensions, board units, image partitions and metrics. Every pose is stored in both directions: `world_to_camera` contains $R,t$, while `camera_to_world` contains $R^T,C$, with $C=-R^Tt$. Camera axes point right, down and forward. In the real series, the world frame is local to each board pose, not a shared trajectory through a room.

`observations.json` preserves measurements, detector settings and point indices. `manifest.json` records source-image URLs and hashes. `scripts/calibrate_camera.py` repeats detection, model fitting and separated evaluation, or reuses measured corners. Reproduction details are in the dataset README. Tests alter final measurements and verify that the camera and model choice remain unchanged; others alter only evaluation corners and verify that pose remains unchanged.

The next stage therefore receives a specific camera with traceable inputs, rather than four values lacking image dimensions, conventions or evaluation. A change of lens or focus invalidates any automatic assumption that the calibration still applies.

<details>
<summary>The square turns out to be 25 mm: which numbers change?</summary>

The external series used spacing of 1 `board-square`. If an independent measurement establishes that one square is 0.025 m, every board coordinate, translation $t$ and camera center $C$ is multiplied by 0.025. Rotations, $K$, distortion and pixel predictions remain unchanged: scale cancels from $X_c/Z_c$. Without that measurement, 25 mm remains a hypothesis rather than a property of the dataset.

</details>

The initialization follows planar-target constraints from [Zhengyou Zhang's work](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf). This version explicitly fixes skew at zero, works through its own numerical example and separately verifies the complete photographic implementation.

```python
portable=json.loads(json.dumps(photo_result,allow_nan=False))
saved_pose=portable["test"]["views"][0]["pose"]
r=np.asarray(saved_pose["world_to_camera"]["R"])
t=np.asarray(saved_pose["world_to_camera"]["t"])
rcw=np.asarray(saved_pose["camera_to_world"]["R"])
center=np.asarray(saved_pose["camera_to_world"]["C"])
assert np.allclose(rcw,r.T)
assert np.allclose(center,-r.T@t)
camera_points=photo_board@r.T+t
assert np.allclose(camera_points@rcw.T+center,photo_board)
metric_pose=json.loads(json.dumps(saved_pose))
metric_pose["world_to_camera"]["t"]=(t*.025).tolist()
metric_pose["camera_to_world"]["C"]=(center*.025).tolist()
assert np.allclose(project_points(photo_board,portable["camera"],saved_pose),
                   project_points(photo_board*.025,portable["camera"],metric_pose))
print(portable["format"],portable["image_size_px"],portable["board"]["length_unit"])
print(tr("Оба направления позы и преобразование единиц проверены.", "Both pose directions and the unit conversion are verified."))
```

```text
gs-course-calibration-v1 [640, 480] board-square
Both pose directions and the unit conversion are verified.
```
