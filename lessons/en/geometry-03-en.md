[Jupyter notebook](../../notebooks/en/geometry-03.ipynb)


# G03. An angle becomes a camera pose

The previous lesson started with ready-made camera directions. This time a specific rotation will produce them: the camera is at $C=(1,0,0)$ m and looks 30° to the right of the world's forward axis. The point stays at $P_w=(2,1,4)$ m.

A camera pose combines the location of its centre with the orientation of its axes. These are separate parts. Either can change while the other stays fixed.

```python
%matplotlib inline
import math
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
np.set_printoptions(precision=6, suppress=True)
def label(ru,en):
    return en
```

## An angle measured by an arc

Degrees divide a complete turn into 360 equal parts. Radians compare an arc's length $s$ with the circle's radius $r$:

```math
\theta=\frac{s}{r}.
```

Both lengths use the same unit, so the ratio is dimensionless. The label “radian” distinguishes angles from other numbers. An arc 2 m long on a circle of radius 2 m gives $2/2=1$ rad. Doubling the circle doubles that arc to 4 m: $4/4=1$ rad.

The number $\pi\approx3.141593$ is the ratio of circumference to diameter. A full circumference has length $2\pi r$, so a complete turn is $2\pi$ rad. Therefore,

```math
30^\circ\cdot\frac{2\pi}{360^\circ}=\frac{\pi}{6}\approx0.523599\ \text{rad}.
```

Library functions `sin` and `cos` take radians. Passing 30 without conversion would mean 30 rad, or several complete turns.

On a unit circle, the horizontal coordinate of a point at angle $\theta$ is called $\cos\theta$, and the vertical coordinate is $\sin\theta$. Both range from -1 to 1. At 0° the coordinates are $(1,0)$; at 90° they are $(0,1)$; at 180° they are $(-1,0)$. Pythagoras connects them: $\cos^2\theta+\sin^2\theta=1$.

The values for 30° follow from a triangle. An altitude splits an equilateral triangle of side 2 into two right triangles. Each has hypotenuse 2, side 1 opposite the 30° angle, and adjacent side $\sqrt{2^2-1^2}=\sqrt3$. Dividing all sides by 2 gives

```math
\sin30^\circ=\frac12=0.5,\qquad
\cos30^\circ=\frac{\sqrt3}{2}\approx0.866025.
```

```python
degrees=30.
theta=degrees*np.pi/180.
c,s=np.cos(theta),np.sin(theta)
print("Radians:",theta,"cos:",c,"sin:",s)
angles=np.linspace(0,2*np.pi,361)
fig,ax=plt.subplots(figsize=(5,5))
ax.plot(np.cos(angles),np.sin(angles),color="#90a4ae")
ax.plot([0,c],[0,s],color="#26a69a")
ax.plot([c,c,0],[0,s,s],"--",color="#ef6c00")
ax.scatter([c],[s]);ax.text(c+.03,s,"30°",fontsize=13)
ax.set(xlabel="cos θ",ylabel="sin θ",xlim=(-1.2,1.2),ylim=(-1.2,1.2))
ax.set_aspect("equal");ax.grid(alpha=.2)
display(fig);plt.close(fig)
```

```text
Radians: 0.5235987755982988 cos: 0.8660254037844387 sin: 0.49999999999999994
```

![Figure 1](../../assets/geometry3/en/figure-01.png)

## Three axes after a rotation

Our positive rotation around the downward axis ($+y$) turns the forward direction towards $+x$. This explicit sign convention is more useful than “clockwise”, which depends on the viewing position.

The camera rotates about its own centre. Down stays at $(0,1,0)$. Forward becomes $(\sin\theta,0,\cos\theta)$, and right becomes $(\cos\theta,0,-\sin\theta)$. These are still perpendicular unit directions. As in G02, they form the **columns**:

```math
R_{cw}=
\begin{bmatrix}
\cos\theta&0&\sin\theta\\
0&1&0\\
-\sin\theta&0&\cos\theta
\end{bmatrix}.
```

Here $cw$ means a camera-to-world mapping. The matrix is dimensionless. It transforms displacement components but does not add the camera centre.

The reverse mapping first subtracts the camera's world address, then measures the displacement along its axes:

```math
P_c=R_{cw}^T(P_w-C).
```

For $P_w=(2,1,4)$ m and $C=(1,0,0)$ m, the subtraction gives $(1,1,4)$ m. Then,

```math
\begin{aligned}
X_c&=0.866025\cdot1+0\cdot1-0.5\cdot4\\
&=0.866025-2=-1.133975\ \text{m},\\
Y_c&=0\cdot1+1\cdot1+0\cdot4=1\ \text{m},\\
Z_c&=0.5\cdot1+0\cdot1+0.866025\cdot4\\
&=0.5+3.464102=3.964102\ \text{m}.
\end{aligned}
```

The point is now left of the viewing direction: $X_c<0$. It is below the centre ($Y_c>0$) and in front ($Z_c>0$). Depth $Z_c$ changed, but the arrow's length remains $\sqrt{18}$ m.

```python
def yaw_matrix(deg):
    angle=deg*np.pi/180.
    co,si=np.cos(angle),np.sin(angle)
    return np.array([[co,0,si],[0,1,0],[-si,0,co]])
C=np.array([1.,0,0])
Pw=np.array([2.,1,4])
Rcw=yaw_matrix(30.)
Pc=Rcw.T@(Pw-C)
print("Camera coordinates (m):",Pc)
fig,ax=plt.subplots(figsize=(7,5))
ax.plot([C[0],Pw[0]],[C[2],Pw[2]],"--",color="#90a4ae")
for i,col in [(0,"#ef6c00"),(2,"#26a69a")]:
    v=Rcw[:,i]*2
    ax.arrow(C[0],C[2],v[0],v[2],head_width=.12,color=col,length_includes_head=True)
    ax.text(C[0]+v[0],C[2]+v[2],[label("вправо","right"),"",label("вперёд","forward")][i],fontsize=12)
ax.scatter([C[0],Pw[0]],[C[2],Pw[2]])
ax.text(Pw[0],Pw[2],"P",fontsize=13);ax.text(C[0],C[2],"C",fontsize=13)
ax.set(xlabel=label("мировая x (м)","world x (m)"),ylabel=label("мировая z (м)","world z (m)"),xlim=(-1,5),ylim=(-2,5))
ax.set_aspect("equal");ax.grid(alpha=.2)
display(fig);plt.close(fig)
```

```text
Camera coordinates (m): [-1.133975  1.        3.964102]
```

![Figure 2](../../assets/geometry3/en/figure-02.png)

## The reverse mapping and operation order

The world address is recovered as $P_w=R_{cw}P_c+C$. Its first coordinate is $0.866025(-1.133975)+0.5(3.964102)+1\approx2$ m; the second is 1 m; the third is $-0.5(-1.133975)+0.866025(3.964102)\approx4$ m. Rounding the displayed values introduces a small error; the code retains full precision.

Order matters. For a 90° rotation, point $p=(1,0,0)$, and translation $t=(1,0,0)$:
- rotation followed by translation gives $Rp+t=(0,0,-1)+(1,0,0)=(1,0,-1)$;
- translation followed by rotation gives $R(p+t)=R(2,0,0)=(0,0,-2)$.

The second version rotates the translation too. Consequently, `R.T @ (Pw - C)` cannot become `R.T @ Pw - C`: the centre must also be expressed along the new axes.

```python
np.testing.assert_allclose(Rcw@Pc+C,Pw)
np.testing.assert_allclose(np.dot(Pc,Pc),np.dot(Pw-C,Pw-C))
R90=yaw_matrix(90.)
p=np.array([1.,0,0]);translation=np.array([1.,0,0])
print("Rotate then translate:",R90@p+translation)
print("Translate then rotate:",R90@(p+translation))
```

```text
Rotate then translate: [ 1.  0. -1.]
Translate then rotate: [ 0.  0. -2.]
```

## Why a point gets a fourth number

Rotation is multiplication; translation is addition. A $4\times4$ table combines them by appending 1 to the point:

```math
\begin{bmatrix}P_w\\1\end{bmatrix}
=
T_{cw}\begin{bmatrix}P_c\\1\end{bmatrix},\qquad
T_{cw}=
\begin{bmatrix}
0.866025&0&0.5&1\\
0&1&0&0\\
-0.5&0&0.866025&0\\
0&0&0&1
\end{bmatrix}.
```

The last column stores $C$ in metres. The first three columns hold a dimensionless rotation. The last row returns $0X+0Y+0Z+1\cdot1=1$. This is not a fourth spatial dimension. It is a way to include addition in multiplication: the first row gives $0.866025X_c+0.5Z_c+1\cdot1$.

For a displacement, which has no address of its own, the fourth number is **0**. The translation column is then multiplied by zero, so moving the origin cannot translate a direction.

The inverse matrix contains rotation $R_{cw}^T$ and column $t=-R_{cw}^TC$:

```math
t=-(0.866025,0,0.5)=(-0.866025,0,-0.5)\ \text{m}.
```

This is **not the camera position** $C$. It is the additive term in the world-to-camera formula: $P_c=R_{cw}^TP_w+t$. For our point, its rows give
$0.866025\cdot2-0.5\cdot4-0.866025=-1.133975$,
$1$, and
$0.5\cdot2+0.866025\cdot4-0.5=3.964102$ m.

Some files call $R_{wc}=R_{cw}^T$ and $t$ the extrinsics, rather than storing $R_{cw}$ and $C$. Specifying the direction of the mapping prevents more mistakes than the word “pose” alone.

```python
Tcw=np.eye(4);Tcw[:3,:3]=Rcw;Tcw[:3,3]=C
Twc=np.eye(4);Twc[:3,:3]=Rcw.T;Twc[:3,3]=-Rcw.T@C
print("World-to-camera translation:",Twc[:3,3])
print("Homogeneous point:",Twc@np.r_[Pw,1.])
print("Homogeneous direction:",Tcw@np.array([0.,0.,1.,0.]))
np.testing.assert_allclose(Twc@Tcw,np.eye(4),atol=1e-14)
np.testing.assert_allclose((Twc@np.r_[Pw,1.])[:3],Pc)
```

```text
World-to-camera translation: [-0.866025  0.       -0.5     ]
Homogeneous point: [-1.133975  1.        3.964102  1.      ]
Homogeneous direction: [0.5      0.       0.866025 0.      ]
```

## When depth changes sign

Turning the camera by 180° puts the old point behind it: $(X_c,Y_c,Z_c)=(-1,1,-4)$ m. The coordinate transformation is still correct. The point should simply not appear in the forward-facing image. Visibility is a projection issue, not a failure of rotation.

<details>
<summary>A changed experiment: a 90° turn</summary>

$\cos90^\circ=0$ and $\sin90^\circ=1$. The old displacement $(1,1,4)$ becomes $X_c=-4$, $Y_c=1$, $Z_c=1$ m. The camera looks along world axis $x$, so the old rightward world displacement is now depth. Distance is again $\sqrt{16+1+1}=\sqrt{18}$ m.

</details>

This was one rotation about one axis. An arbitrary rotation needs additional axes and a specified order; exchanging rotations generally changes the result. A single matrix can already store the resulting orientation. Recovering an unknown pose from images comes later.

[Homogeneous coordinates in MIT VisionBook](https://visionbook.mit.edu/homogeneous_coordinates.html). Next, this pose meets pixels: [G04](geometry-04-en.md).

```python
for angle in [0,30,90,180]:
    point=yaw_matrix(angle).T@(Pw-C)
    print(angle,point,"in front:",point[2]>0)
```

```text
0 [1. 1. 4.] in front: True
30 [-1.133975  1.        3.964102] in front: True
90 [-4.  1.  1.] in front: True
180 [-1.  1. -4.] in front: False
```
