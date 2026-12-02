[Jupyter notebook](../../notebooks/en/sfm-04.ipynb)


# R07. One Detail, Several Images, One Point

The cameras now have relative poses. A list of pair matches is still not a point cloud. Feature 4 in the first image matches feature 8 in the second, which matches feature 2 in the third. Those three observations belong to one physical detail. Reconstructing each pair separately would create two nearly identical points and lose their connection.

We will first assemble the observations into a track. The track will then produce one 3D point. The third image initially stays outside the calculation and checks the prediction. After that check, it joins the refinement and changes roles: it is now an extra measurement rather than an independent evaluation.

```python
%matplotlib inline
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "sfm_geometry.py").exists())
sys.path.insert(0, str(root))
import sfm_geometry as sg
from calibration_math import euler_matrix, finite_jacobian
language = 'en'
np.set_printoptions(precision=6, suppress=True)
```

## A track preserves the link to a pixel

An observation key contains two integers: an image identifier and a feature identifier within it. For example, $(0,4)$ means feature 4 in image 0. These are identifiers, not pixel coordinates. A separate table stores coordinates $(u,v)$ in px for each key; the image table stores the filename, calibration, and pose.

A verified pair forms a graph edge. Observations are the nodes. A connected group becomes a track. In a static scene, one physical point can have at most one observation in a given image. Groups therefore cannot be merged blindly.

| Edge | What it establishes |
|---|---|
| (0, 4) ↔ (1, 8) | The first pair for one detail |
| (1, 8) ↔ (2, 2) | The track now spans three images |
| (2, 2) ↔ (0, 4) | A cycle confirms an existing connection |
| (0, 9) ↔ (2, 7) | Another proposed detail |
| (1, 8) ↔ (0, 9) | Merging would put two different features from image 0 in one track |

The last connection conflicts with the others. The teaching builder rejects a conflicting merge and records why. It does not automatically decide which pair is wrong: that needs images and geometry. A closed cycle is not proof of physical correctness either; a repeated pattern can produce a consistent false cycle.

Sorting keys gives reproducible track numbers for the same graph, regardless of input edge order. Adding new data can change the groups and their numbers. Persistent exchange therefore keeps the observation keys and an explicit mapping, rather than assuming that an ordinal track number will remain unchanged.

```python
edges = [((0,4),(1,8)), ((1,8),(2,2)), ((2,2),(0,4)),
         ((0,9),(2,7)), ((1,8),(0,9))]
tracks = sg.build_tracks(edges)
print(tracks)
assert tracks == sg.build_tracks(edges[::-1])
for track in tracks["tracks"]:
    image_ids = [key[0] for key in track["observations"]]
    assert len(image_ids) == len(set(image_ids))
```

```text
{'tracks': [{'id': 0, 'observations': [(0, 4), (1, 8), (2, 2)]}, {'id': 1, 'observations': [(0, 9), (2, 7)]}], 'rejected': [{'edge': [(0, 9), (1, 8)], 'reason': 'two features from one image'}], 'singletons': []}
```

## Intersecting two rays without a hidden step

Take the exact pair from [R06](sfm-03-en.md). The first camera is at the origin; the second is 0.5 m to the right. Pixel coordinates are $(359.5,259.5)$ and $(259.5,259.5)$ px. Calibration $[800,800,319.5,239.5]$ converts them to $(0.05,0.025)$ and $(-0.075,0.025)$.

Multiplying $[R\mid t]$ by the homogeneous point $\tilde P=(X,Y,Z,1)^T$ gives camera coordinates. Call the matrix rows $p_1^T,p_2^T,p_3^T$. Projection requires $x=(p_1^T\tilde P)/(p_3^T\tilde P)$. Multiply by the denominator and move everything to the left: $(xp_3^T-p_1^T)\tilde P=0$. The vertical coordinate supplies a second row, $(yp_3^T-p_2^T)\tilde P=0$.

Two cameras provide four equations:

```math
A\tilde P=0,\qquad
A=\begin{bmatrix}
-1&0&0.05&0\\
0&-1&0.025&0\\
-1&0&-0.075&0.5\\
0&-1&0.025&0
\end{bmatrix}.
```

The first equation is $-X+0.05Z=0$, so $X=0.05Z$. The third is $-X-0.075Z+0.5=0$. Substitute the first into the third: $-0.05Z-0.075Z+0.5=0$. Combining coefficients gives $0.125Z=0.5$, hence $Z=4$ m. Then $X=0.05\cdot4=0.2$ m and $Y=0.025\cdot4=0.1$ m.

The last row repeats the second: with a perfectly parallel horizontal baseline, vertical observations add no new independent equation. The horizontal difference between rays supplied depth. With coincident camera centres, that difference would be absent altogether.

```python
k = np.array([800.,800.,319.5,239.5])
poses = np.array([[0,0,0,0,0,0],[0,0,0,-.5,0,0],[0,0,0,-1,0,0]],float)
truth = np.array([.2,.1,4.])
exact_pixels = sg.project_scene([truth],poses,k)[:,0]
normalized = sg.normalized_pixels(exact_pixels[:2],k)
projections = np.array([sg.pose_matrix(pose) for pose in poses[:2]])
A = np.array([row for (x,y),p in zip(normalized,projections)
              for row in (x*p[2]-p[0],y*p[2]-p[1])])
U,singular,Vt = np.linalg.svd(A)
homogeneous = Vt[-1]
print("A =", A, sep="\n")
print("singular:", singular)
print("homogeneous:", homogeneous)
print("point:", homogeneous[:3]/homogeneous[3])
assert np.allclose(homogeneous[:3]/homogeneous[3],truth)
```

```text
A =
[[-1.     0.     0.05   0.   ]
 [ 0.    -1.     0.025  0.   ]
 [-1.    -0.    -0.075  0.5  ]
 [ 0.    -1.     0.025  0.   ]]
singular: [1.46059  1.414655 0.353271 0.      ]
homogeneous: [0.048436 0.024218 0.968719 0.24218 ]
point: [0.2 0.1 4. ]
```

## Noise turns an intersection into a compromise

Move the second feature measurement by $(+1,-0.4)$ px. The rays no longer intersect exactly. The noisy homogeneous system may have no nonzero solution that makes every row zero.

SVD from M04 gives the closest algebraic solution: the last column of $V$ minimizes $\|A\tilde P\|$ subject to $\|\tilde P\|=1$. The length constraint excludes the meaningless zero vector. The first three components are then divided by the fourth. A fourth component near zero indicates a point at a very large distance; the code does not present it as a stable finite point.

This is DLT, the direct linear transformation. Its error measures the equations in $A$, not distances on a photograph. Row scales and depth affect it. DLT therefore provides an initialization, followed by minimization of a meaningful pixel error:

```math
L(P)=\frac12\sum_{j=1}^{m}\left\|\pi(K_j,R_jP+t_j)-q_j\right\|^2.
```

$j$ identifies an observing camera and $m\ge2$ is the number of views; $q_j=(u_j,v_j)$ is the measured pixel. The function $\pi$ divides transverse coordinates by depth and applies focal length and principal point. A residual is prediction minus measurement: two numbers in px. Its squared norm is the sum of their squares in px². The factor one half simplifies differentiation without changing the minimum.

For this pair, reconstruction gives $P\approx(0.202020,0.1,4.040404)$ m. Predicted horizontal coordinates match both measurements, while the vertical coordinate becomes 259.3 px, halfway between 259.5 and 259.1. Vertical residuals are −0.2 and +0.2 px. The root mean squared error **per image observation** is:

```math
\mathrm{RMS}=\sqrt{\frac{(0^2+(-0.2)^2)+(0^2+0.2^2)}{2}}=0.2\ \text{px}.
```

The denominator is two observations, not four coordinates. A small RMS can coexist with a 4 cm depth error: the two measurements describe different things.

```python
measured = exact_pixels.copy()
measured[1] += [1.,-.4]
two = sg.triangulate_multiview(measured[:2],poses[:2],k)
third_prediction = sg.project_scene([two["point"]],poses[2:],k)[0,0]
third_residual = third_prediction-exact_pixels[2]
print("two views:", two)
print("third prediction:",third_prediction,"measured:",exact_pixels[2])
print("independent third-view error:",np.linalg.norm(third_residual),"px")
three = sg.triangulate_multiview(measured,poses,k)
print("three-view point:",three["point"],"fitting RMS:",three["rms_px"])
```

```text
two views: {'point': array([0.20202 , 0.1     , 4.040404]), 'linear_point': array([0.20202, 0.1    , 4.0404 ]), 'singular_values': array([1.460576, 1.414647, 0.353069, 0.000343]), 'residuals_px': array([[ 0. , -0.2],
       [-0. ,  0.2]]), 'rms_px': 0.19999999999998863, 'depths': array([4.040404, 4.040404]), 'angle_deg': 7.078171372108489}
third prediction: [161.5 259.3] measured: [159.5 259.5]
independent third-view error: 2.0099751240339048 px
three-view point: [0.201667 0.099333 4.      ] fitting RMS: 0.5077182070575774
```

## The third view checks first, then refines

The third camera is 1 m to the right of the first. The true point would appear at $(159.5,259.5)$ px. The two noisy observations predict $(161.5,259.3)$ px. The independent residual $(2,-0.2)$ px has length $\sqrt{4+0.04}\approx2.010$ px, noticeably larger than the 0.2 px fitting RMS.

Now the third observation joins the fit. The point becomes approximately $(0.201667,0.099333,4)$ m, with these residuals:

| View | u residual, px | v residual, px |
|---|---:|---:|
| 0 | +0.333333 | −0.133333 |
| 1 | −0.666667 | +0.266667 |
| 2 | +0.333333 | −0.133333 |

Depth is more accurate even though the overall RMS rises to 0.5077 px. The inconsistent measurement now shares its error with two other observations. Comparing 0.2 and 0.5077 as quality on the same dataset would be wrong: both the number and composition of observations changed. Comparing a reconstructed point with the known synthetic point reveals how the extra observation changes depth and residuals.

Once included, the third view is no longer independent. Another check needs a fourth view or observations set aside before fitting. Knowing an evaluation camera's pose does not permit its measured features to enter the fitting track.

```python
fig,axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
centers = np.array([sg.camera_center(p) for p in poses])
for center in centers:
    axes[0].plot([center[0],truth[0]],[center[2],truth[2]],"--",color="#8796b2",alpha=.6)
axes[0].scatter(centers[:,0],centers[:,2],marker="s",color="#579bf4",label="cameras")
for p,label,c in [(truth,"true","#199e80"),(two["point"],"2 views","#dd704f"),(three["point"],"3 views","#a778e8")]:
    axes[0].scatter(p[0],p[2],label=label,color=c,s=60)
axes[0].set_xlabel("X, m"); axes[0].set_ylabel("Z, m"); axes[0].legend(); axes[0].grid(alpha=.2)
prediction_two = sg.project_scene([two["point"]],poses,k)[:,0]
prediction_three = sg.project_scene([three["point"]],poses,k)[:,0]
x = np.arange(3)
axes[1].bar(x-.18,np.linalg.norm(prediction_two-measured,axis=1),width=.35,label="2 views")
axes[1].bar(x+.18,np.linalg.norm(prediction_three-measured,axis=1),width=.35,label="3 views")
axes[1].set_xticks(x); axes[1].set_xlabel("camera ID"); axes[1].set_ylabel("residual, px"); axes[1].legend()
plt.show()
```

![Figure 1](../../assets/sfm4/en/figure-01.png)

## From a linear point to a pixel minimum

Point refinement uses the step from M03, now changing $X,Y,Z$. For a parallel camera with translation $t_x$, the horizontal pixel is $u=f(X+t_x)/Z+c_x$. Its derivatives are:

```math
\frac{\partial u}{\partial X}=\frac fZ,\qquad
\frac{\partial u}{\partial Y}=0,\qquad
\frac{\partial u}{\partial Z}=-\frac{f(X+t_x)}{Z^2}.
```

At $X=0.2$, $Z=4$, $f=800$ and $t_x=0$, the first Jacobian row is $(200,0,-10)$ px/m. Increasing $X$ by 0.001 m changes the pixel by about +0.2 px. Increasing $Z$ by 0.001 m changes it by about −0.01 px. For the second camera, $t_x=-0.5$ makes the depth derivative $+15$ px/m. These different signs help distinguish sideways point motion from a depth change.

Rows from all views form a $2m\times3$ Jacobian $J$. The linear residual approximation is $r(P+\Delta P)\approx r(P)+J\Delta P$. We solve $J\Delta P\approx-r$. The code adds a small damping term and then checks the proposed point's **actual** pixel error. A step that increases it is rejected. This check matters because division by depth is nonlinear.

The experiment computes Jacobian entries by symmetric finite differences. This keeps the code short and makes the numerical derivative directly comparable to the three numbers above. Production systems generally use analytic derivatives or automatic differentiation.

```python
def point_residual(p):
    return (sg.project_scene([p],poses,k)[:,0]-measured).ravel()
J = finite_jacobian(point_residual,truth,epsilon=1e-6)
print(J)
np.testing.assert_allclose(J[0],[200,0,-10],atol=1e-6)
np.testing.assert_allclose(J[2],[200,0,15],atol=1e-6)
```

```text
[[200.   0. -10.]
 [  0. 200.  -5.]
 [200.   0.  15.]
 [  0. 200.  -5.]
 [200.   0.  40.]
 [  0. 200.  -5.]]
```

## Checks before a point enters the cloud

The connection to the source images remains part of the result. Each point keeps its coordinates, track identifier, observation keys, per-view residuals, depths, and ray angle. Without these, a good-looking cloud is difficult to audit: the pixel supporting each point is unknown.

Negative depth, nearly parallel rays, multiple features from one image in a track, and a large residual call for different actions. The first suggests checking pose signs and false matches; the second needs another viewpoint; the third needs the connection graph; the fourth needs the measurement, calibration, object motion, or pose. Removing every high-error point can hide a systematic lens-model error.

Three nearly identical viewpoints increase the observation count while leaving depth weak. The **largest acute angle between ray lines** is useful here: each pair uses $\alpha=\min(\theta,180^\circ-\theta)$, followed by the maximum over pairs. It indicates whether at least one informative baseline exists. A directional angle near 180° is not a good baseline: opposite rays can also lie almost on one line. Even a large $\alpha$ cannot protect against a mistaken feature identity. Geometric conditioning and match correctness must be checked together.

For example, place the first camera at the origin and the second 8 m along z, rotated 180° around y. For point $(0.001,0,4)$ m with focal length 800 px, horizontal pixels are 319.7 and 319.3. The rays are nearly opposite: their full angle is about 179.97°, but the useful acute angle is only 0.03°. Moving the second measurement by +0.1 px changes depth from 4 m to 2.6667 m while the pair residual remains zero. The number 179.97° does not indicate stable depth.

<details>
<summary>Experiment: the second-image coordinate moves another 1 px</summary>

Horizontal disparity becomes 98 px instead of the exact 100 px. With a 0.5 m baseline, depth becomes $800\cdot0.5/98=4.081633$ m. Two observations can agree almost perfectly while predicting a third view incorrectly. A small two-view residual therefore cannot replace a held-out check.

</details>

<details>
<summary>Experiment: one track contains (0, 4), (1, 8), and (0, 9)</summary>

Two different features in one image cannot both be the observation of one static 3D point. The track conflicts before triangulation begins. Selecting the feature with the smaller residual without examining the original links can reinforce a false match. The conflict is recorded, then the pairs and actual image patches are checked.

</details>

Camera poses have been treated as correct so far. [R08](sfm-05-en.md) lets both cameras and points move, while preserving the explicit link between every residual and its observation.
