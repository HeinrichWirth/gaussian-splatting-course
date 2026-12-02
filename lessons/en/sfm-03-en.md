[Jupyter notebook](../../notebooks/en/sfm-03.ipynb)


# R06. Two Images and Four Camera Poses

The same details have been found in two images. The geometric check in [R05](sfm-02-en.md) removed some false pairs. One question remains: where was the second camera relative to the first?

The first scene is deliberately small. Both cameras face forward; the second is 0.5 m to the right. A point lies 0.2 m to the right of the first camera, 0.1 m below it, and 4 m in front. These numbers are known only because the experiment is synthetic. During reconstruction they will be hidden, leaving the measured pixels.

Calibration supplies the intrinsics: 800 px focal length along both axes and principal point (319.5, 239.5) px. Lens distortion has already been removed. We will work through an exact pair before adding noise, reducing the camera movement, and considering a flat wall.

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

## From a pixel to a direction

Let the world point be $P=(X,Y,Z)$. The first camera defines the world axes: right, down, forward. The second camera is at $C_2=(0.5,0,0)$ m. The **world-to-camera** transformation is $P_2=R P+t$. Here $R=I$ applies no rotation and $t=(-0.5,0,0)$ m subtracts the camera position. The translation is negative even though the camera moved right.

The first camera sees $P_1=(0.2,0.1,4)$ m; the second sees $P_2=(-0.3,0.1,4)$ m. Dividing the transverse coordinates by depth gives directions. Focal length then converts them to pixels:

```math
\begin{aligned}
x_1&=0.2/4=0.05,&y_1&=0.1/4=0.025,\\
u_1&=800\cdot0.05+319.5=359.5,&v_1&=800\cdot0.025+239.5=259.5,\\
x_2&=-0.3/4=-0.075,&y_2&=0.1/4=0.025,\\
u_2&=800\cdot(-0.075)+319.5=259.5,&v_2&=259.5.
\end{aligned}
```

$u,v$ are in px. $x,y$ are dimensionless because the metres in the numerator and denominator cancel. The inverse operation uses calibration: $x=(u-c_x)/f_x$, $y=(v-c_y)/f_y$. The third direction component is written as 1. This is not a unit-length vector; it is a convenient representative of the same ray.

```math
\hat p_1=\begin{bmatrix}0.05\\0.025\\1\end{bmatrix},\qquad
\hat p_2=\begin{bmatrix}-0.075\\0.025\\1\end{bmatrix}.
```

```python
k = np.array([800., 800., 319.5, 239.5])
poses = np.array([[0,0,0,0,0,0], [0,0,0,-.5,0,0]], float)
point = np.array([[.2,.1,4.]])
pixels = sg.project_scene(point, poses, k)[:,0]
print(pixels)
print(sg.normalized_pixels(pixels, k))
```

```text
[[359.5 259.5]
 [259.5 259.5]]
[[ 0.05   0.025]
 [-0.075  0.025]]
```

## What the essential matrix stores

In [R05](sfm-02-en.md), a correspondence obeyed $p_2^T F p_1=0$ in pixel coordinates. Substitute $p_1=K_1\hat p_1$ and $p_2=K_2\hat p_2$. Transposition reverses the product order: $(K_2\hat p_2)^T=\hat p_2^T K_2^T$. Therefore:

```math
\hat p_2^T\underbrace{K_2^T F K_1}_{E}\hat p_1=0.
```

$E$ is the essential matrix. With correct calibration it relates to the pose through $`E=[t]_{\times} R`$. The bracket with a cross denotes a cross-product matrix: $`[t]_{\times} a=t\times a`$. It produces a vector perpendicular to the translation and the rotated ray. Its dot product with the other ray is zero when all three directions lie in one epipolar plane.

For the translation in our example:

```math
[t]_{\times}=
\begin{bmatrix}
0&-t_z&t_y\\t_z&0&-t_x\\-t_y&t_x&0
\end{bmatrix}
=\begin{bmatrix}0&0&0\\0&0&0.5\\0&-0.5&0\end{bmatrix}.
```

Since $R=I$, this is also $E$. Multiplying by the first ray gives $(0,0.5,-0.0125)$. The dot product with the second ray is $0+0.025\cdot0.5-0.0125=0$. This exposes the actual equality tested by the correspondences.

Multiplying all of $E$ by any nonzero number leaves zero unchanged. Its entries therefore cannot reveal translation length in metres. They can reveal direction and rotation. Supplying calibration does not create a physical scale either.

## Why SVD gives four possibilities

SVD from [M04](estimation-04-en.md) separates a matrix into two orthogonal transformations and three stretches: $E=U\Sigma V^T$. An ideal essential matrix has two equal stretches and one zero. In our example they are $0.5,0.5,0$.

The cross product explains this pattern. Along $t$ it gives zero: $t\times t=0$. Within the plane perpendicular to $t$, it turns a direction through a right angle and multiplies its length by $\|t\|$. Two perpendicular directions in that plane receive the same stretch. The rotation $R$ preserves lengths.

Noise might produce 0.53, 0.47 and 0.02. We replace the first two by their average, $(0.53+0.47)/2=0.5$, and the last by zero. This approximation obeys the essential-matrix constraint; it does not yet prove that the matches are correct.

Write the third column of $U$ as $u_3$. Why does this column give translation? From $`E=[t]_{\times} R`$:

```math
E^Tt=R^T[t]_{\times}^Tt=0.
```

The cross product of translation with itself is zero, so $t$ lies in the left null direction of $E$: its transpose maps that vector to zero. In the SVD, this is $u_3$, the column of $U$ associated with the zero singular value. The orthogonal columns of $U$ have length 1, making $u_3$ a unit translation direction with an unresolved sign. Two rotations are formed with the right-angle matrix $W$:

```math
W=\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix},\qquad
R_a=UWV^T,\qquad R_b=UW^TV^T.
```

The signs of SVD columns are ambiguous. The code flips the last column of $U$ or row of $V^T$ if that matrix has a negative determinant. This does not change the reconstructed $E$, because its last singular multiplier is zero. It does make both candidate matrices $R$ proper rotations with determinant +1, without a reflection.

Why $W$? For $e_3=(0,0,1)$, the matrix $`[e_3]_{\times}`$ contains the same turn in its first two coordinates and zero in the third. Direct multiplication gives $`[e_3]_{\times} W=-\mathrm{diag}(1,1,0)`$ and $`[e_3]_{\times} W^T=\mathrm{diag}(1,1,0)`$. After the transformations $U,V^T$, both pairs reproduce the same $E$ up to sign and an overall multiplier.

Each rotation permits two translation signs: $(R_a,+u_3)$, $(R_a,-u_3)$, $(R_b,+u_3)$ and $(R_b,-u_3)$. The epipolar equality cannot distinguish them. It works equally well in front of and behind a camera.

The same four candidates and unit translation length are documented for `decomposeEssentialMat` and `recoverPose` in the [OpenCV documentation](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html).

```python
E = sg.skew([-.5,0,0])
print("E =", E, sep="\n")
print("singular values:", np.linalg.svd(E, compute_uv=False))
options = sg.decompose_essential(E)
first = np.column_stack([np.eye(3), np.zeros(3)])
for number, option in enumerate(options, 1):
    second = np.column_stack([option["R"], option["t"]])
    recovered, _ = sg.triangulate_linear(sg.normalized_pixels(pixels,k), [first,second])
    print(number, "t =", option["t"], "R =", option["R"].round(3).tolist(),
          "depths =", [recovered[2], (option["R"]@recovered+option["t"])[2]])
```

```text
E =
[[ 0.  -0.   0. ]
 [ 0.   0.   0.5]
 [-0.  -0.5  0. ]]
singular values: [0.5 0.5 0. ]
1 t = [-1. -0. -0.] R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]] depths = [np.float64(-39.99999999999985), np.float64(39.99999999999985)]
2 t = [1. 0. 0.] R = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]] depths = [np.float64(39.99999999999985), np.float64(-39.99999999999985)]
3 t = [-1. -0. -0.] R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] depths = [np.float64(7.999999999999998), np.float64(7.999999999999998)]
4 t = [1. 0. 0.] R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] depths = [np.float64(-7.999999999999998), np.float64(-7.999999999999998)]
```

## Positive depth selects the side

Each candidate intersects two rays to recover a point. This is triangulation; [R07](sfm-04-en.md) will unpack its rows and numbers. For now, the calculation uses the inspectable `triangulate_linear` function.

The correct hypothesis places the point in front of **both** cameras: $Z_1>0$ and $Z_2>0$. Only one option gives two positive depths for our pair. This test is called cheirality. With noise, many points are checked rather than a single match. The experiment below requires at least 90% positive points and a unique winner by count. These are experiment settings, not a universal guarantee for every capture.

SVD returns a translation of length 1. The true baseline was 0.5 m, so the reconstructed point becomes $(0.4,0.2,8)$ in **baseline units**. If the 0.5 m baseline is known, multiplying every coordinate and translation by 0.5 recovers metres. Without that measurement, labelling the depth “8 m” would invent a scale.

Comparing the candidates shows the cameras and reconstructed point. The connecting rays reveal their relative positions; depth signs determine whether the point lies in front of both cameras. The other solutions can look geometrically tidy while putting the observed point behind a camera.

```python
fig, axes = plt.subplots(2,2,figsize=(9,6), constrained_layout=True)
for number, (option, ax) in enumerate(zip(options,axes.flat),1):
    r,t = option["R"], option["t"]
    p,_ = sg.triangulate_linear(sg.normalized_pixels(pixels,k), [first,np.column_stack([r,t])])
    c = -r.T@t
    good = p[2]>0 and (r@p+t)[2]>0
    color = "#199e80" if good else "#dd704f"
    for center in (np.zeros(3),c):
        ax.plot([center[0],p[0]],[center[2],p[2]],"--",color=color)
    ax.scatter([0,c[0]],[0,c[2]],c=["#579bf4","#a778e8"],marker="s",s=65)
    ax.scatter(p[0],p[2],c=color,s=70)
    ax.set_title(("Гипотеза " if language=="ru" else "Hypothesis ")+str(number))
    ax.set_xlabel("X / baseline"); ax.set_ylabel("Z / baseline")
    ax.grid(alpha=.2)
plt.show()
```

![Figure 1](../../assets/sfm3/en/figure-01.png)

## A small shift: a pose can still have unreliable depth

For parallel cameras, the horizontal pixel difference $d=u_1-u_2$ is called disparity. From $x_1=X/Z$ and $x_2=(X-b)/Z$ we obtain $x_1-x_2=b/Z$. Multiplying by focal length gives $d=fb/Z$, and moving $Z$ to the left gives $Z=fb/d$.

With $f=800$ px, $b=0.5$ m and $Z=4$ m, the difference is $100$ px. A +1 px disparity error gives $400/101=3.9604$ m, about 4 cm wrong. With a 0.01 m baseline, the difference is just 2 px. The same +1 px error gives $8/3=2.6667$ m, now 1.33 m wrong. Equal pixel errors do not imply equal depth accuracy.

The angle between the rays connects this to the picture. As the rays become nearly parallel, a small directional error moves their intersection farther. Nearly opposite rays at about 180° are also almost collinear and constrain depth poorly. Pair quality therefore uses the acute angle between the ray lines: $\alpha=\min(\theta,180^\circ-\theta)$, where $\theta$ is the full directional angle. For unit directions $d_1,d_2$, this equals $\alpha=\arccos(|d_1\cdot d_2|)$ and ranges from 0 to 90°. The code clips the absolute dot product from 0 to 1 so rounding cannot break the inverse cosine. An $\alpha$ below 0.5° is flagged as unreliable, even when both depths are positive.

With pure rotation, $t=0$ and $E=0$. The relation $\hat p_2\sim R\hat p_1$ contains no depth: near and far points along one ray move identically. Good matches can then estimate rotation, but cannot recover volume. Inventing a translation merely to produce a point cloud adds no information.

```python
rows = []
for baseline in [.5,.1,.01]:
    d = 800*baseline/4
    estimate = 800*baseline/(d+1)
    rows.append(f"| {baseline:.2f} | {d:.1f} | {estimate:.4f} | {abs(estimate-4):.4f} |")
display(Markdown("| b, m | d, px | Z with +1 px, m | error, m |\n|---|---|---|---|\n"+"\n".join(rows)))
from sfm_matching import synthetic_pair, eight_point
data = synthetic_pair(noise_px=.2, outlier_fraction=0)
F, diagnostics = eight_point(data["xy1"],data["xy2"])
recovered = sg.choose_relative_pose(sg.essential_from_fundamental(F,data["K"],data["K"]),
                                    data["xy1"],data["xy2"],data["K"],data["K"])
print("positive:", recovered["positive_count"], "/", len(data["points"]))
print("angle, deg:", recovered["median_angle_deg"], "accepted:", recovered["accepted"])
```

| b, m | d, px | Z with +1 px, m | error, m |
|---|---|---|---|
| 0.50 | 100.0 | 3.9604 | 0.0396 |
| 0.10 | 20.0 | 3.8095 | 0.1905 |
| 0.01 | 2.0 | 2.6667 | 1.3333 |

```text
positive: 60 / 60
angle, deg: 6.553272178813981 accepted: True
```

## A flat wall and a check on another pair

For a plane $n^T P=d_0$, the product $n^T P$ equals distance $d_0$ when the normal $n$ has unit length. Translation can then be written as $t=t(n^T P)/d_0$. Substituting into the pose gives:

```math
P_2=RP+t=\left(R+\frac{tn^T}{d_0}\right)P=HP.
```

One homography $H$ explains every point on the plane in normalized coordinates. Its pixel-coordinate form is $H_p=K_2HK_1^{-1}$. This is a degeneracy when estimating a fundamental matrix: many matrices $`F=[e_2]_{\times} H_p`$ satisfy the same matches. Here $e_2$ is the epipole, the image of the first camera centre in the second camera. The product $`[e_2]_{\times} H_p p_1`$ defines a line through $e_2$ and the corresponding point $H_p p_1$. The planar matches alone do not select a unique epipole. Calibration adds constraints and reduces the possibilities, but ambiguity and noise sensitivity can remain.

On another capture, useful checks compare a homography explanation with epipolar geometry, the spread of details across the image, positive depths, and ray angles. A small homography residual does not prove a planar scene: pure rotation and distant objects can look similar. A new image with translation and details at different depths provides useful evidence. Tightening the RANSAC threshold cannot create missing parallax.

<details>
<summary>Experiment: every point and translation becomes three times larger</summary>

The camera-space vector becomes $R(3P)+3t=3(RP+t)$. Projection divides both transverse coordinates and depth by the same factor of 3. Pixels stay unchanged. The cameras move farther apart and the object gets larger, but the photographs cannot choose between these scales. A measured marker size or camera baseline removes the ambiguity.

</details>

<details>
<summary>Experiment: 58 of 60 points are in front, but the average angle is 0.08°</summary>

The depth-sign check is almost satisfied, but the baseline is too small relative to distance. Two positive depths identify the side of a camera, not accuracy. The experiment flags the result as unreliable. An image with a larger translation adds information; extra optimization steps alone do not.

</details>

Next, [R07](sfm-04-en.md) joins observations into tracks and opens up the point calculation from several rays.
