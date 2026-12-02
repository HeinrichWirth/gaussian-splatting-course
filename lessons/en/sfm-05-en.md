[Jupyter notebook](../../notebooks/en/sfm-05.ipynb)


# R08. Cameras and Points Correct Each Other

Three cameras have been reconstructed and eight points linked to observations. The cloud is recognizable, but projections miss the marks. Moving one point can improve one image while worsening another. Rotating a camera moves every point it sees. The errors are coupled, so the next experiment adjusts cameras and points together.

This is bundle adjustment: jointly refining bundles of viewing rays. A bundle here consists of the rays observing one point. The experiment retains actual unknown camera positions, rotations, and three-dimensional point coordinates. Color and Gaussians are not involved yet; the error is measured between predicted and marked pixels.

The scene is synthetic. That makes it possible to measure camera accuracy and shape accuracy separately, rather than inferring both from a smaller image error. A fourth camera and its observations stay outside fitting and check the prediction afterwards.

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

## One residual links one camera to one point

Let $P_i$ be point $i$, and let $R_j,t_j$ be camera $j$'s world-to-camera pose. Write the pixel marked in the photograph as $q_{ji}$. Prediction follows the familiar chain: $P_i\rightarrow R_jP_i+t_j\rightarrow\pi(K_j,R_jP_i+t_j)$. The residual is:

```math
r_{ji}=\pi(K_j,R_jP_i+t_j)-q_{ji}.
```

It contains two coordinates in px. If the prediction is (363, 258) and the mark is (360, 262), the residual is $(3,-4)$ px: 3 px right and 4 px up. Its length is $s=\sqrt{3^2+(-4)^2}=5$ px, with squared cost $s^2/2=12.5$ px².

The sum includes only observations that actually exist, collected in $\mathcal O$. An invisible point does not create a zero measurement at an image corner. The camera pose and point coordinates enter the same residual; unrelated cameras and points do not enter it.

In the baseline experiment, all 3 cameras see all 8 points: 24 observations and 48 scalar residuals. Each camera has 6 parameters and each point has 3, giving $3\cdot6+8\cdot3=42$ parameters. Calibration is fixed at $[800,800,319.5,239.5]$ px, with distortion already removed. Also fitting focal length here would mix two different causes of error. Real reconstructions can refine intrinsics, but need sufficiently varied viewpoints and a separate check.

```python
data = sg.synthetic_bundle()
points0,poses0 = data["points_initial"],data["poses_initial"]
observations,k = data["observations"],data["intrinsics"]
residual0 = sg.bundle_residuals(points0,poses0,k,observations)
print("point 0, true:",data["points_true"][0])
print("point 0, initial:",points0[0])
print("camera 1, initial:",poses0[1])
print("first residual:",residual0[0],"px")
print("first residual length:",np.linalg.norm(residual0[0]),"px")
```

```text
point 0, true: [0.483105 0.212747 4.13508 ]
point 0, initial: [0.538365 0.15357  4.265741]
camera 1, initial: [ 0.4    2.7    0.2   -0.6    0.045 -0.025]
first residual: [  7.531268 -12.376106] px
first residual length: 14.487511663470462 px
```

## Seven motions the photographs cannot notice

Translating or rotating the entire scene together with all cameras preserves relative viewing directions. These are 3 translation freedoms and 3 rotation freedoms of the coordinate system. Scaling the object and all camera separations by the same $a>0$ multiplies transverse coordinates and depth by one number, which cancels in projection. This is the seventh freedom: scale.

Photographs cannot select values for these seven parameters. Without constraints, the system can slide along equivalent solutions and the linear step equations become singular. Choosing a reference frame is called gauge fixing.

The first camera defines the world frame in this experiment: its six parameters remain zero. The second camera's nonzero translation component $t_x=-0.6$ is also fixed, in scene units. It selects scale; the second camera's other translation components and all three angles remain free. This leaves $42-6-1=35$ parameters.

This is a convenient local constraint for this geometry, not a rule to always fix x. If translation along x is nearly zero, it is a poor scale reference. A baseline length or another stable nonzero component can be fixed instead. In a real metric project, a measured marker supplies scale. Our 0.6 is a synthetic scene unit, not information about a real object.

There are 48 equations and 35 unknowns, but counting alone is insufficient. Repeated rays, a planar configuration, a small baseline, or disconnected groups can still leave the rank low. Removing seven freedoms does not create geometric information.

```python
scaled_poses = data["poses_true"].copy()
scaled_poses[:,3:] *= 3
pixels_a = sg.project_scene(data["points_true"],data["poses_true"],k)
pixels_b = sg.project_scene(data["points_true"]*3,scaled_poses,k)
print("largest pixel change after common scaling:",np.max(np.abs(pixels_a-pixels_b)))
assert np.allclose(pixels_a,pixels_b)
```

```text
largest pixel change after common scaling: 5.684341886080802e-14
```

## A large miss should not drag the whole cloud

Squared cost grows rapidly: a 5 px residual costs 12.5 px², while 50 px costs 1250 px². One false pair can outweigh dozens of good ones. We apply the Huber function to residual length $s=\|r\|$:

```math
\rho_\delta(s)=
\begin{cases}
\frac12s^2,&0\le s\le\delta,\\
\delta(s-\frac12\delta),&s>\delta.
\end{cases}
```

The threshold $\delta>0$ is in px. With $\delta=2$, a 0.5 px residual costs $0.5\cdot0.5^2=0.125$ px². A 5 px residual costs $2(5-1)=8$ px². A 50 px residual costs $2(50-1)=98$ px². Cost keeps growing, but linearly beyond the threshold. The function neither removes a bad pair nor repairs its identity.

For one step, this becomes a weight $w=1$ when $s\le\delta$, otherwise $w=\delta/s$. Why? The derivative of cost with respect to $s$ is $s$ in the small-residual region and $\delta$ in the large one. The gradient with respect to the two residual coordinates points along $r$, with coefficient $\rho'(s)/s$. At $s=0$, its limit is 1; there is no division by zero.

The first residual in the experiment is approximately $(7.5313,-12.3761)$ px, with length 14.4875 px. At threshold 2 px its weight is $2/14.4875=0.13805$. Both coordinates share one weight: rotating a residual in the image plane should not change its cost. Applying a separate function to each coordinate would define a different model.

The total cost $L=\sum_{(j,i)\in\mathcal O}\rho_\delta(\|r_{ji}\|)$ remains in px². Small residuals retain the accuracy of squared error; large ones lose excessive influence. The threshold relates to measurement-error scale, rather than being chosen from one attractive cloud.

## The Jacobian: why most entries are empty

One point's residual in one camera depends only on those two objects. Its two Jacobian rows contain a 2×6 camera block and a 2×3 point block; columns for unrelated objects are zero. The fixed first camera contributes no free parameter block.

In the simple R07 case, the first horizontal row has point derivatives $(200,0,-10)$ px per scene unit. Its derivative with respect to $t_x$ is also $200$: moving a point right and increasing the **world-to-camera translation** move its projection identically. Other observations link different combinations of points and cameras, allowing the causes to be separated. For an identity rotation, the physical camera centre moves in the opposite direction to $t_x$.

The parameter vector mixes degrees and scene units. We therefore introduce scales $s_k$ through $p_k^{new}=p_k+s_k\Delta q_k$. The increment $\Delta q_k$ is dimensionless. Angle scales are $s_k=1$ degree; translation and point-coordinate scales are $0.1$ scene unit. Differentiation with respect to $q_k$ uses a symmetric difference:

```math
J_{lk}\approx\frac{r_l(p+s_k\varepsilon e_k)-r_l(p-s_k\varepsilon e_k)}{2\varepsilon},\qquad\varepsilon=10^{-5}.
```

$l$ indexes scalar residuals, $k$ indexes free parameters, and $e_k$ changes just one coordinate. Position perturbations are $0.1\cdot10^{-5}=10^{-6}$ scene unit; angle perturbations are $10^{-5}$ degree. The resulting $J$ is in px per dimensionless step. A finite difference does not replace the meaning of a derivative; it checks that meaning against the implemented projection.

Euler angles here define $R_zR_yR_x$ and stay near the initial small rotation. These coordinates become singular near ±90° about y. Large systems use local rotation updates on a manifold; optimizing nine free entries of $R$ would destroy its rotation constraint.

## One complete step with actual numbers

Weights are frozen at the start of a step. Each pair of rows in $J$ and entries in $r$ is multiplied by $\sqrt w$. The square root matters: squaring the error must produce $w$, not $w^2$. Call the resulting matrix and vector $A,b$. The step solves:

```math
\min_{\Delta q}\frac12\|A\Delta q+b\|^2+\frac{\lambda}{2}\|\Delta q\|^2.
```

The second term, with $\lambda>0$, is damping. It restrains a large step when the linear approximation is unreliable. Since $\Delta q$ is dimensionless, $\lambda$ has a px² scale. The implementation uses an augmented system without explicitly inverting a matrix:

```math
\begin{bmatrix}A\\\sqrt\lambda I\end{bmatrix}\Delta q
\approx\begin{bmatrix}-b\\0\end{bmatrix}.
```

The first step uses $\lambda=0.1$. Camera 1 starts at $(0.4,2.7,0.2,-0.6,0.045,-0.025)$. The first three entries are degrees, the last three are scene units. The first five free increments in $\Delta q$ are approximately:

```math
(-0.381906,0.298367,-0.162070,-0.236875,0.390047).
```

The fixed $t_x$ is absent from this list.

Angle increments have scale 1. The translations $t_y,t_z$ have scale 0.1:

```math
\begin{aligned}
r_x^{new}&=0.4-0.381906=0.018094^\circ,\\
r_y^{new}&=2.7+0.298367=2.998367^\circ,\\
r_z^{new}&=0.2-0.162070=0.037930^\circ,\\
t_y^{new}&=0.045+0.1(-0.236875)=0.0213125,\\
t_z^{new}&=-0.025+0.1(0.390047)=0.0140047.
\end{aligned}
```

The other free camera and every point are updated at the same time. Projections and the **original Huber cost** are then recomputed. It drops from about 511.4188 to 0.67433 px². The step is accepted and damping is divided by three. If cost increased or a point moved behind a camera, the step would be rejected and damping multiplied by ten. Weights are recomputed on the next step.

This is a small teaching version of IRLS/LM: iteratively reweighted least squares with a damped step. It is not a complete copy of Ceres's trust-region strategy. In particular, this acceptance rule compares actual costs rather than the ratio of predicted to actual improvement.

```python
fitted = sg.bundle_adjust(points0,poses0,k,observations,steps=25,huber_delta=2.)
first_step = fitted["first_step"]
print("J shape:",first_step["jacobian_scaled"].shape)
print("first residual:",first_step["residual"][:2])
print("weight:",first_step["weights"][0])
print("first 5 scaled increments:",first_step["delta_scaled"][:5])
print("first step:",fitted["trace"][0])
before = sg.scene_errors(points0,poses0,data)
after = sg.scene_errors(fitted["points"],fitted["poses"],data)
display(Markdown("| metric | before | after |\n|---|---:|---:|\n"+
                 "\n".join(f"| {key} | {before[key]:.6f} | {after[key]:.6f} |" for key in before)))
fig,axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
axes[0].imshow(np.abs(first_step["jacobian_scaled"])>1e-8,aspect="auto",cmap="Blues",interpolation="nearest")
axes[0].set_xlabel("free parameter"); axes[0].set_ylabel("scalar residual")
axes[0].set_title("Jacobian nonzero pattern")
costs = [fitted["trace"][0]["cost_before"]]+[s["cost_candidate"] if s["accepted"] else s["cost_before"] for s in fitted["trace"]]
axes[1].semilogy(range(len(costs)),costs,"o-",color="#199e80")
axes[1].set_xlabel("step");axes[1].set_ylabel("Huber cost, px²");axes[1].grid(alpha=.2)
plt.show()
```

```text
J shape: (48, 35)
first residual: [  7.531268 -12.376106]
weight: 0.13804993200060023
first 5 scaled increments: [-0.381906  0.298367 -0.16207  -0.236875  0.390047]
first step: {'step': 1, 'cost_before': 511.41881087008767, 'cost_candidate': 0.6743299912027068, 'accepted': True, 'damping': 0.1, 'rms_px': 14.00849280208046}
```

| metric | before | after |
|---|---:|---:|
| shape_rmse_units | 0.090360 | 0.024188 |
| camera_center_rmse_units | 0.040658 | 0.001609 |
| rotation_rmse_deg | 0.439695 | 0.055535 |
| heldout_rms_px | 13.961751 | 0.453797 |

![Figure 1](../../assets/sfm5/en/figure-01.png)

## How a large solver uses the empty blocks

Most Jacobian entries in the figure are zero. Storing a large dense matrix for those zeros is expensive. After weighting, the normal equations can be separated into cameras $\Delta c$ and points $\Delta p$:

```math
\begin{bmatrix}U&W\\W^T&V\end{bmatrix}
\begin{bmatrix}\Delta c\\\Delta p\end{bmatrix}
=-\begin{bmatrix}g_c\\g_p\end{bmatrix}.
```

$U$ links camera parameters, $V$ links point parameters, and $W$ contains their interaction; $g_c,g_p$ are the matching gradient parts. Damping has been added to the diagonal blocks. Since no residual contains two different points, $V$ consists of separate 3×3 blocks. Its equation is $W^T\Delta c+V\Delta p=-g_p$, giving:

```math
\Delta p=-V^{-1}(g_p+W^T\Delta c).
```

Substitution into the first row gives a reduced system for cameras alone:

```math
(U-WV^{-1}W^T)\Delta c=-g_c+WV^{-1}g_p.
```

This is the Schur complement. The inverse notation describes the algebra; an implementation can solve small systems for the blocks of $V$ without constructing a full $V^{-1}$.

A two-number check makes the elimination concrete. Let $4c+p=2$ and $c+2p=-1$. The second equation gives $p=(-1-c)/2$. Substitution yields $4c+(-1-c)/2=2$, or $3.5c=2.5$, hence $c=5/7$. Back-substitution gives $p=-6/7$. This matches directly solving the two equations. Bundle adjustment replaces these numbers with camera and point blocks.

Our teaching scene is small, so its code keeps a dense Jacobian and solves the augmented system with SVD-based `lstsq`. That becomes slow and memory-hungry on a large capture. The sparse structure and Schur solver variants are described in the [Ceres documentation](https://github.com/ceres-solver/ceres-solver/blob/master/docs/source/nnls_solving.rst); they explain why production COLMAP can handle far more points.

```python
small_direct = np.linalg.solve([[4,1],[1,2]],[2,-1])
c = (2+.5)/(4-.5)
p = (-1-c)/2
print("direct:",small_direct,"eliminated:",[c,p])
np.testing.assert_allclose(small_direct,[c,p])
```

```text
direct: [ 0.714286 -0.857143] eliminated: [0.7142857142857143, -0.8571428571428572]
```

## Cost went down. What became more accurate?

In the baseline, each pixel coordinate has noise with standard deviation 0.05 px and generator seed 17. This is controlled small noise, not a promise of that accuracy in an ordinary photograph. Fitting RMS drops from about 14.0085 to 0.03387 px. That is not the whole report.

| Separate check | Before | After |
|---|---:|---:|
| Point-coordinate RMS, scene units | 0.090360 | 0.024188 |
| Camera-centre RMS, scene units | 0.040658 | 0.001609 |
| Rotation-error RMS, degrees | 0.439695 | 0.055535 |
| Fourth-view RMS, px | 13.961751 | 0.453797 |

Shape error compares each estimated point to the known true point with the same identifier. Camera centre is computed as $C=-R^Tt$; comparing translations $t$ alone at different rotations would not compare camera positions. Rotation error uses the relative rotation $R_{est}R_{true}^T$. Its angle $\theta=\arccos((\mathrm{tr}(R)-1)/2)$ follows from the trace of a rotation matrix: one fixed axis contributes 1 and the other two contribute $2\cos\theta$. Trace means the sum of diagonal entries. The cosine argument is clipped from −1 to 1, then radians are converted to degrees.

These comparisons share one fixed reference frame. Real scenes usually lack true coordinates. Held-out observations, measured distances, and independent calibration can then provide checks, but a small residual cannot be reported as a measured shape error.

The fourth view's known synthetic pose is used only for projection after fitting. That view adds no tracks, changes no points, and does not select the Huber threshold. This checks a new viewpoint with a known pose; it does not measure the ability to recover that pose independently.

## Two cases where a pleasing curve is insufficient

The first experiment raises noise to 0.2 px while keeping the same true points, initial scene, and random perturbation directions. Final reprojection error is small, but shape error becomes about 0.1008 rather than the initial 0.0904 scene unit. Cameras and the new view still improve. Optimization is solving the stated pixel problem correctly; weakly constrained depth is also adapting to noise.

The second experiment shifts one observation, camera 2 and point 3, by $(14,-10.5)$ px, a displacement of length 17.5 px. We compare squared error with Huber at the predetermined 0.6 px threshold on the same data. Camera-centre error after squared fitting is about 0.0850 scene unit, versus 0.0117 after Huber. Shape error falls from 0.0647 to 0.0526. Yet new-view error **increases** slightly, from 2.406 to 2.529 px. Outlier resistance is not proof that every metric will improve.

In both cases, individual residuals and geometry are more informative than one total. Diagnosis returns to the image and track: a wrong detail, inaccurate measurement, weak baseline, wrong lens model, or scene motion. Joint refinement creates no new correspondences and does not automatically turn a poor initialization into a correct one. It is local optimization and can settle into a wrong minimum.

```python
noisy = sg.synthetic_bundle(noise_px=.2)
noisy_fit = sg.bundle_adjust(noisy["points_initial"],noisy["poses_initial"],k,noisy["observations"])
print("noise .2, before:",sg.scene_errors(noisy["points_initial"],noisy["poses_initial"],noisy))
print("noise .2, after:",sg.scene_errors(noisy_fit["points"],noisy_fit["poses"],noisy))
corrupt = sg.synthetic_bundle(noise_px=.05,outlier_px=14)
comparison = {}
for name,delta in [("squared",1e6),("Huber",.6)]:
    fit = sg.bundle_adjust(corrupt["points_initial"],corrupt["poses_initial"],k,corrupt["observations"],steps=60,huber_delta=delta)
    comparison[name] = sg.scene_errors(fit["points"],fit["poses"],corrupt)
    print(name,comparison[name])
assert comparison["Huber"]["camera_center_rmse_units"] < comparison["squared"]["camera_center_rmse_units"]
assert comparison["Huber"]["heldout_rms_px"] > comparison["squared"]["heldout_rms_px"]
```

```text
noise .2, before: {'shape_rmse_units': 0.09035973057043159, 'camera_center_rmse_units': 0.04065809905972958, 'rotation_rmse_deg': 0.4396954314509354, 'heldout_rms_px': 13.961751391692054}
noise .2, after: {'shape_rmse_units': 0.10078599292025846, 'camera_center_rmse_units': 0.006514836226644333, 'rotation_rmse_deg': 0.2246760820042961, 'heldout_rms_px': 1.8495867130753754}
```

```text
squared {'shape_rmse_units': 0.06469685861613861, 'camera_center_rmse_units': 0.08498100711559524, 'rotation_rmse_deg': 1.107339101275335, 'heldout_rms_px': 2.4063670923211196}
```

```text
Huber {'shape_rmse_units': 0.05259081493920311, 'camera_center_rmse_units': 0.01172509798019995, 'rotation_rmse_deg': 0.18898603354577573, 'heldout_rms_px': 2.528592685849107}
```

## What passes to the next experiment

The refined result keeps calibration, pose-transform directions, units and the fixed scale, point identifiers, original observations, split assignments, and residuals. Rejected tracks and their reasons are recorded separately. A file containing only colored points discards evidence needed to check reconstruction.

A new capture receives the same checks: observation connectivity, positive depths, parallax, cost changes, residual distribution across cameras, and held-out views. Errors growing near every image edge first suggest calibration. One unstable track suggests its measurements. If an entire camera group is disconnected from the rest, one global scale constraint is insufficient: every component has its own ambiguity.

<details>
<summary>Experiment: all cameras stay fixed and only points change</summary>

This becomes the multiview triangulation of R07, repeated for every track. Camera errors cannot be corrected. Points can distort the shape while trying to compensate for a wrong pose. Comparing “points only” with “cameras and points together” therefore makes sense on the same scene with identical independent observations.

</details>

<details>
<summary>Experiment: cost fell, but the object became twice as large</summary>

Without a scale constraint, doubling all points and translations leaves projections unchanged. This is neither a shape improvement nor a projection bug: scale has not been chosen. Fixing the reference frame allows physically equivalent solutions to be compared in one coordinate system.

</details>

Next, [R09](sfm-06-en.md) brings feature detection, matching, geometric verification, camera registration, triangulation, and joint refinement into one pass through a real photo sequence.
