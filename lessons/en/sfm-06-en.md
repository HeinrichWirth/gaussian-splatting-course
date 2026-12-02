[Jupyter notebook](../../notebooks/en/sfm-06.ipynb)


# Photographs go through COLMAP

[Cameras and a cloud refine together](sfm-05-en.md) · [Course curriculum](../../CURRICULUM.md)

The separate point experiments already show how a match becomes a constraint, two rays provide depth, and joint fitting moves cameras together with the cloud. Now a folder of photographs replaces the small synthetic scene. No camera poses are supplied to the reconstruction.

The series contains 21 views of a sculpture. Twenty participate in reconstruction; `DSC_4040.jpg` was held out beforehand. These are open NVIDIA photographs from `PhysicalAI-NuRec-PPISP`, not the author's own capture. Source information, the CC BY 4.0 license, checksums and resizing history are in the [data description](../../data/sfm-example/README.md).

One limitation matters immediately: these are processed JPEGs accompanied by a PINHOLE camera model. The exact rectification procedure is not documented, so the files are not presented as raw sensor measurements. This experiment estimates camera poses, a shared focal length and points from them again. Neither the numerical values of Nikon's supplied calibration nor its existing cloud enters the calculation. Model choice must be checked separately for another capture.

```python
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'sfm_data.py').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sfm_data import read_json

DATA = ROOT / 'data' / 'sfm-example'
scene = read_json(DATA / 'scene.json')
report = read_json(DATA / 'report.json')
manifest = read_json(DATA / 'manifest.json')
views = {v['id']: v for v in scene['views']}
cameras = {c['id']: c for c in scene['cameras']}
print(scene['format'])
print('registered / reconstruction:', report['registered_images'], '/', report['reconstruction_images'])
print('points:', len(scene['points']))
print('held out:', [item['name'] for item in report['evaluation']])
```

```text
gs-course-sfm-v1
registered / reconstruction: 20 / 20
points: 1353
held out: ['DSC_4040.jpg']
```

## What the recovered scene contains

The cloud stores more than colored coordinates. Every point has observations: an image identifier, a feature identifier and a measured pixel. That link leads from a suspicious location in 3D back to its source photographs.

In the experiment, green marks show measurements and orange squares show freshly calculated projections. The minimum distinct-view count keeps points seen in several photographs. The error threshold hides inaccurate points only in the display; the scene file remains unchanged. Rotating the overview also leaves the recovered cameras unchanged.

COLMAP's result contains 5337 feature observations but 5312 distinct point–view pairs: 21 points have multiple nearby detections in one image. These are 25 repeated pairs, not 25 additional viewing directions. The coverage filter therefore counts distinct image identifiers. The histogram below counts observations and preserves that distinction; the cause of each nearby detection has not been established without examining its patch.

```python
from mpl_toolkits.mplot3d import Axes3D
points = np.array([p['xyz'] for p in scene['points']])
colors = np.array([p['rgb'] for p in scene['points']]) / 255
centers = np.array([-np.array(v['world_to_camera']['R']).T @ np.array(v['world_to_camera']['t'])
                    for v in scene['views']])
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(*points.T, c=colors, s=4, alpha=.65)
ax.scatter(*centers.T, c='#425cd6', marker='^', s=35)
ax.set(xlabel='x [scene unit]', ylabel='y [scene unit]', zlabel='z [scene unit]')
ax.view_init(elev=25, azim=35)
plt.show()
```

![Figure 1](../../assets/sfm6/en/figure-01.png)

## How the photographs become this scene

`scripts/reconstruct_sfm.py` implements the complete pass through PyCOLMAP 4.2.1, COLMAP's Python interface. Installation and the execution command are collected in the [README](../../README.md#reconstructing-the-photographic-project). Here the focus is the result of each transition.

| Transition | Calculation | Evidence left for inspection |
|---|---|---|
| Photographs → features | SIFT detects distinctive locations and describes their neighborhoods | Feature counts for each image, filenames and file hashes |
| Features → candidates | Descriptors are compared across every pair of training images | Candidate counts; similar descriptions alone do not establish a match |
| Candidates → verified pairs | Geometric verification rejects inconsistent correspondences | Supporting feature counts and the image connection graph |
| Pairs → initial scene | A pair with enough parallax supplies a relative pose and points | Two cameras, depths, ray angles and initial tracks |
| Initial scene → more cameras | Known 3D points and new 2D marks provide a PnP problem; observations and points are added | Registered and missing images, and reconstruction connectivity |
| Scene → refinement | Bundle adjustment reconciles cameras, the shared focal length and points | Errors before and after refinement, and positive depths |
| Refinement → handoff | The model, undistorted images, tracks and report are saved | Reprojection that can be checked after reading the file |

SfM means Structure from Motion: scene structure and camera motion are estimated together. This is motion between still photographs; the object is assumed stationary. Highlights on the sculpture can change with camera position and create false matches. Geometric verification reduces their number but does not make the surface matte.

```python
features = report['matching']['features']
pairs = report['matching']['pairs']
print('feature counts:', features[:4])
print('image-pair records:', len(pairs))
print('connected components:', report['matching']['components'])
print('unregistered images:', report['unregistered'])
print('warnings:', report['warnings'])
print('bundle adjustment:', report['mapping'])
```

```text
feature counts: [{'name': 'DSC_4031.jpg', 'count': 4042}, {'name': 'DSC_4043.jpg', 'count': 3651}, {'name': 'DSC_4037.jpg', 'count': 4022}, {'name': 'DSC_4034.jpg', 'count': 4296}]
image-pair records: 105
connected components: [['DSC_4031.jpg', 'DSC_4034.jpg', 'DSC_4037.jpg', 'DSC_4043.jpg', 'DSC_4046.jpg', 'DSC_4049.jpg', 'DSC_4052.jpg', 'DSC_4055.jpg', 'DSC_4058.jpg', 'DSC_4061.jpg', 'DSC_4064.jpg', 'DSC_4067.jpg', 'DSC_4070.jpg', 'DSC_4073.jpg', 'DSC_4076.jpg', 'DSC_4079.jpg', 'DSC_4085.jpg', 'DSC_4088.jpg', 'DSC_4091.jpg', 'DSC_4094.jpg']]
unregistered images: []
warnings: []
bundle adjustment: {'seconds': 1.0065525000100024, 'components': 1, 'selected_component': 0, 'bundle_before': {'count': 5337, 'rms_px': 0.728579838084674, 'median_px': 0.3319122519406765, 'p90_px': 1.1678615606086553}, 'bundle_after': {'count': 5337, 'rms_px': 0.7332277297710746, 'median_px': 0.31641282707055385, 'p90_px': 1.1142267136128334}, 'bundle_loss': 'Soft L1; scale in pixels'}
```

## The focal length is unknown too

This series uses `SIMPLE_PINHOLE`: one focal length $f$ serves both axes, the principal point is at the image center, and distortion is zero. This choice agrees with the PINHOLE model accompanying the source's processed images; its numerical parameters are not copied. It is a testable restriction of this example, not a universal lens model.

The images are 1000 × 665 pixels. Initialization takes 1.2 times the longer side: $f_0=1.2\cdot1000=1200$ px. The factor 1.2 is a starting heuristic, not a Nikon measurement. Observation consistency then refines the focal length. The code below reads its final value from the actual saved model.

For original photographs that have not been rectified, `SIMPLE_RADIAL` adds one radial coefficient. `OPENCV` stores two focal lengths, a principal point, two radial and two tangential coefficients. More unknowns do not guarantee accuracy: weak viewpoints may let distortion compensate for incorrect shape. A compatible R03 calibration reduces that freedom; resizing or cropping requires the intrinsics to be updated.

```python
for camera in scene['cameras']:
    K = np.array(camera['K'])
    print('model:', camera['model'], 'size:', camera['image_size_px'])
    print('K =\n', K)
    print('initial focal / fitted focal:', 1.2 * max(camera['image_size_px']), K[0, 0])
    print('distortion:', camera['distortion'])
```

```text
model: SIMPLE_PINHOLE size: [1000, 665]
K =
 [[636.19154997   0.         499.5       ]
 [  0.         636.19154997 332.        ]
 [  0.           0.           1.        ]]
initial focal / fitted focal: 1200.0 636.1915499678714
distortion: {'model': 'Brown rational on normalized x/z,y/z', 'k1': 0.0, 'k2': 0.0, 'p1': 0.0, 'p2': 0.0, 'k3': 0.0, 'k4': 0.0, 'k5': 0.0, 'k6': 0.0}
```

## One point returns to its photograph

The file check starts with a single track. $X_w$ contains three coordinates in the scene's common frame. Rotation $R$ and translation $t$ move it into the selected camera's coordinates:

```math
X_c=R X_w+t.
```

$R$ is dimensionless; $X_w$, $X_c$ and $t$ share the same arbitrary scene units. Each matrix row contributes three products, their sum, and the corresponding translation. The code prints the three products separately. Positive $z_c$ places the point in front of the camera.

Next, $x_c/z_c$ and $y_c/z_c$ are dimensionless directions. Focal length in pixels turns them into pixel offsets, and the principal point locates those offsets:

```math
\begin{aligned}
u&=f_x(x_c/z_c)+c_x,\\
v&=f_y(y_c/z_c)+c_y.
\end{aligned}
```

COLMAP measures coordinates from the image corner: the first pixel center is (0.5, 0.5). In the course, that center is (0, 0). Export therefore subtracts 0.5 from **both** measurements and the principal point. Changing only one side of the comparison creates a systematic residual.

```python
point = scene['points'][0]
observation = point['observations'][0]
view = views[observation['view_id']]
camera = cameras[view['camera_id']]
assert camera['model'] == 'SIMPLE_PINHOLE'
R = np.array(view['world_to_camera']['R'])
t = np.array(view['world_to_camera']['t'])
X = np.array(point['xyz'])
K = np.array(camera['K'])
for i, axis in enumerate('xyz'):
    products = R[i] * X
    print(axis, 'products:', products, 'sum:', products.sum(), '+ translation:', t[i])
q = R @ X + t
direction = q[:2] / q[2]
offset = np.array([K[0, 0], K[1, 1]]) * direction
pixel = offset + K[:2, 2]
residual = pixel - observation['xy']
print('camera point:', q)
print('direction:', direction, 'pixel offset:', offset)
print('principal point:', K[:2, 2], 'predicted:', pixel)
print('measured:', observation['xy'], 'residual:', residual, 'length:', np.linalg.norm(residual))
np.testing.assert_allclose(pixel, observation['reprojection_xy'], atol=1e-8)
```

```text
x products: [-2.42922359e+00 -3.40082916e-04  1.40069895e-01] sum: -2.2894937830318107 + translation: 3.057220562768791
y products: [-0.05787757  0.02144788 -0.46459815] sum: -0.5010278447572991 + translation: -0.7128413944616406
z products: [0.11399843 0.00364227 2.7489088 ] sum: 2.866549504322572 + translation: 2.719809876097723
camera point: [ 0.76772678 -1.21386924  5.58635938]
direction: [ 0.13742882 -0.21729165] pixel offset: [  87.43105423 -138.23911069]
principal point: [499.5 332. ] predicted: [586.93105423 193.76088931]
measured: [586.6022338867188, 193.43923950195312] residual: [0.32882035 0.32164981] length: 0.4599798011149122
```

```python
photograph = Image.open(DATA / 'images' / view['name'])
measurements, predictions = [], []
for p in scene['points']:
    for obs in p['observations']:
        if obs['view_id'] == view['id']:
            measurements.append(obs['xy'])
            predictions.append(obs['reprojection_xy'])
measurements, predictions = np.array(measurements), np.array(predictions)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax in axes:
    ax.imshow(photograph)
    ax.scatter(*measurements.T, c='#20c69b', s=8, label='measured')
    ax.scatter(*predictions.T, edgecolors='#d77a49', facecolors='none', marker='s', s=24, label='projected')
    ax.set(xlabel='u [px]', ylabel='v [px]')
axes[0].set_title(view['name'])
u, v = observation['xy']
axes[1].set(xlim=(u-25, u+25), ylim=(v+25, v-25), title='50 × 50 px')
axes[1].legend()
fig.tight_layout()
plt.show()
```

![Figure 2](../../assets/sfm6/en/figure-02.png)

## What the report's error means

A feature residual contains two numbers: $r_u=u-\hat u$ and $r_v=v-\hat v$, with $\hat u,\hat v$ denoting the measurement. Its length is $\sqrt{r_u^2+r_v^2}$. For example, 0.3 px horizontally and 0.4 px vertically give $\sqrt{0.09+0.16}=0.5$ px.

RMS across observations first sums the **squared lengths**, divides by the observation count $N$, and takes a square root. Errors of length 0.5 and 1 px give $\sqrt{(0.25+1)/2}\approx0.7906$ px. Averaging the lengths would give 0.75 px, a different quantity. COLMAP's mean point error, RMS across all observations and the maximum residual are not interchangeable.

The next calculation visits every track and checks the export. It also deliberately adds 0.5 to both predicted coordinates. This reproduces a pixel-origin mismatch; it does not retrain the scene.

```python
residuals = []
depths = []
for point in scene['points']:
    for obs in point['observations']:
        view = views[obs['view_id']]
        camera = cameras[view['camera_id']]
        assert camera['model'] == 'SIMPLE_PINHOLE'
        pose = view['world_to_camera']
        q = np.array(pose['R']) @ point['xyz'] + pose['t']
        K = np.array(camera['K'])
        prediction = np.array([K[0, 0], K[1, 1]]) * q[:2] / q[2] + K[:2, 2]
        np.testing.assert_allclose(prediction, obs['reprojection_xy'], atol=1e-8)
        residuals.append(prediction - obs['xy'])
        depths.append(q[2])
residuals = np.array(residuals)
lengths = np.linalg.norm(residuals, axis=1)
print('observations:', len(lengths))
print('RMS px:', np.sqrt(np.mean(lengths ** 2)))
print('median / p90 px:', np.quantile(lengths, [.5, .9]))
print('nonpositive depths:', np.count_nonzero(np.array(depths) <= 0))
print('RMS with a +0.5 px origin error:', np.sqrt(np.mean(np.sum((residuals + .5)**2, axis=1))))
np.testing.assert_allclose(np.sqrt(np.mean(lengths**2)), scene['reprojection']['rms_px'], atol=1e-8)
```

```text
observations: 5337
RMS px: 0.7332277297710753
median / p90 px: [0.31641283 1.11422671]
nonpositive depths: 0
RMS with a +0.5 px origin error: 1.019695686024888
```

## Refinement can lower the median while increasing RMS

In the saved run, the additional bundle adjustment changes RMS from 0.7286 to 0.7332 px. Meanwhile, the median falls from 0.3319 to 0.3164 px and the 90th percentile from 1.1679 to 1.1142 px. This step did not minimize precisely the RMS printed for comparison: it used Soft L1, a smooth robust loss.

Its inputs are residual length $d\geq0$ in pixels and scale $c>0$ in pixels. Here $c=2$ px. The cost of one two-dimensional observation is:

```math
L(d)=c^2\left(\sqrt{1+(d/c)^2}-1\right).
```

Dividing by $c$ removes units. Squaring, adding one and taking the square root leave a dimensionless value. Subtracting one makes $L(0)=0$; multiplying by $c^2$ restores squared pixels.

For $d=1$ px the steps are $d/c=0.5$, square $0.25$, sum $1.25$, root $1.118034$, difference $0.118034$, and finally $4\cdot0.118034=0.472136$ px². Ordinary half-squared error would give $1^2/2=0.5$ px². At $d=10$ px, Soft L1 gives $4(\sqrt{26}-1)=16.3961$ px² instead of 50 px². A large residual remains costly but dominates less strongly.

The slope is $d/\sqrt{1+(d/c)^2}$. The chain rule gives it directly: for $b=\sqrt a$, the derivative is $1/(2b)$ because $b^2=a$ implies $2b\,db/da=1$. Multiplying $c^2$, $1/(2\sqrt{1+(d/c)^2})$ and $2d/c^2$ cancels to the stated slope. With $d=10$, $c=2$, it is $10/\sqrt{26}\approx1.9612$, while half-squared error has slope 10. The outlier therefore pushes refinement less strongly. This explains why median and RMS can move in opposite directions; it does not by itself establish shape accuracy.

```python
c = 2.
for d in (0., 1., 10.):
    relative = d / c
    square = relative**2
    root = np.sqrt(1 + square)
    cost = c**2 * (root - 1)
    slope = d / root
    print('d:', d, 'd/c:', relative, 'square:', square, 'root:', root,
          'Soft L1:', cost, 'half square:', .5*d*d, 'slope:', slope)
```

```text
d: 0.0 d/c: 0.0 square: 0.0 root: 1.0 Soft L1: 0.0 half square: 0.0 slope: 0.0
d: 1.0 d/c: 0.5 square: 0.25 root: 1.118033988749895 Soft L1: 0.4721359549995796 half square: 0.5 slope: 0.8944271909999159
d: 10.0 d/c: 5.0 square: 25.0 root: 5.0990195135927845 Soft L1: 16.396078054371138 half square: 50.0 slope: 1.9611613513818404
```

## The separate image must not quietly improve the cloud

`DSC_4040.jpg` did not participate in training geometry. Comparing a prediction with its measurements still requires that camera's pose. A separate PnP problem estimates it against the already fixed cloud.

The image's correspondences are split beforehand by a deterministic hash of the image name and rounded pixel coordinates. Multiple descriptions of one location are merged before the split. Approximately three quarters of the locations estimate the pose; the others evaluate it. The evaluation quarter changes neither pose nor intrinsics nor points. All reserved candidates are scored, including incorrect associations: large errors cannot quietly disappear from the evaluation.

In the saved result, 213 features estimate the pose and 54 others evaluate it. For 51 of the 54, error is at most 4 px; the median is 0.3559 px. However, three poor associations raise RMS to 91.5045 px, with a largest residual of 575.54 px. The distribution, the fraction of consistent observations and the photographs therefore belong together. A median alone would hide the problem; RMS alone would hide how many new details agree.

This checks new measurements at a separately estimated pose; it is not an independent measurement of the true camera trajectory. Pose error can depend on cloud error. Physical accuracy would require external marks or another measurement system. This image's RGB will remain held out during later Gaussian training.

```python
for evaluation in report['evaluation']:
    print('image:', evaluation['name'], 'status:', evaluation['status'])
    print('pose observations / scored observations:', evaluation.get('pose_fit_count'), evaluation.get('score_count'))
    print('split:', evaluation.get('split_rule'))
    print('score:', evaluation.get('score'))
training_names = {view['name'] for view in scene['views']}
assert 'DSC_4040.jpg' not in training_names
assert all(obs['view_id'] in views for point in scene['points'] for obs in point['observations'])
```

```text
image: DSC_4040.jpg status: evaluated
pose observations / scored observations: 213 54
split: One descriptor association per rounded integer pixel location; SHA256(name:x:y) first 32 bits modulo 4; zero is scoring
score: {'count': 54, 'rms_px': 91.50448793745615, 'median_px': 0.3559171592967075, 'p90_px': 1.3685054774370309, 'within_threshold_fraction': 0.9444444444444444, 'threshold_px': 4.0, 'positive_depth_fraction': 1.0}
```

## Why the shortened series fails

When images are removed, the gap between viewpoints matters more than the file count alone. A control run keeps eight widely separated views of the same scene. The images are sharp, but too few stable features remain shared between neighboring views for complete reconstruction. `config-sparse.json` reproduces this experiment; its result is stored separately.

Several diagnostic situations need different next checks:

| Observation | Next evidence to inspect |
|---|---|
| One image has very few features | Resolution, blur, blank surfaces and its individual SIFT count |
| Many features but few verified pairs | Repeated texture, highlights, excessive viewpoint changes or a changing scene |
| The pair graph splits into components | No reliable bridge connects the groups; extra intermediate views help more than repeating the same run |
| A connected graph still leaves cameras unregistered | Parallax, the initial pair, PnP support and camera model; connectivity alone is insufficient |
| Small error but only half the images reconstructed | The model is partial. Its mean residual describes only included observations |
| Export introduces a similar shift in every point | Pixel origin, crop, frame size, principal point and pose-transform direction |

Raising the geometric error threshold without control can register cameras together with false matches. The report looks more complete while shape gets worse. Registered-image fraction, error distribution, track lengths and new measurements are checked together.

```python
diagnostic = read_json(DATA / 'report-sparse.json')
for key in ('status', 'registered_images', 'reconstruction_images', 'points', 'reprojection', 'unregistered', 'warnings'):
    print(key, ':', diagnostic[key])
track_lengths = np.array([len(p['observations']) for p in scene['points']])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].hist(track_lengths, bins=np.arange(1.5, track_lengths.max() + 1.5), color='#425cd6')
axes[0].set(xlabel='observations per point', ylabel='points')
axes[1].hist(lengths, bins=35, color='#d77a49')
axes[1].set(xlabel='reprojection error [px]', ylabel='observations')
fig.tight_layout()
plt.show()
```

```text
status : partial
registered_images : 4
reconstruction_images : 8
points : 173
reprojection : {'count': 519, 'rms_px': 0.6731031068275042, 'median_px': 0.22959336558503093, 'p90_px': 1.180720691916341}
unregistered : ['DSC_4034.jpg', 'DSC_4037.jpg', 'DSC_4061.jpg', 'DSC_4076.jpg']
warnings : ['Some photographs are unregistered; inspect their feature counts and verified connections']
```

![Figure 3](../../assets/sfm6/en/figure-03.png)

## What passes to the next stage

`scene.json`, version `gs-course-sfm-v1`, links cameras, points, colors and tracks. Intrinsics refer to the recorded image dimensions. Camera axes point right, down and forward; $R,t$ transform world to camera. The camera's world-space center is $C=-R^Tt$, not simply $-t$.

`sparse/0/` stores the COLMAP model. `undistorted/` contains rectified images and their matching cameras. For distorted inputs, that camera can have different frame dimensions or a different principal point: training receives a consistent image–parameter pair, not a mixture of two processing stages.

Monocular photographs did not establish the sculpture's physical size. Scaling the entire scene and camera translations by the same number preserves projections. A known-length marker would provide a conversion from arbitrary units to meters. This dataset has no such marker, so its units remain arbitrary.

The handoff to Gaussian training contains geometry, not a finished surface. Points occupy locations with stable image features; smooth areas and some highlights can be missing. The next stage constructs an image from volumetric splats and explains why having a cloud does not yet guarantee a good novel view.

## One more scale check

The scene grows by a factor of three. Do its pixels change when both point coordinates and every camera translation are multiplied by three? What happens when only the points change?

<details>
<summary>Worked answer</summary>

With a common scale, the camera receives $X'_c=R(3X_w)+3t=3X_c$. The factor three cancels in $x'_c/z'_c$. Focal length and principal point stay unchanged, so all pixels are preserved. Scaling points alone gives $R(3X_w)+t$, without a common factor: the camera now occupies a different location relative to the object. A short calculation checks both cases on a real track.

</details>

```python
point = scene['points'][0]
obs = point['observations'][0]
view = views[obs['view_id']]
camera = cameras[view['camera_id']]
R = np.array(view['world_to_camera']['R'])
t = np.array(view['world_to_camera']['t'])
X = np.array(point['xyz'])
K = np.array(camera['K'])
def pixel_from_camera(q):
    return np.array([K[0, 0], K[1, 1]]) * q[:2] / q[2] + K[:2, 2]
baseline = pixel_from_camera(R @ X + t)
joint_scale = pixel_from_camera(R @ (3 * X) + 3 * t)
points_only = pixel_from_camera(R @ (3 * X) + t)
print('joint scaling difference [px]:', np.linalg.norm(joint_scale - baseline))
print('points-only scaling difference [px]:', np.linalg.norm(points_only - baseline))
np.testing.assert_allclose(joint_scale, baseline, atol=1e-9)
```

```text
joint scaling difference [px]: 2.842170943040401e-14
points-only scaling difference [px]: 301.9475101390662
```

Implementation references: [COLMAP tutorial](https://colmap.github.io/tutorial.html), [camera and track format](https://colmap.github.io/format.html), [PyCOLMAP](https://github.com/colmap/pycolmap).
