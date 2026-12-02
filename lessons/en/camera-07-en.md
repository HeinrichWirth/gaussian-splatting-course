[Jupyter notebook](../../notebooks/en/camera-07.ipynb)


# C07. A capture that can be explained

```python
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

root = Path.cwd()
while not (root / "camera_math.py").exists() and root != root.parent:
    root = root.parent
sys.path.insert(0, str(root))
from camera_math import (sensor_signal, sample_sensor, exposure_ratio,
                         linear_to_srgb, srgb_to_linear, white_balance)

```

A patch appears in a frame, but its cause is still unknown. It might belong to the object, or come from motion blur, defocus, noise or a clipped highlight. The next photograph becomes useful when it tests a specific explanation.

The first six experiments provide separate controls. A shorter exposure tests motion. Changing focus distance tests the sharp plane. Repeating a stationary frame reveals which fine speckles vary randomly. Redeveloping the same RAW tests processing while retaining the original exposure.

## A controlled series first

The planned mug project suits a stationary matte object with a nonrepeating pattern, stable light and visible details at different distances. Plain white surfaces, reflections and repeating stripes will make later matching harder. A handle adds a hole and occlusion; the background reveals changes in depth of field.

The camera is fixed for settings experiments. A reference frame records position, lens, focal length, focus distance, aperture, exposure time, ISO, white balance and processing mode. Some fields may be unknown; an unknown remains `null` instead of becoming an invented number.

An exposure-time series changes time while retaining position, light, focus and aperture. ISO stays fixed when collected light is being compared. In a separate equal-brightness series, ISO may compensate for exposure time, but the record then explicitly changes two parameters. Mixing these experiments makes “ISO caused the noise” an untestable conclusion.

An aperture series can answer two questions. Fixed exposure time and ISO reveal both aperture area and sharpness. Compensating with exposure time studies sharpness at similar brightness. These series receive different names. Automatic exposure can silently mix their conditions.

```python
baseline = {"exposure_s": .01, "f_number": 4., "iso": 100}
apertures = [4., 8., 16.]
for aperture in apertures:
    compensated_time = baseline["exposure_s"] * (aperture / baseline["f_number"]) ** 2
    print(aperture, compensated_time,
          exposure_ratio(compensated_time, aperture, .01, 4.))
```

```text
4.0 0.01 1.0
8.0 0.04 1.0
16.0 0.16 1.0
```

## A new scene: which experiment separates the causes

The interactive experiment changes motion speed, exposure time, focus, electron count and gain. Numbers beneath the image connect observation with the model: blur length, defocus diameter, signal-to-noise ratio and exceeding the output range. Presets change different causes. Controls allow one condition to test an explanation, then two defects to be combined.

The plan file saves selected conditions and labels them as planned. It does not present simulated parameters as measured settings of a real photograph. The real record below uses only information published by its source.

| Observation | Test | Evidence supporting the explanation | Possible complications |
|---|---|---|---|
| Directional trails along edges | Same speed, shorter exposure | Trail length falls approximately in proportion to time | Camera shake, acceleration |
| Sharp near edge, soft far edge | Shift focus with fixed exposure | The sharp region moves through depth | Surface tilt, aberrations |
| Fine speckles in shadows | Repeat a stationary exposure | The fluctuation pattern changes | Texture, JPEG, fixed-pattern noise |
| Uniform white patch | Less light in a new exposure | Differences return if saturation caused the loss | A genuinely featureless white surface |
| Color changes across views | Consistent development and fixed WB | Some differences disappear | Directional reflection, changing light |

The table proposes a test rather than a diagnosis from a single image. Separating randomness from repeatable structure matters particularly here.

```python
from camera_math import motion_blur, defocus_circle
cases = [(.01, 100, 2., 100), (.01, 400, 2., 100), (.01, 100, 1., 100), (.01, 100, 2., 25)]
for seconds, speed, focus, electrons in cases:
    blur = motion_blur(speed, seconds)
    circle = defocus_circle(50, 4, focus, 2, 6)["diameter_px"]
    snr = sensor_signal(electrons, read_noise_e=3)["snr"]
    print(round(blur, 3), round(circle, 3), round(snr, 3))
```

```text
1.0 0.0 9.578
4.0 0.0 9.578
1.0 54.825 9.578
1.0 0.0 4.287
```

## What is actually known about two photographs

The open NIND series records one view at ISO 200 and 1.4 seconds, and another at ISO 6400 and 0.04 seconds. Both records give f/11 and 52.7 mm. The ISO ratio is $6400/200=32$; the exposure-time ratio is $1.4/0.04=35$. Under unchanged lighting, the second frame receives about 35 times less exposure, while approximately 32 times greater gain compensates for output brightness.

Relative time multiplied by relative gain is $(0.04/1.4)\cdot32\approx0.914286$. Even the simple model does not predict exactly equal brightness. Development and resizing also affect the JPEGs. These files illustrate a practical tradeoff; they do not measure intrinsic sensor noise or isolate an ISO-only change.

The series records accompany the photographs. The code reads their manifest, locates the two images, checks dimensions and calculates a content fingerprint. SHA-256 is a long string that changes when the bytes change; here it helps detect accidental file substitution. It is not an optical property.

```python
import hashlib, json
from PIL import Image
data_root = root / "data" / "camera-examples"
manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
selected = [a for a in manifest["assets"] if a["id"] in ["noise-iso200", "noise-iso6400"]]
for asset in selected:
    path = data_root / asset["path"]
    with Image.open(path) as image:
        assert list(image.size) == asset["dimensions_px"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]
    print(asset["id"], asset["dimensions_px"], asset["settings"])
print("relative exposure x gain:", (.04 / 1.4) * (6400 / 200))
```

```text
noise-iso200 [1920, 1282] {'iso': 200, 'exposure_s': 1.4, 'f_number': 11, 'focal_length_mm': 52.7, 'camera': 'Fujifilm X-T1', 'evidence': 'source EXIF displayed on Commons; developed JPEG'}
noise-iso6400 [1920, 1282] {'iso': 6400, 'exposure_s': 0.04, 'f_number': 11, 'focal_length_mm': 52.7, 'camera': 'Fujifilm X-T1', 'evidence': 'source EXIF displayed on Commons; developed JPEG'}
relative exposure x gain: 0.9142857142857144
```

## A record that opens again

A filename links an image to its measurements. Field names carry units: `exposure_s` means seconds and `focal_length_mm` means millimeters. The f-number and ISO are dimensionless in these calculations. Capture time, orientation, crop, resizing and color conversion are recorded separately when known.

The small record package below points to existing images. It neither copies their JPEGs nor creates a new capture. A format version lets the next program check how fields are interpreted. License and author links travel with the data.

The record is saved in a separate temporary directory, reopened, and compared with the original values. This tests the transition “object in one program → JSON text → object in another program.” A real project retains such a directory as part of its data.

```python
import tempfile
record = {"format": "gs-course-capture-record-v1", "purpose": "camera-reference-comparison",
          "images_relative_to": "data/camera-examples", "frames": selected,
          "sources": {a["source_id"]: manifest["sources"][a["source_id"]] for a in selected}}
with tempfile.TemporaryDirectory() as folder:
    destination = Path(folder) / "capture-record.json"
    destination.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    restored = json.loads(destination.read_text(encoding="utf-8"))
    assert restored == record
    print(restored["format"], len(restored["frames"]))
```

```text
gs-course-capture-record-v1 2
```

## From a controlled photograph to a walk around the object

Reconstruction will need a separate series. The object and lighting remain fixed while the camera moves around them. Neighboring frames share distinctive details. A second orbit at another height exposes surfaces hidden on the first. The handle opening and mug's upper surface receive several views. Zoom, automatic phone-lens switching and digital stabilization can change geometry; such changes are recorded or excluded by the selected mode.

Fixed focus helps while the required distance range remains sufficiently sharp. Locking an incorrect focus setting will damage the whole series. Aperture follows a comparison of near and far details, exposure time follows a motion check, and ISO follows an assessment of signal and highlights. There is no universal set of correct settings.

A calibration target and scale marker receive separate photographs and records. A marker of known length connects later geometry to meters. Neither camera poses nor 3D points have yet been recovered from these photographs; subsequent sections handle that work.

The `camera-examples` package contains independent reference series. Its images cannot form one reconstructed point cloud. The mug series still needs to be captured, or replaced with a documented suitable open dataset, before the complete reconstruction project.

## A check with another subject

A thin moving detail passes behind a matte object. Its trail is longer at 1/25 second than at 1/100 second, while a dark patch in the second image looks noisier. With exposure shortened fourfold, which two measurements help test the explanation?

<details>
<summary>Reasoning</summary>

At constant speed, trail lengths should differ by about four. An 8-pixel trail predicts 2 pixels for the shorter exposure. Separately, actual exposure time, aperture, ISO and lighting are compared. With other conditions fixed, expected electron count falls fourfold, and photon-limited SNR falls approximately twofold when read noise is negligible. If the camera also increased ISO, brightness may be retained but the missing light observations do not return. A stationary detail at the same depth tests focus and helps separate overall defocus from motion.

</details>

[Photo provenance and comparison limits](../../data/camera-examples/README.md) accompany the examples. The following geometry section will connect a known point position with a pixel, then address unknown camera parameters.
