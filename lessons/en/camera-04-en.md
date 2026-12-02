[Jupyter notebook](../../notebooks/en/camera-04.ipynb)


# C04. A single frame has a duration

[Course programme](../../CURRICULUM.md)

A sharp vertical marker moves to the right. In one photograph it spreads into a light stripe. In another it stays narrow but leans sideways. Both frames may have the same frame rate. Their defects have different causes: one sensor region gathers light for a duration, while different rows may begin that duration at different times.

Three quantities need separating: exposure time, the interval between frames and the readout sweep across the image. One word, “speed,” hides too much here.

```python
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
from pathlib import Path
from PIL import Image
course = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "camera_math.py").is_file())
```

## One moving stroke, two times

An ideal vertical stroke moves horizontally at constant speed. Focus is exact and noise is disabled. With zero sweep time, every row observes the same interval. A long exposure spreads the stroke sideways without tilting it.

With a nonzero sweep, lower rows start observing later than upper rows. The stroke moves before their turn arrives. Its center now leans even at a very short exposure. The figure compares simultaneous row exposure with staggered row exposure. Light is averaged over many moments within each exposure; this is a motion model, not a photograph of a fan or a real sensor.

```python
def moving_bar(exposure_s=.01, readout_s=.02, speed_px_s=600., height=96, width=240):
    x = np.arange(width)[None, :] + .5
    row_start = (np.arange(height) / max(height-1, 1) * readout_s)[:, None]
    image = np.zeros((height, width))
    times = (np.arange(160) + .5) / 160 * exposure_s
    for offset in times:
        center = 80 + speed_px_s * (row_start + offset)
        image += (np.abs(x-center) <= 4).astype(float)
    return image / len(times)
def shutter_picture(exposure_s=.01, readout_s=.02, speed_px_s=600.):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    for axis, readout, title in zip(ax, [0, readout_s], ['All rows together', 'Rows start at different times']):
        axis.imshow(moving_bar(exposure_s, readout, speed_px_s), cmap='gray', vmin=0, vmax=1, aspect='auto')
        axis.set(title=title, xlabel='column', ylabel='row')
        axis.set_xlim(60, 125)
    fig.suptitle(f'exposure {exposure_s*1000:g} ms; readout span {readout_s*1000:g} ms; speed {speed_px_s:g} px/s')
    fig.tight_layout()
    return fig
fig = shutter_picture()
display(fig); plt.close(fig)
```

![Figure 1](../../assets/camera4/en/figure-01.png)

## Two real fan exposures

These frames come from a series by Urban Versis 32. The short exposure shows the blade boundary more clearly. During the long exposure, light from several blade positions combines into a spread-out trail. Exposure labels follow the author's description. Rotation speed, ISO, aperture and illumination are unknown, so these photographs do not yield absolute speed or a brightness law. Color steps in the source GIF come from its palette and should not be described as sensor noise.

Decoded frames were saved as PNG without changing RGB values. The images use CC BY-SA 4.0; attribution and the original link are retained in the [dataset description](../../data/camera-examples/README.md).

```python
photo_files = ['shutter-fan-03.png', 'shutter-fan-08.png']
photo_titles = ['1/100 s = 10 ms', '1/4000 s = 0.25 ms']
fig, axes = plt.subplots(1, len(photo_files), figsize=(11, 4))
axes = np.atleast_1d(axes)
for axis, name, title in zip(axes, photo_files, photo_titles):
    with Image.open(course / 'data' / 'camera-examples' / 'images' / name) as picture:
        axis.imshow(picture.convert('RGB'))
    axis.set_title(title); axis.axis('off')
fig.tight_layout(); display(fig); plt.close(fig)
```

![Figure 2](../../assets/camera4/en/figure-02.png)

## Exposure time is a light-gathering duration

Call exposure time $t_e$. The subscript `e` recalls “exposure” and separates it from other times. Its unit is the second and its value is positive. The notation $1/100$ s means one hundredth of a second: $1\div100=0.01$ s. There are $1000$ milliseconds in a second, so $0.01\cdot1000=10$ ms. The notation $1/1000$ s means $1$ ms: a larger denominator gives a shorter duration.

For constant illumination, doubling time approximately doubles collected charge before saturation. For motion, it also doubles the traveled path. Let $x_0$ be the starting position and $v$ the horizontal velocity. Position after time $t$ is:

```math
x(t)=x_0+vt.
```

Here $x$ and $x_0$ are in pixel intervals, $v$ in pixel intervals per second, and $t$ in seconds. The product $vt$ therefore has units of pixel intervals again. The parentheses in $x(t)$ mean “position at time $t$,” not multiplication. Positive $v$ moves right; negative $v$ moves left.

With $x_0=80$ and $v=600$, after $t=0.01$ s the result is $80+600\cdot0.01=86$. The center travels $6$ intervals during exposure. The stroke itself has a nonzero width, so its full light trace is wider than those six intervals.

```python
x0, speed = 80., 600.
for exposure in [1/100, 1/1000]:
    endpoint = x0 + speed * exposure
    trail = abs(speed) * exposure
    print(f"{exposure:.4f} s = {1000*exposure:.1f} ms: center {x0:.1f} -> {endpoint:.1f}, path {trail:.1f} px")
```

```text
0.0100 s = 10.0 ms: center 80.0 -> 86.0, path 6.0 px
0.0010 s = 1.0 ms: center 80.0 -> 80.6, path 0.6 px
```

## From a path to motion blur

A moving point has no single fixed sensor address. During the first part of the exposure it illuminates one region; during the next, a neighboring region. The recording adds those contributions. The code divides the interval into $160$ equal parts, takes an image at each midpoint, and adds them with equal weight $1/160$. This is numerical averaging over time. Increasing the number of parts refines the model; it does not lengthen exposure.

Experiment images are normalized by exposure duration to keep brightness comparable and isolate blur shape. A real sensor accumulates charge. Without light or gain compensation, a shorter exposure gathers less charge; C05 examines that separately. Our normalized stroke's brightness is therefore not evidence about ISO behavior.

At constant speed, path length is:

```math
b=|v|t_e.
```

$b$ is a nonnegative length in pixel intervals; absolute value $|v|$ removes direction. With an allowed path $b_{\max}=1$ interval and speed $600$, exposure must satisfy $t_e\le1/600\approx0.001667$ s, or $1.667$ ms. The symbol $\le$ means “less than or equal to.” This limits center motion at the selected scale; it does not guarantee perfect sharpness because object width, focus, diffraction and camera shake still matter.

For changing speed, one constant $v$ is insufficient. A trajectory over time is needed. Uniform motion remains useful as an initial estimate and a testable special case.

```python
speed_px_s = 600.
max_path_px = 1.
limit_s = max_path_px / abs(speed_px_s)
print("maximum exposure:", limit_s, "s =", 1000*limit_s, "ms")
print("path at 1/1000 s:", abs(speed_px_s) / 1000, "px")
print("path at 1/250 s:", abs(speed_px_s) / 250, "px")
```

```text
maximum exposure: 0.0016666666666666668 s = 1.6666666666666667 ms
path at 1/1000 s: 0.6 px
path at 1/250 s: 2.4 px
```

## Frame rate answers another question

Frame rate $F$ is measured in frames per second. With evenly spaced recording, the interval between frame starts is $T=1/F$. At $F=30$, this is $1/30\approx0.033333$ s, or $33.333$ ms. At $60$, it is about $16.667$ ms. Both may use a $1$ ms exposure.

If $v=600$ pixel intervals per second, the center travels $600/30=20$ intervals between frame starts at $30$ fps. During a $1$ ms exposure it travels only $0.6$. Frames are sharp but positions jump noticeably between them. Increasing the rate to $60$ halves between-frame displacement to $10$, while exposure blur at the same duration remains $0.6$.

In an ordinary sequence, a row cannot accumulate one frame indefinitely while independently measuring the next. Supported frame-rate and exposure combinations depend on camera mode. Here we use a simple continuous sequence with exposure no longer than the frame interval. Partial overlap in the readout of consecutive frames does not make their measurements instantaneous.

```python
exposure_s = .001
speed_px_s = 600
for fps in [30, 60]:
    frame_interval = 1 / fps
    print(f"{fps} fps: start interval {frame_interval*1000:.3f} ms, between-frame path {speed_px_s*frame_interval:.1f} px, exposure path {speed_px_s*exposure_s:.1f} px")
```

```text
30 fps: start interval 33.333 ms, between-frame path 20.0 px, exposure path 0.6 px
60 fps: start interval 16.667 ms, between-frame path 10.0 px, exposure path 0.6 px
```

For repeating motion, sparse frames can suggest an incorrect direction or speed. A mark on a rotating disk may make a full turn plus $10$ degrees between frames. Two images can make this look like a rotation of only $10$ degrees. A short exposure sharpens the mark without adding the missing moments. This is the temporal relative of spatial aliasing in C01.

## Rows start at different times

A *global shutter* gives all elements in the frame the same exposure interval. Electronics may transfer their data sequentially afterward; transfer order does not change when the measurement occurred. A *rolling shutter* gives rows shifted exposure intervals. The observation-time shift matters, not just file-reading speed.

Let there be $H=96$ rows with row index $r$ ranging from $0$ to $95$. Let $t_r=0.02$ s be the difference between exposure starts of the first and last rows. This is the **full row sweep**, not exposure duration or file-loading time. Dividing each index by the last index assigns its fraction of the sweep:

```math
t_{\mathrm{start}}(r)=\frac{r}{H-1}t_r.
```

For the first row, $0/95=0$; for the last, $95/95=1$. Intermediate rows receive fractions between zero and one. The formula requires $H>1$; a single-row model has zero shift. The subscript `start` identifies the beginning of the interval. That row ends at $t_{\mathrm{start}}(r)+t_e$. At constant speed, the mean center position equals its position at the interval midpoint:

```math
x_{\mathrm{middle}}(r)=x_0+v\left(t_{\mathrm{start}}(r)+t_e/2\right).
```

At $t_e=0.01$ s, the first row's midpoint is $0.005$ s, giving $80+600\cdot0.005=83$. The last row's midpoint is $0.025$ s, giving $80+600\cdot0.025=95$. Center separation is $95-83=12$ intervals. It equals $vt_r=600\cdot0.02=12$. Each row also has its own exposure path $|v|t_e=6$. Tilt and blur came from different times.

```python
height = 96
readout_s, exposure_s, speed, x0 = .02, .01, 600., 80.
for row in [0, 47, 95]:
    start = row / (height-1) * readout_s
    end = start + exposure_s
    middle = (start+end) / 2
    print(f"row {row:2}: [{start*1000:.3f}, {end*1000:.3f}] ms, center {x0+speed*middle:.3f} px")
print("top-to-bottom center shift:", speed*readout_s, "px")
print("path within each row:", abs(speed)*exposure_s, "px")
```

```text
row  0: [0.000, 10.000] ms, center 83.000 px
row 47: [9.895, 19.895] ms, center 88.937 px
row 95: [20.000, 30.000] ms, center 95.000 px
top-to-bottom center shift: 12.0 px
path within each row: 6.0 px
```

## A shorter exposure leaves the tilt

Reduce exposure from $10$ to $1$ ms, keeping sweep time at $20$ ms and speed unchanged. Each row's path falls from $6$ to $0.6$ intervals. Top-to-bottom center separation stays at $12$. The stroke becomes narrower while remaining tilted.

Reducing sweep time to $0$ instead removes tilt while keeping a $6$-interval path at $10$ ms exposure. A stationary stroke with $v=0$ neither tilts nor blurs because of these times. These are three independent checks of the model.

Real capture can show leaning verticals during panning, bent rotating blades or a partly illuminated frame under a short flash. Geometry depends on motion, row direction and camera mode. Our horizontal-translation model explains straight tilt; it does not predict the shape of every blade. [Basler: electronic shutter types](https://docs.baslerweb.com/electronic-shutter-types) documents the timing intervals of actual modes.

```python
for exposure, readout, speed in [(.01, .02, 600), (.001, .02, 600), (.01, 0, 600), (.01, .02, 0)]:
    print(f"exposure {1000*exposure:g} ms, readout {1000*readout:g} ms, speed {speed:g}: trail {abs(speed)*exposure:g} px, row shift {speed*readout:g} px")
fig = shutter_picture(.001, .02, 600)
display(fig); plt.close(fig)
```

```text
exposure 10 ms, readout 20 ms, speed 600: trail 6 px, row shift 12 px
exposure 1 ms, readout 20 ms, speed 600: trail 0.6 px, row shift 12 px
exposure 10 ms, readout 0 ms, speed 600: trail 6 px, row shift 0 px
exposure 10 ms, readout 20 ms, speed 0: trail 0 px, row shift 0 px
```

![Figure 3](../../assets/camera4/en/figure-03.png)

## Diagnosing another frame

In a new recording, a vertical marker leans by $8$ intervals between its first and last rows. Its known image velocity is $400$ intervals per second. The within-row path is about $2$ intervals after allowing for the marker's own width. Which times fit the uniform model? What changes if frame rate doubles while those times stay fixed?

<details>
<summary>Worked answer</summary>

Row sweep time is $t_r=8/400=0.02$ s, or $20$ ms. Exposure time is $t_e=2/400=0.005$ s, or $5$ ms. They describe different effects. Doubling frame rate reduces the start-to-start interval and between-frame displacement, if the camera supports the combination. With unchanged $t_e$ and $t_r$, within-frame blur and tilt remain unchanged. If velocity is unknown, a single frame supplies the products $vt_r$ and $|v|t_e$, not separate velocity and time values.

</details>

Even for a static scene, camera motion during a frame matters. A tripod, additional light and an appropriate exposure can reduce blur; camera stabilization does not freeze a moving subject. Dynamic reconstruction will also need to align different cameras in time. A sharp frame alone does not prove that every row belongs to the same moment.
