[Jupyter notebook](../../notebooks/en/camera-02.ipynb)


# C02. What fits inside the frame

[Course programme](../../CURRICULUM.md)

The mug stays on the table and the camera stays on its tripod. After a zoom change, the handle looks larger and the table edges disappear. The objects have not moved. What changed is the part of the scene that fits on the sensor.

Three actions are easy to confuse: changing focal length, cropping the file and moving closer. All three can make the mug fill more of the frame. Background relationships and the number of original measurements behave differently, though. A simple diagram separates those actions first.

```python
%matplotlib inline
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from IPython.display import display
from pathlib import Path
from PIL import Image
course = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "camera_math.py").is_file())
```

## One center, two frame edges

The model camera looks forward. Rays run from its center to the left and right sensor edges. Their extensions bound the visible part of a plane in front of the camera. For a readable diagram, the image plane is placed in front of the center; a real sensor sits behind the lens, where the optical image is inverted. Moving the plane forward changes coordinate signs but preserves field width.

Initially, sensor width is fixed at $36$ mm and plane distance at $3$ m. Only focal length changes. The top view shows rays converging or spreading. The frame view shows the same objects occupying different fractions of the image. The file grid remains unchanged.

Focal length is a property of an optical system. For a thin converging lens, distant parallel rays meet at a distance $f$ behind it. This is neither the distance to the mug nor the length of the lens barrel. In our central-projection model, $f$ controls image scale. Close focusing can change the scale of a real lens; C03 returns to that distinction.

```python
def field_picture(focal_mm=50.0, sensor_mm=36.0, distance_m=3.0, pixels=600):
    field_m = distance_m * sensor_mm / focal_mm
    objects = [(-.70, .24, '#5470c6'), (.0, .30, '#dd9955'), (.65, .22, '#73a484')]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot([0, distance_m], [0, -field_m/2], color='#5470c6')
    ax[0].plot([0, distance_m], [0, field_m/2], color='#5470c6')
    ax[0].plot([distance_m, distance_m], [-1.5, 1.5], color='.7')
    for x, width, color in objects:
        ax[0].plot([distance_m]*2, [x-width/2, x+width/2], lw=7, color=color)
        u = pixels * (.5 + x/field_m)
        w = pixels * width / field_m
        ax[1].add_patch(Rectangle((u-w/2, .2), w, .6, color=color))
    ax[0].scatter([0], [0], color='black')
    ax[0].set(xlim=(-.1, 4), ylim=(-1.7, 1.7), xlabel='distance, m', ylabel='sideways, m', title='Top view')
    ax[1].set(xlim=(0, pixels), ylim=(0, 1), xlabel='image column', title=f'f = {focal_mm:g} mm; field = {field_m:.2f} m')
    ax[1].set_yticks([])
    fig.tight_layout()
    return fig
fig = field_picture()
display(fig); plt.close(fig)
```

![Figure 1](../../assets/camera2/en/figure-01.png)

## A real zoom changes coverage

Patche99z's montage contains five real photographs. The labels 24, 28, 35, 50 and 72 mm are **35 mm-frame equivalents**, not measured physical focal lengths. At the longer setting, one part of the building occupies more of the frame while the surrounding coverage narrows.

The source does not document a fixed camera position and orientation. These photographs therefore illustrate coverage changes but cannot quantitatively prove unchanged perspective or supply physical focal lengths for a sensor calculation. The controlled model changes exactly one number; some conditions of this capture remain unknown.

The author released the montage into the public domain. [Source and usage terms](../../data/camera-examples/README.md).

```python
photo_files = ['focal-length-24-72.jpg']
photo_titles = ['24 / 28 / 35 / 50 / 72 mm equivalent']
fig, axes = plt.subplots(1, len(photo_files), figsize=(11, 2.8))
axes = np.atleast_1d(axes)
for axis, name, title in zip(axes, photo_files, photo_titles):
    with Image.open(course / 'data' / 'camera-examples' / 'images' / name) as picture:
        axis.imshow(picture.convert('RGB'))
    axis.set_title(title); axis.axis('off')
fig.tight_layout(); display(fig); plt.close(fig)
```

![Figure 2](../../assets/camera2/en/figure-02.png)

## Scene width from two similar triangles

Let $S$ be sensor width, $f$ focal length, $Z$ the distance to a front-facing plane, and $B$ the visible width of that plane. All four quantities are positive lengths. Here $Z$ means depth in front of the camera. First, everything uses millimeters: $3$ m $=3000$ mm.

The small and large triangles share the angle at the camera. Their crosswise dimensions therefore grow by the same factor as their lengths along the axis. The small triangle has half-width $S/2$ and length $f$. The large one has half-width $B/2$ and length $Z$:

```math
\frac{B/2}{Z}=\frac{S/2}{f}.
```

Dividing width by length gives a ratio without units. Multiplication of both sides by $2$ removes the halves. Multiplication by $Z$ then gives:

```math
\begin{aligned}
B/Z &= S/f,\\
B &= Z\cdot S/f,\\
B &= 3000\cdot36/50,\\
B &= 108000/50=2160\text{ mm}=2.16\text{ m}.
\end{aligned}
```

With $f=100$ mm, the result is $3000\cdot36/100=1080$ mm. Doubling focal length halves field width. With $f=50$ mm and a $24$ mm-wide sensor, the result is $1440$ mm. This narrows the field by another route: the lens stays the same but the available sensing area is smaller.

The formula describes a plane perpendicular to the viewing direction and a central projection without lens distortion. It does not promise the same width on a tilted wall or model the full construction of a real lens.

```python
def field_width_mm(distance_mm, sensor_mm, focal_mm):
    if min(distance_mm, sensor_mm, focal_mm) <= 0:
        raise ValueError("lengths must be positive")
    return distance_mm * sensor_mm / focal_mm
for sensor, focal in [(36, 50), (36, 100), (24, 50)]:
    print(sensor, focal, "->", field_width_mm(3000, sensor, focal), "mm")
```

```text
36 50 -> 2160.0 mm
36 100 -> 1080.0 mm
24 50 -> 1440.0 mm
```

## Field angle without a mysterious function

The width $2.16$ m depends on the plane's distance. The angle between the outer rays does not. A complete turn is $360$ degrees, half a turn is $180$, and a right angle is $90$. We call the field angle $\theta$; the Greek letter “theta” simply holds that number.

Half of the symmetric field forms a right triangle. Its crosswise side is $S/2=18$ mm and its lengthwise side is $f=50$ mm. Their ratio is $18/50=0.36$. In a right triangle, the opposite-to-adjacent side ratio is called the tangent of the angle: $\tan(\theta/2)=0.36$. This names the operation “find the side ratio from the angle.”

We need the inverse operation: find the angle from the ratio $0.36$. It is called arctangent and written $\arctan$. It is **not** one divided by tangent. A calculator finds the angle whose side ratio is $0.36$: about $19.7989$ degrees. The full angle is twice that:

```math
\begin{aligned}
\theta &= 2\arctan\left(\frac{S}{2f}\right),\\
\frac{S}{2f} &= \frac{36}{2\cdot50}=0.36,\\
\theta &\approx2\cdot19.7989=39.5978^\circ.
\end{aligned}
```

Python's `atan` returns radians. One radian is the angle whose arc length on a circle equals its radius. A full circumference is about $6.283185$ radii long, or $2\pi$; the number $\pi\approx3.141593$ is half that ratio. A full turn is therefore both $2\pi$ radians and $360$ degrees. Conversion multiplies radians by $180/\pi$. The code's `degrees` operation does exactly that.

For positive $S$ and $f$, this model gives an angle between $0$ and $180$ degrees. Near the extreme wide-angle end it becomes a poorer description of an ordinary lens: real optics add distortion, field limits and other effects. The geometry section will develop ray coordinates in more detail.

```python
ratio = 36 / (2 * 50)
half_radians = math.atan(ratio)
half_degrees = half_radians * 180 / math.pi
print("side ratio:", ratio)
print("half angle, radians:", half_radians)
print("half angle, degrees:", half_degrees)
print("full angle, degrees:", 2 * math.degrees(half_radians))
print("ratio recovered:", math.tan(half_radians))
```

```text
side ratio: 0.36
half angle, radians: 0.34555558058171215
half angle, degrees: 19.798876354524932
full angle, degrees: 39.597752709049864
ratio recovered: 0.36000000000000004
```

## Crop, resolution and equivalent focal length

A $36$ mm-wide sensor records $6000$ columns. Its pitch is $36/6000=0.006$ mm. The central $4000$ columns span $4000\cdot0.006=24$ mm. This is a crop: outside measurements are discarded and no new ones appear in the middle.

A factor $k=36/24=1.5$ conveniently compares it with the full frame. If the original lens was $50$ mm, the crop's angle matches a $50\cdot1.5=75$ mm lens on a $36$ mm-wide area. The value $75$ mm is the equivalent focal length for this comparison. The lens itself has not become a $75$ mm lens.

If the entire original image is instead reduced from $6000$ to $4000$ columns, the field stays the same. Each new cell combines part of the old measurements. These two files have the same width in pixels but show different parts of the scene.

A familiar marker of width $w=0.3$ m on a plane with field width $B=2.16$ m occupies a fraction $w/B=0.3/2.16\approx0.138889$ of the frame. In a $6000$-column file this is $6000\cdot0.138889\approx833.33$ pixel intervals. A fractional result is valid: an object edge need not coincide with a cell boundary. The reduced full image gives about $555.56$ intervals. A central crop retains the original $833.33$, provided the whole object stays inside.

```python
original_columns = 6000
cropped_columns = 4000
sensor_mm = 36
pitch_mm = sensor_mm / original_columns
crop_width_mm = cropped_columns * pitch_mm
crop_factor = sensor_mm / crop_width_mm
object_fraction = .3 / 2.16
print("crop width:", crop_width_mm, "mm; crop factor:", crop_factor)
print("equivalent focal:", 50 * crop_factor, "mm")
print("original object intervals:", original_columns * object_fraction)
print("resized full-frame intervals:", cropped_columns * object_fraction)
print("cropped original intervals:", original_columns * object_fraction)
```

```text
crop width: 24.0 mm; crop factor: 1.5
equivalent focal: 75.0 mm
original object intervals: 833.3333333333333
resized full-frame intervals: 555.5555555555554
cropped original intervals: 833.3333333333333
```

## Why a step forward changes the background

Two objects have equal widths. One is $2$ m from the camera, the other $4$ m. In central projection, image size is proportional to object width multiplied by $f/Z$. With equal physical widths, the near-to-far image-size ratio is $4/2=2$.

Changing $f$ from $50$ to $100$ mm doubles both image sizes. Their ratio stays at $2$. Moving the camera one meter forward leaves distances of $1$ and $3$ m instead. The ratio becomes $3/1=3$. The front object has grown relative to the rear one. That is a perspective change.

After moving, focal length can be halved to preserve the front object's size. That cannot turn the ratio $3$ back into $2$. Zooming and moving closer are therefore not interchangeable in reconstruction capture. Moving the camera provides new observation geometry and can reveal previously hidden surfaces.

```python
def apparent_width(object_width_m, distance_m, focal_mm):
    return focal_mm * object_width_m / distance_m
for label, distances, focal in [
    ('initial', (2, 4), 50), ('zoom only', (2, 4), 100),
    ('move + reframe', (1, 3), 25)]:
    widths = [apparent_width(.2, d, focal) for d in distances]
    print(label, "image widths in mm:", widths, "ratio:", widths[0]/widths[1])
```

```text
initial image widths in mm: [5.0, 2.5] ratio: 2.0
zoom only image widths in mm: [10.0, 5.0] ratio: 2.0
move + reframe image widths in mm: [5.0, 1.6666666666666667] ratio: 3.0
```

## A check on another scene

A camera with a $24$ mm-wide sensor faces a flat pattern from $2$ m away. The whole $1$ m-wide pattern needs to fit. Would $35$ mm work? What changes if the complete file is reduced by a factor of two?

<details>
<summary>Worked answer</summary>

The field is $B=2000\cdot24/35\approx1371.43$ mm, or $1.371$ m. A $1000$ mm-wide pattern fits when centered and front-facing. Its frame fraction is $1000/1371.43\approx0.7292$. Halving the complete file preserves that fraction while halving the number of pixel intervals across the pattern. At $50$ mm, field width would be $960$ mm and the entire pattern would not fit.

</details>

Real framing can differ from the diagram because of distortion correction, stabilization crop, video mode and scale changes during focusing. A capture therefore retains lens settings, actual resolution and crop information. Camera reconstruction will later test those numbers against measurements.

[Edmund Optics: focal length and field of view](https://www.edmundoptics.com/knowledge-center/application-notes/imaging/understanding-focal-length-and-field-of-view/) describes the angle–focal-length–sensor-size relationship and the approximate nature of field calculations.
