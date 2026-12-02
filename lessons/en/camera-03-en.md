[Jupyter notebook](../../notebooks/en/camera-03.ipynb)


# C03. Why the handle is sharp and the rim is soft

[Course programme](../../CURRICULUM.md)

Two objects stand in front of the camera. Focusing on the nearer one sharpens its lettering while the farther lettering spreads out. Nobody changed the zoom. Focal length and focusing are different settings: the former relates to scale and coverage; the latter selects the subject distance whose light gathers most compactly at the sensor.

Closing the aperture can make both objects look sharper, at the cost of light. An extremely small opening eventually stops helping too. The width of a light bundle explains this tradeoff.

```python
%matplotlib inline
import math
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
from pathlib import Path
from PIL import Image
course = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "camera_math.py").is_file())
```

## A light cone meets the sensor

A point in front of a thin lens produces a converging bundle. The geometric model gives a point where the rays meet. A little before or after that plane, it gives a circle. The sensor occupies one plane, so after focusing at one distance, other distances generally produce nonzero circles.

The ray diagram shows only the region behind the lens. Rays from an on-axis point meet at the orange location. The blue vertical line is the sensor, placed according to the chosen focus distance. Ray separation at that line is the diameter of the geometric circle of confusion. The graph shows the same diameter calculated for different subject distances. The tolerance line marks what we have agreed to call sufficiently small blur.

Focusing changes where the rays meet relative to the sensor. The aperture narrows their starting bundle. In this model, aperture does not move the curve's zero minimum: the selected focus distance stays the same.

```python
def focus_picture(focal_mm=50., focus_m=2., object_m=1.8, f_number=2.):
    def image_distance(u):
        return focal_mm * u / (u - focal_mm)
    focus_mm, object_mm = focus_m * 1000, object_m * 1000
    sensor = image_distance(focus_mm)
    convergence = image_distance(object_mm)
    aperture = focal_mm / f_number
    diameter = aperture * abs(sensor - convergence) / convergence
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    end = max(sensor, convergence) * 1.05
    for h in [-aperture/2, aperture/2]:
        ax[0].plot([0, end], [h, h*(1-end/convergence)], color='#dd9955')
    ax[0].axvline(sensor, color='#5470c6', label='sensor')
    ax[0].scatter([convergence], [0], color='#dd9955', label='rays meet')
    ax[0].set(xlabel='distance behind lens, mm', ylabel='ray height, mm', title=f'blur diameter = {diameter*1000:.2f} um')
    ax[0].legend()
    u = np.linspace(1000, 4000, 600)
    v = image_distance(u)
    blur = aperture * np.abs(sensor-v)/v * 1000
    ax[1].plot(u/1000, blur, color='#5470c6')
    ax[1].axhline(30, color='.5', ls='--', label='30 um tolerance')
    ax[1].scatter([object_m], [diameter*1000], color='#dd9955')
    ax[1].set(xlabel='subject distance, m', ylabel='blur diameter, um', title=f'focus = {focus_m:g} m; f/{f_number:g}')
    ax[1].legend(); fig.tight_layout()
    return fig
fig = focus_picture()
display(fig); plt.close(fig)
```

![Figure 1](../../assets/camera3/en/figure-01.png)

## Real photographs at different apertures

In Koyaanis Qatsi's series, near and far details have different sharpness. The author reports a fixed camera position and unchanged lens. Exact focus setting, exposure time, ISO and distances are not given, however. The series shows visible depth-dependent sharpness; quantitative blur-circle calculation belongs to our separate model. JPEG brightness cannot test the aperture-area ratio here because the other exposure settings are unknown.

The originals are small, so they also cannot support a reliable measurement of the diffraction limit. The author released the images into the public domain. [Sources and original dimensions](../../data/camera-examples/README.md).

```python
photo_files = ['aperture-f2.8.jpg', 'aperture-f4.jpg', 'aperture-f8.jpg', 'aperture-f22.jpg']
photo_titles = ['f/2.8', 'f/4', 'f/8', 'f/22']
fig, axes = plt.subplots(1, len(photo_files), figsize=(11, 4))
axes = np.atleast_1d(axes)
for axis, name, title in zip(axes, photo_files, photo_titles):
    with Image.open(course / 'data' / 'camera-examples' / 'images' / name) as picture:
        axis.imshow(picture.convert('RGB'))
    axis.set_title(title); axis.axis('off')
fig.tight_layout(); display(fig); plt.close(fig)
```

![Figure 2](../../assets/camera3/en/figure-02.png)

## Where the thin-lens equation comes from

Let $u$ be subject-to-lens distance, $v$ lens-to-sharp-image distance, and $f$ focal length. All three use millimeters. We consider a converging lens and a real image: $u>f>0$, so $v>0$. This is a model of rays near the optical axis; a real compound lens is replaced by one plane.

Two rays leave the top of an object of height $h$. The first passes through the thin lens's center without changing direction. Its small and large triangles are similar, giving an image-height magnitude $h'$ related by $h'/h=v/u$. The prime on $h'$ labels another quantity, not a derivative. The image is inverted, but both heights here are positive magnitudes.

Before reaching the lens, the second ray is parallel to the axis at height $h$. After the lens it passes through the axis at distance $f$. It drops by $h$ before this point, then travels a further $v-f$ and drops by $h'$. These two triangles give $h'/h=(v-f)/f$.

Both describe the same image height, so their ratios are equal. Only arithmetic remains:

```math
\begin{aligned}
v/u &= (v-f)/f,\\
v/u &= v/f-1,\\
1/u &= 1/f-1/v,\\
1/f &= 1/u+1/v.
\end{aligned}
```

The second line divides each numerator term by $f$. The third divides both sides by $v$. The fourth adds $1/v$ to both sides. This produces the formula from the drawing. In real lenses, distances are referenced to the system's principal planes; our thin lens merges them.

In the separate drawing below, the object is $150$ mm from a lens with $f=50$ mm. Then $v=50\cdot150/(150-50)=75$ mm. Object height is $30$ mm; the inverted image has height magnitude $30\cdot75/150=15$ mm. All distances are drawn to the same scale, making both ratios directly visible. This is a compact illustration of the geometric derivation; the main sharpness experiment above places subjects around two meters away.

```python
u, f, h = 150., 50., 30.
v = f*u/(u-f)
image_height = h*v/u
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axhline(0, color='.6', lw=1)
ax.plot([-u, 0, v], [h, 0, -image_height], color='#5470c6', label='through center')
ax.plot([-u, 0, f, v], [h, h, 0, -image_height], color='#dd9955', label='parallel ray → focus')
ax.plot([0, 0], [-36, 36], color='black', lw=2)
ax.plot([-u, -u], [0, h], color='#73a484', lw=5)
ax.plot([v, v], [0, -image_height], color='#73a484', lw=5)
ax.scatter([f], [0], color='black'); ax.text(f, 3, 'f')
ax.text(-u, 33, 'h = 30 mm'); ax.text(v-35, -23, "h′ = 15 mm")
ax.set(xlim=(-165, 90), ylim=(-40, 45), xlabel='coordinate along axis, mm', ylabel='height, mm')
ax.set_aspect('equal'); ax.legend(loc='lower left', fontsize=9)
fig.tight_layout(); display(fig); plt.close(fig)
```

![Figure 3](../../assets/camera3/en/figure-03.png)

## Where the image must gather

We need $v$. Subtract $1/u$, combine the fractions over a common denominator, then take the reciprocal of both sides:

```math
\begin{aligned}
1/v &= 1/f-1/u,\\
1/v &= (u-f)/(fu),\\
v &= fu/(u-f).
\end{aligned}
```

The abbreviation $fu$ means $f\cdot u$. Two lengths in the numerator give mm²; one length in the denominator gives mm. The result is in millimeters again. For $f=50$ mm and $u=2000$ mm:

```math
\begin{aligned}
v &= 50\cdot2000/(2000-50),\\
v &= 100000/1950\approx51.2821\text{ mm}.
\end{aligned}
```

A nearer point at $1800$ mm gives $90000/1750\approx51.4286$ mm. Its rays meet $51.4286-51.2821\approx0.1465$ mm farther behind the sensor positioned for two meters. Fractions of a millimeter behind the lens can make a visible difference to sharpness.

For a very distant subject, $u-f$ is almost $u$, so $fu/(u-f)$ approaches $f$. This explains why the preceding lesson placed its central-projection plane at $f$. At close distances that substitution is less accurate.

```python
def image_distance_mm(focal_mm, object_mm):
    if not (object_mm > focal_mm > 0):
        raise ValueError("real-image model requires object distance > focal length > 0")
    return focal_mm * object_mm / (object_mm - focal_mm)
v_focus = image_distance_mm(50, 2000)
v_object = image_distance_mm(50, 1800)
print("sensor:", v_focus, "mm")
print("other point's image:", v_object, "mm")
print("mismatch:", v_object-v_focus, "mm")
print("thin-lens check:", 1/50, 1/1800+1/v_object)
```

```text
sensor: 51.282051282051285 mm
other point's image: 51.42857142857143 mm
mismatch: 0.146520146520146 mm
thin-lens check: 0.02 0.02
```

## The number f/2 describes an opening

The diameter of the opening seen through the front of the lens is called the entrance-pupil diameter. In our thin lens, it is also the aperture diameter $D$. The f-number $N$ is defined as $f/D$. It has no units because millimeters divide by millimeters.

```math
N=f/D,\qquad D=f/N.
```

For a $50$ mm model at $N=2$, diameter is $D=50/2=25$ mm. At $N=8$, it is $50/8=6.25$ mm. A larger number in f/8 means a **smaller** opening. $N$ is positive, and a real lens supports only its own range.

A circular opening has area $A=\pi r^2$, where $r=D/2$ is its radius. The square $r^2$ multiplies radius by itself; area is measured in mm². The number $\pi$ comes from the circle and is about $3.141593$. It cancels when comparing two openings:

```math
\frac{A_2}{A_1}=\left(\frac{D_2}{D_1}\right)^2.
```

Changing f/2 → f/4 halves diameter: $25$ → $12.5$ mm. Area falls by four: $(12.5/25)^2=0.5^2=0.25$. With unchanged illumination, exposure time and transmission, approximately one quarter of the light reaches each unit of sensor area. For a distant scene, relative exposure is proportional to $t/N^2$, where $t$ is time. Thus $1/250$ s at f/2 and $1/62.5$ s at f/4 give the same model exposure. Motion during the longer time may already change the photograph.

```python
focal_mm = 50
for n in [2, 4, 8]:
    diameter = focal_mm / n
    area = math.pi * (diameter/2)**2
    print(f"f/{n}: D={diameter:.2f} mm, area={area:.2f} mm^2")
print("same relative exposure:", (1/250)/2**2, (1/62.5)/4**2)
print("f/2 to f/4 light ratio:", (2/4)**2)
```

```text
f/2: D=25.00 mm, area=490.87 mm^2
f/4: D=12.50 mm, area=122.72 mm^2
f/8: D=6.25 mm, area=30.68 mm^2
same relative exposure: 0.001 0.001
f/2 to f/4 light ratio: 0.25
```

One full exposure stop means a factor of two in light. To halve area, diameter is divided by √2 and the f-number is multiplied by √2. The symbol √2 means the positive number whose square is $2$: about $1.4142$. The full-stop sequence therefore starts $1$, $1.4142$, $2$, $2.8284$, $4$… Some lens markings round these to $1.4$ and $2.8$. The f/2 → f/4 change covers two such stops.

## Blur diameter from one triangle

Let $v_s$ be sensor position, $v_o$ the meeting position of rays from one point, and $c$ the desired blur diameter. All use millimeters. At the lens, the bundle has diameter $D$; after traveling $v_o$ it narrows to zero. At a remaining distance $|v_o-v_s|$, its width shrinks by the same proportion:

```math
c=D\frac{|v_o-v_s|}{v_o}.
```

Vertical bars denote absolute value: distance is positive whether the sensor lies before or after the crossing. When $v_s=v_o$, diameter is zero. Substitution in our example, while retaining more digits in code, gives:

```math
\begin{aligned}
c &\approx25\cdot0.1465/51.4286,\\
c &\approx0.07123\text{ mm}=71.23\,\mu\mathrm{m}.
\end{aligned}
```

On a $6$ µm-pitch grid, that is $71.23/6\approx11.87$ pixel intervals. At f/8, pupil diameter is four times smaller, so the blur circle is four times smaller too: about $17.81$ µm, or $2.97$ intervals. Turning this geometric circle into an actual brightness distribution requires a model of the pupil, diffraction and optics. These numbers describe the geometric boundary.

```python
def blur_diameter_mm(focal_mm, focus_mm, object_mm, f_number):
    if f_number <= 0:
        raise ValueError("f-number must be positive")
    sensor = image_distance_mm(focal_mm, focus_mm)
    image = image_distance_mm(focal_mm, object_mm)
    aperture = focal_mm / f_number
    return aperture * abs(sensor-image) / image
for n in [2, 8]:
    blur_um = blur_diameter_mm(50, 2000, 1800, n) * 1000
    print(f"f/{n}: {blur_um:.4f} um = {blur_um/6:.4f} pixel intervals")
```

```text
f/2: 71.2251 um = 11.8708 pixel intervals
f/8: 17.8063 um = 2.9677 pixel intervals
```

## Depth of field depends on a tolerance

In the ideal geometric model, only one front-facing plane produces a zero circle. Nearby planes may still look sufficiently sharp in the final image. The example uses an allowed diameter $c_{\max}=0.03$ mm. That is $30$ µm, or $5$ intervals of our six-micrometer grid. This tolerance is not a physical constant: a large display or measurement of a fine detail may require a stricter value.

The range of distances satisfying $c\le c_{\max}$ is called depth of field. The symbol $\le$ means “less than or equal to.” Instead of introducing another large formula, we scan distances in one-millimeter steps using the calculation already explained. For a $2$ m focus distance and $50$ mm focal length, f/2 gives approximately $1.911$–$2.098$ m, while f/8 gives $1.685$–$2.460$ m. These bounds are rounded by the scan; they are no more precise than its grid.

Tightening the tolerance narrows the range. Changing display size can change how the same circle looks. “Everything is sharp” always hides a criterion of this kind.

```python
distances = np.arange(500., 6000.1, 1.)
for n in [2, 8]:
    values = np.array([blur_diameter_mm(50, 2000, u, n) for u in distances])
    accepted = distances[values <= .03]
    print(f"f/{n}: {accepted[0]/1000:.3f} to {accepted[-1]/1000:.3f} m at 30 um tolerance")
```

```text
f/2: 1.911 to 2.098 m at 30 um tolerance
f/8: 1.685 to 2.460 m at 30 um tolerance
```

## Why f/22 does not give infinite sharpness

Light has wave properties. Even a point exactly in focus forms a bright central disk with surrounding rings after a circular opening. This is diffraction. The geometric formula predicts zero blur in focus and therefore does not describe this limit.

For a uniformly illuminated circular pupil and small angles, central-disk diameter to the first dark ring is approximately $d=2.44\lambda N$. Here $\lambda$ (“lambda”) is light's wavelength; our green-light example uses $0.55$ µm. The factor $2.44$ comes from the wave calculation for a circular opening. Here it is a known constant of that model; its derivation through wave interference is not disguised as ray arithmetic.

At f/8, substitution starts with $2.44\cdot0.55=1.342$, then $1.342\cdot8=10.736$ µm. At f/22, the result is $29.524$ µm. These are central diffraction-disk diameters, not a complete formula for final blur or a universal detail-resolution threshold. Simply adding them to the geometric blur diameter would not yield an exact image.

Closing the aperture both reduces geometric defocus and increases diffraction blur. A real lens adds aberrations, pupil shape and transmission effects. A working aperture for reconstruction is checked against detail throughout the scene. [Edmund Optics: Airy disk and diffraction limit](https://www.edmundoptics.com/knowledge-center/application-notes/imaging/limitations-on-resolution-and-contrast-the-airy-disk/) illustrates this separate wave limit.

```python
wavelength_um = .55
for n in [2, 4, 8, 16, 22]:
    airy_um = 2.44 * wavelength_um * n
    print(f"f/{n}: central Airy diameter {airy_um:.3f} um ({airy_um/6:.2f} sensor intervals)")
```

```text
f/2: central Airy diameter 2.684 um (0.45 sensor intervals)
f/4: central Airy diameter 5.368 um (0.89 sensor intervals)
f/8: central Airy diameter 10.736 um (1.79 sensor intervals)
f/16: central Airy diameter 21.472 um (3.58 sensor intervals)
f/22: central Airy diameter 29.524 um (4.92 sensor intervals)
```

## Another focus setting, another cause of softness

At $50$ mm focal length, focus distance $2$ m and f/8, a subject at $1.8$ m produces a geometric blur circle of about $17.81$ µm. What happens when focus moves to $1.8$ m? What happens to a subject at $2$ m? Which part can a shorter exposure fix?

<details>
<summary>Worked answer</summary>

The model sensor now corresponds to $v_s=90000/1750\approx51.4286$ mm. For the subject at $1.8$ m, $v_o=v_s$, so the geometric circle vanishes. For the subject at $2$ m, $v_o\approx51.2821$ mm. Diameter is $c=6.25\cdot|51.4286-51.2821|/51.2821\approx0.01786$ mm, or $17.86$ µm. The small difference from $17.81$ comes from the changed denominator. A geometric point still does not remove diffraction or other limits. A shorter exposure leaves these distances unchanged; it reduces the motion trail examined in C04.

</details>

If soft details group by depth, focus and aperture are useful checks. If edges stretch along a motion direction, the cause may differ. Reconstruction capture needs stable detail at different depths, because later steps will match images using those details.

[Foundations of Image Systems Engineering: thin lenses](https://wandell.github.io/FISE-git/chapters/optics-05-thinlens.html) develops the thin-lens model and its connection to depth of field.
