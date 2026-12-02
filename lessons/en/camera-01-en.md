[Jupyter notebook](../../notebooks/en/camera-01.ipynb)


# C01. How light becomes image cells

[Course programme](../../CURRICULUM.md)

A mug has a handle, a pattern and a small scratch. The file contains none of those objects: it contains numbers. At a large enough magnification, the scratch breaks into light and dark cells. That is our starting point. What did the camera measure, where did the grid come from, and why does enlarging an image sometimes reveal only larger cells?

Ordinary arithmetic is enough for the first experiment. A millimeter is one thousandth of a meter. A micrometer, abbreviated µm, is one thousandth of a millimeter. So $1$ mm contains $1000$ µm. Both rulers will matter: a sensor is measured in millimeters, while the spacing of neighboring sensing elements is measured in micrometers.

```python
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
np.set_printoptions(precision=4, suppress=True)
from pathlib import Path
import sys
course = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "camera_math.py").is_file())
if str(course) not in sys.path:
    sys.path.insert(0, str(course))
from camera_math import sample_box_stripes
```

## Light passes through the lens

An illuminated mug reflects light in many directions. A small fraction enters the lens. Its glass elements redirect rays so that light from one point on the subject gathers near one point behind the lens. The sensor sits in this region: a surface made of light-sensitive elements. A real lens has many parts; for now, its role is enough. Light from neighboring parts of the pattern reaches neighboring positions in the image.

A sensing element converts some of the arriving light into electrical charge. Charge accumulates during the exposure, then electronics read it and turn it into a number. Light does not become perfectly accurate numbers: noise, saturation and color processing will follow later. Those effects are disabled in today's model so that the measurement grid can be examined on its own.

The figure repeats rectangular bright and dark stripes. One period contains one bright stripe and one equally wide dark stripe. The original pattern appears above two recordings: measurements at cell centers and averages over cell areas. Initially there are three periods and sixteen measurements across the width, with a shift of 0.17 periods. Bright intensity is 0.9 and dark intensity 0.1 on the relative scale. This is a simplified sensor with identical square elements and no color filter.

```python
def sensor_picture(columns=16, cycles=3, phase=.17):
    fine = .1 + .8 * sample_box_stripes(1600, cycles, phase, False)
    center = .1 + .8 * sample_box_stripes(columns, cycles, phase, False)
    area = .1 + .8 * sample_box_stripes(columns, cycles, phase, True)
    fig, ax = plt.subplots(3, 1, figsize=(10, 3.7))
    titles = ['Synthetic stripes', 'Cell-center samples', 'Cell-area averages']
    for axis, values, title in zip(ax, [fine, center, area], titles):
        axis.imshow(values[None, :], cmap='gray', vmin=0, vmax=1, aspect='auto', extent=(0, 1, 0, 1), interpolation='nearest')
        axis.set_yticks([]); axis.set_title(title)
    ax[-1].set_xlabel('position across sensor')
    fig.tight_layout()
    return fig
fig = sensor_picture()
display(fig)
plt.close(fig)
```

![Figure 1](../../assets/camera1/en/figure-01.png)

## Sensor dimensions and pixel count are different quantities

Suppose the sensor is $W=36$ mm wide and has $n=6000$ elements across. The letter $W$ stores a length; $n$ stores a count. The grid pitch $p$ is the spacing between neighboring element centers. For a uniform grid, width is divided by element count:

```math
\begin{aligned}
p &= W/n,\\
p &= 36/6000 = 0.006\text{ mm},\\
p &= 0.006\cdot1000 = 6\,\mu\mathrm{m}.
\end{aligned}
```

The values $0.006$ mm and $6$ µm describe the same length in different units. Lengths are positive, and the number of elements is a positive integer. Pitch is not automatically the width of the entire light-sensitive area: a real sensor has structures between and within elements. In our uniform measuring grid, pitch and cell width are the same.

With a height of $24$ mm and $4000$ rows, vertical pitch is also $24/4000=0.006$ mm. There are $6000\cdot4000=24\,000\,000$ measurements. The prefix “mega” means one million, so this is $24$ megapixels. That says nothing about sensor dimensions in millimeters. A sensor of the same width can have more elements, and software can reduce an image without replacing the sensor at all.

```python
width_mm, height_mm = 36.0, 24.0
columns, rows = 6000, 4000
pitch_um = width_mm / columns * 1000
megapixels = columns * rows / 1_000_000
print(f"pitch = {pitch_um:.1f} um; resolution = {megapixels:.1f} MP")
for columns in [3000, 6000, 12000]:
    print(columns, "columns ->", width_mm / columns * 1000, "um")
```

```text
pitch = 6.0 um; resolution = 24.0 MP
3000 columns -> 12.0 um
6000 columns -> 6.0 um
12000 columns -> 3.0 um
```

## What one cell records

Take four small regions inside a cell. Their relative illumination values are $0.2$, $0.4$, $0.6$ and $0.8$. Zero means no light on the chosen scale; one is its reference level. These are not JPEG codes yet.

The average starts with addition: $0.2+0.4+0.6+0.8=2.0$. Division by the number of regions gives $2.0/4=0.5$. One wide cell therefore records $0.5$. A single average cannot reveal which four values produced it. Four identical values of $0.5$ give the same result.

In the code, square brackets hold a list. `sum` adds its entries and `len` counts them. Division `/` acts on the two resulting numbers. This tiny calculation explains why enlarging a finished file cannot recover structure that was lost in measurement.

```python
samples = [0.2, 0.4, 0.6, 0.8]
total = sum(samples)
count = len(samples)
print("sum:", total, "count:", count, "mean:", total / count)
print("another pattern, same mean:", sum([0.5, 0.5, 0.5, 0.5]) / 4)
```

```text
sum: 2.0 count: 4 mean: 0.5
another pattern, same mean: 0.5
```

## Stripes that impersonate another pattern

A grid has a more troublesome effect. If thin light and dark stripes change too quickly for the measurement spacing, two different patterns can produce identical numbers. This is *aliasing*. In photographs it can appear as false broad stripes, moiré or a colored pattern on fabric.

One pattern repeats $3$ times across the width; the other repeats $35$ times. There are only $16$ measurements at cell centers. Their difference $35-3=32$ means two extra complete periods between neighboring measurements: $32/16=2$. The first center sits half a step in, so it already gains one complete period. Values at these centers coincide even though the stripes between them differ.

The stripe calculation needs no trigonometry. Position across the width is multiplied by period count, then the shift $0.17$ is added. The integer part counts completed periods. Removing it leaves the position within the current period: its first half is bright and its second half dark. Python's `% 1` gives that remainder. Area measurement instead counts the fraction of cell width covered by bright stripes.

If the bright fraction is $q$, the dark fraction is $1-q$. Average light is $0.9q+0.1(1-q)=0.1+0.8q$. At half coverage, $q=0.5$ gives $0.1+0.8\cdot0.5=0.5$. The function `sample_box_stripes` computes exact coverage for these rectangular stripes. That is exactness within the stated model, not a claim to include all real sensor optics.

```python
fig, ax = plt.subplots(2, 3, figsize=(10, 3.8))
for row, cycles in enumerate([3, 35]):
    for col, (count, integrate) in enumerate([(1600, False), (16, False), (16, True)]):
        values = .1 + .8 * sample_box_stripes(count, cycles, .17, integrate)
        ax[row, col].imshow(values[None, :], cmap='gray', vmin=0, vmax=1, aspect='auto', extent=(0, 1, 0, 1), interpolation='nearest')
        ax[row, col].set_yticks([])
        ax[row, col].set_title(f"{cycles} periods: " + ['original', 'centers', 'area average'][col])
        ax[row, col].set_xlabel('position across sensor')
fig.tight_layout(); display(fig); plt.close(fig)
a = sample_box_stripes(16, 3, .17, False)
b = sample_box_stripes(16, 35, .17, False)
print("same cell-center samples:", np.array_equal(a, b))
print("area-average difference:", np.max(np.abs(sample_box_stripes(16, 3, .17, True)-sample_box_stripes(16, 35, .17, True))))
```

![Figure 2](../../assets/camera1/en/figure-02.png)

```text
same cell-center samples: True
area-average difference: 0.4571428571428572
```

Distinguishing repeating detail requires sufficiently dense measurements and a limit on detail reaching the grid. The “more than two samples per period” rule concerns frequencies below half the grid's sampling frequency. At the boundary, results already depend on alignment: light or dark peaks can fall between sample centers. It is not a promise to distinguish any two lines at any contrast. The lens, area averaging, noise and processing also affect the outcome.

In the first experiment, increasing the column count keeps the entire scene field while adding measurements within it. Removing outside columns does something else: it keeps the pitch and reduces the visible field. The next lesson uses this distinction.

## Why a photograph has three channels

A finished color image commonly stores red, green and blue channels: RGB. In a small array of shape $2\times3\times3$, the first two numbers mean two rows and three columns; the last means three channels per pixel. The index `image[0, 1]` identifies the first row and second column, because indices begin at zero.

Eight bits provide $256$ integer codes, from $0$ to $255$. Why $256$? One bit has two states; eight such choices give $2\cdot2\cdot2\cdot2\cdot2\cdot2\cdot2\cdot2=2^8=256$. The exponent only abbreviates repeated multiplication. Code $255$ is the upper channel level in that file, not a fixed amount of light shared by all cameras.

Many color sensors have a mosaic of filters over individual elements. One element does not measure three complete channels at once; missing values are estimated using neighbors. White balance and other transformations follow. An RGB file pixel and a sensor element are therefore related but different things. C06 follows the color transformations themselves.

```python
image = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                  [[0, 0, 0], [128, 128, 128], [255, 255, 255]]], dtype=np.uint8)
print("shape:", image.shape)
print("row 0, column 1:", image[0, 1])
print("channel codes:", 2**8)
fig, ax = plt.subplots(figsize=(6, 3))
ax.imshow(image, interpolation='nearest'); ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1])
ax.set(xlabel='column', ylabel='row'); display(fig); plt.close(fig)
```

```text
shape: (2, 3, 3)
row 0, column 1: [  0 255   0]
channel codes: 256
```

![Figure 3](../../assets/camera1/en/figure-03.png)

## Another sensor, the same check

A $24$ mm-wide sensor has $6000$ columns. A central crop retains $3000$ columns. What physical width does the crop cover, what is its pitch, and does that pitch change when the file is enlarged back to $6000$ columns?

<details>
<summary>Worked answer</summary>

The original pitch is $24/6000=0.004$ mm, or $4$ µm. The retained region contains $3000$ original areas: $3000\cdot0.004=12$ mm. Physical measurements are still spaced $4$ µm apart. Software enlargement creates intermediate values, but it does not create new measurements of light. Treating the new file spacing as physical sensor pitch would be a mistake.

</details>

Three situations are useful to distinguish in a photograph: too few measurements; detail blurred by the lens before measurement; and detail lost during processing or downsampling. All three may produce a soft or blocky image at high magnification. Original resolution, a neighboring sharp region and an unprocessed file help separate the causes. Megapixel count alone does not.

[Basler: sensor size, pixel count and pixel size](https://assets-ctf.baslerweb.com/dg51pdwahxgw/7HRh0r6ZgUTS13O3PMGU8d/bf82ab927607ab384703a1057889bc60/BAS1502_White_Paper_Image_Quality.pdf) discusses these separate characteristics for real sensors.
