[Jupyter notebook](../../notebooks/en/camera-06.ipynb)


# C06. Color passes through numbers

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

A white card on a desk looks orange. The camera did not change the card's material; the light and the conversion of measurements changed. Two files with the same RGB numbers can also imply different colors if their color spaces differ.

The route consists of several operations: sensor measurement → black-level subtraction → channel reconstruction → white balance → color conversion → tone processing → storage. This is a schematic, not a universal processing order. Real RAW converters may reorder compatible operations and add their own.

## Three channels do not yet define a finished color

In a typical sensor with a color-filter array, each photosite measures light through one filter. Neighboring measurements help estimate missing channels: this is demosaicing. A reconstructed RGB pixel already includes processing, rather than three independent measurements at one point. Other sensor designs exist; the mosaic model is not universal.

The **black level** is an electronic reading in the absence of light. A reading of 164 and black level of 64 leave $164-64=100$. Suppose the white level is 1064. The usable range after subtracting black is $1064-64=1000$. The normalized measurement is $100/1000=0.1$. This is a fraction of the chosen range, not absolute illumination in lux.

RAW stores measurements and metadata that allow some processing to be repeated. A particular RAW may be mosaiced, linear, losslessly compressed or lossy. A filename extension alone does not guarantee untouched data. A JPEG normally contains an already developed, range-limited image, often with compression losses.

```python
raw = np.array([64, 164, 564, 1064], dtype=float)
black, white = 64., 1064.
normalized = (raw - black) / (white - black)
print(raw - black)
print(normalized)
```

```text
[   0.  100.  500. 1000.]
[0.  0.1 0.5 1. ]
```

## White balance through three numbers

Suppose a neutral card has linear channels $(0.2,0.4,0.1)$ after black subtraction. Green is the reference in this teaching example. Making the card's channels equal to 0.4 requires red gain $0.4/0.2=2$, green gain $0.4/0.4=1$ and blue gain $0.4/0.1=4$.

Write the gains as $g=(2,1,4)$, where $g$ denotes channel gains. Each channel is multiplied by its own factor: $(0.2\cdot2,0.4\cdot1,0.1\cdot4)=(0.4,0.4,0.4)$. This is an elementwise operation, not an addition of channels.

The same gains applied to another surface $(0.3,0.2,0.05)$ give $(0.6,0.2,0.2)$. The card becomes neutral while the other surface remains colored. White balance corrects for illumination; it does not turn every pixel gray.

Positive gains and nonnegative linear channels have meaning in this model. A zero channel cannot provide a gain through division. A nearly zero channel makes estimation unstable: a large gain also amplifies noise. Under mixed illumination, one global set of gains may not correct every part of the frame at once.

```python
card = np.array([.2, .4, .1])
gains = np.array([2., 1., 4.])
corrected = white_balance(card, gains)
print(corrected)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.5))
for a, rgb, title in zip(ax, [card, corrected["linear"]], ["Linear RGB before WB", "Linear RGB after WB"]):
    a.imshow(np.tile(linear_to_srgb(rgb), (32, 64, 1)))
    a.set_title(title)
    a.axis("off")
plt.show()
```

```text
{'unclipped': array([0.4, 0.4, 0.4]), 'linear': array([0.4, 0.4, 0.4]), 'clipped': array([False, False, False])}
```

![Figure 1](../../assets/camera6/en/figure-01.png)

## Why a file value of 0.5 is not half the light

After conversion between color coordinates, denote one **linear sRGB channel** by $L$. “Linear” means that doubling the amount of light doubles the value while the system remains unsaturated. In this example, $L$ ranges from 0 to 1.

The stored channel $E$ uses the nonlinear sRGB scale. Small $L$ values use multiplication; larger ones use a fractional power. This encoding is defined by a standard, not by an optical law:

```math
E=\begin{cases}
12.92L,&L\leq0.0031308,\\
1.055L^{1/2.4}-0.055,&L>0.0031308.
\end{cases}
```

The brace means selecting one row according to its condition on the right. $L^{1/2.4}$ is the number that returns $L$ when raised to power 2.4. This fractional power was introduced in preparation; code writes it as `L ** (1 / 2.4)`. Constants 12.92, 1.055, 0.055 and the boundary define this particular scale.

For $L=0.001$, the first condition holds, giving $E=12.92\cdot0.001=0.01292$. For $L=0.18$, the second row applies. First $1/2.4\approx0.416667$, then $0.18^{0.416667}\approx0.489437$. Multiplication by 1.055 gives approximately 0.516356; subtracting 0.055 gives $E\approx0.461356$.

An eight-bit channel has 256 integer values, from 0 to 255. Multiplying 0.461356 by 255 gives about 117.646; rounding gives 118. A bit is a binary position with two possible states; eight positions allow $2^8=256$ combinations. Rounding already discards some precision.

```python
for light in [.001, .0031308, .18, .5, 1.]:
    encoded = linear_to_srgb(light)
    byte = round(encoded * 255)
    restored = srgb_to_linear(byte / 255)
    print(light, round(encoded, 6), byte, round(restored, 6))
```

```text
0.001 0.01292 3 0.000911
0.0031308 0.04045 10 0.003035
0.18 0.461356 118 0.181164
0.5 0.735357 188 0.502886
1.0 1.0 255 1.0
```

## The reverse path and blending

In the dark branch, division by 12.92 reverses the operation. In the brighter branch, adding 0.055 restores the subtracted value, dividing by 1.055 removes the multiplier, and power 2.4 undoes power $1/2.4$:

```math
L=\begin{cases}
E/12.92,&E\leq0.04045,\\
\left((E+0.055)/1.055\right)^{2.4},&E>0.04045.
\end{cases}
```

For $E=0.5$, first $0.5+0.055=0.555$, then $0.555/1.055\approx0.526066$, and raising this to 2.4 gives $L\approx0.214041$. Half of the encoded range corresponds to about 21.4% of the linear value. “Gamma 2.2” conveniently approximates this curve but is not its exact piecewise function.

Half black and half white in linear light give $(0+1)/2=0.5$, which encodes to approximately 0.735357. Averaging already encoded values gives $(0+1)/2=0.5$, decoding to 0.214041 and appearing darker. Blending and image error therefore need an explicitly chosen space.

Later experiments must not silently change space between photographs and the renderer. If a selected trainer compares encoded sRGB, that is an explicit convention. If rendering operates in linear light, photographs need matching decoding, followed by encoding for display.

```python
encoded_average = .5
linear_average = .5
print("encoded average, decoded:", srgb_to_linear(encoded_average))
print("linear average, encoded:", linear_to_srgb(linear_average))
print("round trip:", srgb_to_linear(linear_to_srgb(.18)))
```

```text
encoded average, decoded: 0.21404114048223255
linear average, encoded: 0.7353569830524495
round trip: 0.18
```

## One RAW, four developments

The real photograph below shows four developments of one exposure. Labels 2800 K, 4500 K, 10000 K and auto denote white-balance settings used in development. K means kelvin, a unit of temperature. In photography, color temperature relates a source's hue to the color of a heated body; it describes color rather than claiming that the photographed object is that hot. Temperature alone does not fully describe many light sources: tint and spectral shape also matter.

The light did not change, and four new photographs were not taken. The setting tells the developer which illumination to treat as neutral, changing the channel corrections. It is neither a direct control of the real light's temperature nor a conversion from K to our three teaching gains.

Author: Thomas Steiner, [Whitebalance4](https://commons.wikimedia.org/wiki/File:Whitebalance4.jpg), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The original montage is unchanged; [source information](../../data/camera-examples/README.md).


```python
from PIL import Image
with Image.open(root / "data" / "camera-examples" / "images" / "white-balance.jpg") as image:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(image)
    ax.axis("off")
plt.show()
```

![Figure 2](../../assets/camera6/en/figure-02.png)

## What three gains do not do

A camera's measured channels are not yet linear sRGB channels. Conversion needs the color-filter characteristics, illumination and a color transform, often a matrix. Before matrices have been explained, this experiment explicitly starts with hypothetical linear RGB and demonstrates only gains and encoding. It does not replace a complete RAW development pipeline.

An image profile defines what its color numbers mean. Automatically stripping a profile or applying one curve to an unknown JPEG can produce incorrect color. Reconstruction benefits from consistent development, fixed white balance and retained color-space information. Automatic white balance changing between views creates color variation that an algorithm may incorrectly attribute to the scene.

Multiplying a linear blue value of 0.4 by 4 gives 1.6. Clipping to 1 destroys information about its previous magnitude. RAW development can process an extended range before final encoding; this limited experiment shows the loss point, not every highlight-recovery technique.

## A different light

A neutral card gave $(0.12,0.24,0.18)$. What gains use green as the reference? What happens to pixel $(0.6,0.3,0.9)$?

<details>
<summary>Substituting the numbers</summary>

Red gain is $0.24/0.12=2$, green gain is 1 and blue gain is $0.24/0.18=4/3\approx1.333333$. The card becomes $(0.24,0.24,0.24)$. The other pixel becomes $(1.2,0.3,1.2)$; the limited range retains $(1,0.3,1)$. Two channels lose some distinctions. Reversing the gains cannot recover the original values after clipping.

</details>

Exact encoding coefficients appear in the [ICC sRGB registry](https://registry.color.org/rgb-registry/srgb). RAW metadata, including black and white levels, varies between formats; one formal example is the [Adobe DNG specification](https://helpx.adobe.com/camera-raw/digital-negative.html).
