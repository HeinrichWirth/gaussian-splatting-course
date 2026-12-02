[Jupyter notebook](../../notebooks/en/camera-05.ipynb)


# C05. Light, gain and noise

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

Two photographs show a gray patch at the same brightness. Enlarging them reveals fine random speckles in one and a nearly even tone in the other. A brightness value alone cannot explain how an image was captured.

The first example contains four measurements of a stationary patch: 90, 110, 95 and 105. These are example counts of collected electrons. Light generates charge in the sensor, and electronics measure the accumulated charge. Not every arriving photon produces a measured electron. This experiment starts from the expected electron count after that conversion.

## The mean does not describe the noise

The sum is $90+110+95+105=400$. Dividing by the number of measurements gives $400/4=100$. The mean tells us the level around which the results lie.

Subtracting 100 gives deviations $-10,10,-5,5$. They add to zero because positive and negative deviations cancel. Squaring each deviation gives $100,100,25,25$ instead.

Their mean is $(100+100+25+25)/4=62.5$. This is the **variance** of these four values, measured in squared electrons. A square root restores the original unit: $\sqrt{62.5}\approx7.906$ electrons. This standard deviation describes a typical scale of variation; it does not guarantee that every deviation is smaller than 7.906.

Division by four describes the available set in full. Estimating an unknown variance from a random sample sometimes uses division by three: estimating the mean has already used one degree of freedom. The calculations below use known model parameters and keep these two kinds of estimate separate.

```python
values = np.array([90., 110., 95., 105.])
mean = values.sum() / len(values)
deviations = values - mean
variance = (deviations ** 2).mean()
print(mean, deviations, variance, np.sqrt(variance))
```

```text
100.0 [-10.  10.  -5.   5.] 62.5 7.905694150420948
```

## Electrons first, gain second

The model has light input, exposure time, aperture, read noise and ISO. Light and exposure controls change the electron count. ISO changes the gain applied to the collected signal. “Read noise” sets the independent electronic contribution in electrons.

With equal light, only gain changes. With equal output brightness, the second measurement receives less light and uses more gain. The image shows individual simulated samples; the table shows the expected signal and variation. Repeating the random experiment changes the grain pattern, not its expected characteristics.

This is a simplified sensor. A real camera may switch gain modes and change read noise when ISO changes. The manufacturer may also apply noise reduction. Here read noise is controlled separately so the causes remain distinguishable.

```python
expected = np.full((48, 96), 100.0)
one = sample_sensor(expected, read_noise_e=3, iso=100, full_well_e=1000, seed=7)
two = sample_sensor(expected / 4, read_noise_e=3, iso=400, full_well_e=1000, seed=7)
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
for a, image, caption in zip(ax, [one["linear"], two["linear"]], ["100 e-, gain 1", "25 e-, gain 4"]):
    a.imshow(linear_to_srgb(image), cmap="gray", vmin=0, vmax=1)
    a.set_title(caption)
    a.axis("off")
plt.show()
```

![Figure 1](../../assets/camera5/en/figure-01.png)

## Where the square root comes from

Light arrival is random. For independent events, the Poisson model makes the variance equal to the expected electron count $n$. This is a property of the model, not a consequence of the definition of a mean. The standard deviation of photon shot noise is therefore $\sqrt n$.

At $n=100$, the expected signal is 100 electrons and its shot-noise deviation is $\sqrt{100}=10$. At $n=400$, the deviation becomes 20. Absolute noise increased, but its fraction fell: $10/100=0.10$ compared with $20/400=0.05$.

Let independent read noise have standard deviation $r=3$ electrons. Variances of independent errors add, so we square 3, add, then take a square root:

```math
\sigma=\sqrt{n+r^2}=\sqrt{100+3\cdot3}=\sqrt{109}\approx10.440.
```

Here $\sigma$ is the total-noise standard deviation in electrons; $n\geq0$ and $r\geq0$. Signal divided by noise standard deviation is the **SNR**. This ratio has no unit: $100/10.440\approx9.578$. A larger value means a smaller relative contribution of noise, other conditions being equal.

Now collect four times less light: $n=25$. The deviation is $\sigma=\sqrt{25+9}=\sqrt{34}\approx5.831$, giving SNR $25/5.831\approx4.287$. Gain $g=4$ restores the mean to 100, but also raises noise to $4\cdot5.831=23.324$. The ratio remains $100/23.324\approx4.287$. Multiplication cannot create missing observations of light.

```python
for electrons, iso in [(100, 100), (100, 400), (25, 400), (400, 100)]:
    result = sensor_signal(electrons, read_noise_e=3, iso=iso, full_well_e=1000)
    print(electrons, iso, round(result["total_noise_e"], 3), round(result["snr"], 3), result["linear"])
```

```text
100 100 10.44 9.578 0.1
100 400 10.44 9.578 0.4
25 400 5.831 4.287 0.1
400 100 20.224 19.779 0.4
```

## Exposure time and aperture change the light count

For a fixed scene and lens, the electron count is approximately proportional to exposure time $t$ and inversely proportional to squared f-number $N$. The previous experiment used aperture diameter $f/N$; area depends on its square. Changing from f/4 to f/8 reduces the area by $(4/8)^2=1/4$.

Suppose $t_0=0.01$ seconds and $N_0=4$ collected 100 electrons. Subscript 0 marks the reference experiment. The new light multiplier is

```math
k=\frac{t}{t_0}\left(\frac{N_0}{N}\right)^2.
```

With $t=0.04$ and $N=8$, first $0.04/0.01=4$, then $4/8=0.5$, whose square is 0.25. Thus $k=4\cdot0.25=1$: the expected count is 100 again. Depth of field and motion blur have changed, however. Equal exposure does not make two images identical.

This formula omits transmission losses inside different lenses and illumination falloff near the edges. An f-number alone is insufficient for comparing different lenses. A camera's automatic mode may also change exposure time, ISO and processing together; a controlled experiment fixes the other settings.

```python
for seconds, f_number in [(.01, 4), (.04, 8), (.01, 8), (.04, 4)]:
    ratio = exposure_ratio(seconds, f_number, .01, 4)
    print(seconds, f_number, ratio, 100 * ratio)
```

```text
0.01 4 1.0 100.0
0.04 8 1.0 100.0
0.01 8 0.25 25.0
0.04 4 4.0 400.0
```

## Where highlights disappear

Sensor saturation and output clipping are different limits. In the model, a pixel holds $W=1000$ electrons. At an expected count of 1200 it no longer carries the full signal. Even 600 electrons with gain 2 produce the normalized value $2\cdot600/1000=1.2$. A file limited to the interval from 0 to 1 records 1 instead.

Values 1.2 and 1.5 become identical after clipping. Darkening the finished JPEG might turn both ones into 0.5; it cannot restore their difference. RAW can sometimes retain detail lost only during JPEG conversion, but cannot recover charge the sensor failed to distinguish.

The experiment reports pixel saturation separately from exceeding the output range. SNR is calculated before clipping: clipping distorts the distribution, so the previous formula no longer describes the recorded values.

```python
for electrons, iso in [(600, 100), (600, 200), (1200, 100)]:
    item = sensor_signal(electrons, iso=iso, full_well_e=1000)
    print(electrons, iso, item["linear_unclipped"], item["linear"], item["well_clipped"], item["output_clipped"])
```

```text
600 100 0.6 0.6 False False
600 200 1.2 1.0 False True
1200 100 1.0 1.0 True False
```

## Two real exposures

The NIND series photographs the same subject. One photograph was captured at ISO 200 with a 1.4-second exposure; the other at ISO 6400 with a 0.04-second exposure. Both records give f/11 and 52.7 mm. Gain and collected light changed together, so this comparison does not isolate ISO. Uniform regions and fine details show the cost of the shorter exposure.

These are developed JPEGs resized by Wikimedia to 1920 pixels wide. They cannot provide the sensor's original electron-noise measurements. Enlarging the display reveals available pixels; it does not recover lost detail.

Photographs: Trougnouf (Benoit Brummer), [ISO 200](https://commons.wikimedia.org/wiki/File:NIND_droid_ISO200.jpg) and [ISO 6400](https://commons.wikimedia.org/wiki/File:NIND_droid_ISO6400.jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Provenance and processing](../../data/camera-examples/README.md).


```python
from PIL import Image
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name, caption in zip(axes, ["noise-iso200.jpg", "noise-iso6400.jpg"], ["ISO 200 / 1.4 s", "ISO 6400 / 0.04 s"]):
    with Image.open(root / "data" / "camera-examples" / "images" / name) as image:
        ax.imshow(image)
    ax.set_title(caption)
    ax.axis("off")
plt.show()
```

![Figure 2](../../assets/camera5/en/figure-02.png)

## A different patch and a check of the cause

Now the signal is 36 electrons and read noise is 4 electrons. The image is dark. Two possibilities are four times longer exposure or four times greater gain. How do SNR and motion-blur risk change?

<details>
<summary>Calculation and limitation</summary>

Initially $\sigma=\sqrt{36+16}=\sqrt{52}\approx7.211$ and SNR $\approx4.992$. The longer exposure collects 144 electrons, with $\sigma=\sqrt{144+16}\approx12.649$ and SNR $\approx11.384$. At constant speed, motion blur also grows fourfold. Gain alone leaves the original SNR unchanged because signal and noise scale together. Longer exposure can help a static scene with a stable camera. A moving detail may need more light, a wider aperture with a focus check, or an acceptable noise compromise.

</details>

A noisy-looking dark patch in one photograph is not automatically photon noise: texture, compression and spatial processing may contribute. Repeated photographs of a stationary uniform patch with fixed settings allow separate maps of the mean and variation. Stripes and recurring hot pixels violate the model of independent, identically distributed noise.

The relationship between variance and mean, read noise and saturation is described by the [EMVA 1288 model](https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf). These experiments use its basic concepts; they do not constitute a certified camera measurement.
