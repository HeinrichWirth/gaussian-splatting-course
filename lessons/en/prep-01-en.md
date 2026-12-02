[Jupyter notebook](../../notebooks/en/prep-01.ipynb)


# P01. How much space does one pixel occupy?

[Course programme](../../CURRICULUM.md) · [Next: a program in a few lines](prep-02-en.md)

The camera box says “24 megapixels.” The image properties say 6000 × 4000. A sensor diagram says 36 × 24 mm. All three describe the same camera, but they answer different questions. The first two count samples; the third gives a physical size.

Along the horizontal side, 6000 columns fit into 36 millimeters. Dividing the length by the count gives the distance between samples. This also introduces fractions, units, negative numbers, squares and roots—the operations that will later appear in camera formulas.


```python
%matplotlib inline

```

## One length, three notations

A meter contains 1000 millimeters. A millimeter contains 1000 micrometers. A micrometer, written µm, is one millionth of a meter. Switching to a smaller unit makes the number larger: the same length contains more small pieces.

```math
1\ \mathrm{m}=1000\ \mathrm{mm}=1000000\ \mathrm{\mu m}.
```

Thus 36 mm is 0.036 m or 36000 µm. No part of the camera changes during this conversion.

**Division** tells us how much belongs to one equal part. Let $W$ denote sensor width, $n$ the number of columns and $p$ the sample spacing. Here $W=36$ mm and $n=6000$. The count $n$ is a positive integer; an array width cannot contain half a column. The spacing $p$ has units of length.

```math
\begin{aligned}
p &= \frac{W}{n}\\
  &= \frac{36\ \mathrm{mm}}{6000}\\
  &= 0.006\ \mathrm{mm}\\
  &= 0.006\cdot1000\ \mathrm{\mu m}\\
  &= 6\ \mathrm{\mu m}.
\end{aligned}
```

A fraction bar means division. The top number is the numerator; the bottom number is the denominator. The denominator here is nonzero. The decimal 0.006 means six thousandths. Code and numeric controls use a decimal point.

This is an idealized **grid pitch**, not a statement about each cell's light-sensitive area. Real sensors have color filters, gaps and microlenses; those appear in C01.


```python
width_mm = 36
columns = 6000
pitch_mm = width_mm / columns
pitch_um = pitch_mm * 1000
print(pitch_mm, pitch_um)

```

```text
0.006 6.0
```

## Seeing the grid spacing

The diagram enlarges eight cells. Each is 6 µm wide, so together they occupy 48 µm. All 6000 columns would occupy 36000 µm.

Keeping the sensor width fixed while doubling the column count halves the pitch. Doubling both the width and column count preserves it. Physical size and resolution can therefore change independently.


```python
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, ax = plt.subplots(figsize=(9, 2.4))
for index in range(8):
    ax.add_patch(Rectangle((index * pitch_um, 0), pitch_um, 1,
                           facecolor=("#4766bb" if index % 2 == 0 else "#9abbd7"),
                           edgecolor="white"))
    ax.text((index + 0.5) * pitch_um, 0.5, str(index), ha="center", va="center")
ax.set_xlim(0, 8 * pitch_um)
ax.set_ylim(-0.1, 1.2)
ax.set_xlabel("Distance / micrometers")
ax.set_yticks([])
ax.set_title("8 cells, 6 micrometers each")
fig.tight_layout()
plt.show()

```

![Figure 1](../../assets/prep1/en/figure-01.png)

## A fraction of a second

An exposure of 1/250 s is one of 250 equal parts of a second. A larger denominator means smaller parts. That makes 1/1000 s shorter than 1/250 s, even though 1000 is the larger number.

A millisecond is one thousandth of a second. Converting seconds into milliseconds multiplies the number by 1000:

```math
\begin{aligned}
t &= \frac{1}{250}\ \mathrm{s}=0.004\ \mathrm{s},\\
t &= 0.004\cdot1000\ \mathrm{ms}=4\ \mathrm{ms}.
\end{aligned}
```

The letter $t$ represents time. A physical exposure duration is positive. Zero seconds represents no light accumulation in a model, rather than a usable camera setting.

An image moving at 500 pixels per second travels 2 pixels in 0.004 s. The units explain the multiplication:

```math
500\ \frac{\mathrm{px}}{\mathrm{s}}\cdot0.004\ \mathrm{s}
=2\ \mathrm{px}.
```

Seconds in the numerator and denominator cancel, leaving pixels. This small calculation will later explain motion-blur length.


```python
exposure_s = 1 / 250
speed_px_s = 500
print("Time, ms:", exposure_s * 1000)
print("Travel, px:", speed_px_s * exposure_s)
print("A shorter exposure, ms:", (1 / 1000) * 1000)

```

```text
Time, ms: 4.0
Travel, px: 2.0
A shorter exposure, ms: 1.0
```

## A minus sign gives a direction

Suppose the image center is at coordinate 120 and a mark is at coordinate 110. Coordinates increase from left to right. The mark's displacement from the center is 110 − 120 = −10 pixels. The minus sign indicates a side of the chosen origin, rather than a “bad distance.”

A mark at coordinate 135 gives 135 − 120 = 15. The distances from the center are 10 and 15 respectively. Distance is nonnegative; displacement can have either sign.

In $d=x-c$, $x$ is the mark's coordinate, $c$ the center coordinate and $d$ the displacement. Adding the center recovers the coordinate: $x=c+d$. With $c=120$ and $d=-10$, this gives $120+(-10)=110$. Parentheses separate the negative number from the addition operation.


```python
center = 120
left_x = 110
right_x = 135
left_offset = left_x - center
right_offset = right_x - center
print(left_offset, right_offset)
print(center + left_offset, center + right_offset)

```

```text
-10 15
110 135
```

## Halving both sides leaves a quarter of the pixels

An image row contains 6000 pixels and there are 4000 rows. Their count is $6000\cdot4000=24000000$. Here “mega” means a million: 24 megapixels.

Halving both dimensions leaves 3000 columns and 2000 rows: $3000\cdot2000=6000000$ pixels. The new count divided by the original count is $6000000/24000000=1/4$.

The **square of a number** multiplies that number by itself. The notation $a^2$ means $a\cdot a$. For a scale $a=1/2$:

```math
\begin{aligned}
\left(\frac12\right)^2 &= \frac12\cdot\frac12\\
&=\frac{1\cdot1}{2\cdot2}\\
&=\frac14.
\end{aligned}
```

Multiplying fractions multiplies their numerators and denominators separately. The scale applies to two independent sides, so a square appears in the pixel count.

A square with a 3 mm side has area $3\ \mathrm{mm}\cdot3\ \mathrm{mm}=9\ \mathrm{mm}^2$. Square millimeters measure area; they are different from millimeters. In micrometers, the same side is 3000 µm and the area is 9000000 µm². Converting area affects both sides too.

Parentheses are evaluated first, followed by powers, multiplication and division, then addition and subtraction. In $(-3)^2$, the whole number −3 is squared: $(-3)\cdot(-3)=9$.


```python
width_px = 6000
height_px = 4000
scale = 1 / 2
original_count = width_px * height_px
reduced_count = (width_px * scale) * (height_px * scale)
print(original_count, reduced_count)
print(reduced_count / original_count, scale ** 2)
print("Square area, mm2:", 3 ** 2)
print("The same area, um2:", (3 * 1000) ** 2)

```

```text
24000000 6000000.0
0.25 0.25
Square area, mm2: 9
The same area, um2: 9000000
```

## A root recovers the side

A square has area 9 mm². Its side is the positive number that gives 9 when multiplied by itself: 3 mm. The **square root** is written $\sqrt{9}=3$.

The equation $a^2=9$ also has a negative solution, $a=-3$. By convention, $\sqrt{9}$ means the nonnegative root. That is the appropriate choice for a side length. Within ordinary real numbers, a square root takes a nonnegative input.

```math
\sqrt{9\ \mathrm{mm}^2}=3\ \mathrm{mm}.
```

The root removes the square from the unit as well as the number. This will matter when a mean squared error is converted back into the original units.


## A power can be fractional

The expression $a^{1/2}$ means the same square root. Thus $0.25^{1/2}=0.5$: one half multiplied by one half gives one quarter.

For positive $a$ and positive integers $m$ and $n$, the power $a^{m/n}$ can be read as two operations: raise $a$ to the integer power $m$, then take the root of degree $n$. That root is the positive number which, multiplied by itself $n$ times, gives the original value.

For example, $0.25^{3/2}$:

```math
\begin{aligned}
0.25^3 &= 0.25\cdot0.25\cdot0.25=0.015625,\\
\sqrt{0.015625} &= 0.125,\\
0.125\cdot0.125 &= 0.015625.
\end{aligned}
```

A brightness conversion will use the exponent $1/2.4$. Since $2.4=12/5$, $1/2.4=5/12$. It is the twelfth root of the fifth power, not a square root. For $a=0.18$, the calculation starts with $0.18^5=0.0001889568$. The positive number whose twelfth power gives this value is approximately 0.48944. The code checks this by reversing the operation.

Python writes a power with two asterisks: `**`. The division in the exponent is enclosed in parentheses. Computers usually store decimal numbers approximately, so the last digits of the reverse check may differ slightly. This is a representation error, not a different mathematical rule.


```python
print("Square root:", 0.25 ** (1 / 2))
print("Fractional power:", 0.25 ** (3 / 2))
brightness = 0.18
power = 1 / 2.4
encoded_part = brightness ** power
print("Fifth power:", brightness ** 5)
print("Fractional result:", round(encoded_part, 8))
print("Reverse check:", encoded_part ** 12)
print("Difference:", abs(encoded_part ** 12 - brightness ** 5))

```

```text
Square root: 0.5
Fractional power: 0.125
Fifth power: 0.00018895679999999997
Fractional result: 0.48943709
Reverse check: 0.00018895679999999992
Difference: 5.421010862427522e-20
```

## A different image

A 24 mm-wide sensor has 4000 columns. A mark moves across the image at 480 pixels per second, and exposure time is 1/120 s. The image is then reduced to one quarter of its original width and height. There are three separate questions: grid pitch, mark travel and remaining pixel count.

<details>
<summary>Numerical breakdown</summary>

The pitch is $24/4000=0.006$ mm, or 6 µm. A smaller sensor can have the same pitch as the earlier example because its column count shrank in proportion.

During the exposure, the mark travels $480/120=4$ pixels in the source image. After scaling by $1/4$, the same trail occupies 1 output pixel. Processing the file did not change the physical motion.

The fraction of pixels remaining is $(1/4)^2=1/16$. If the original height was 3000, the source contained 12 million pixels; a 1000 × 750 output contains 750000.

</details>

These calculations connect a number to a physical situation: pitch to the sensor grid, time to motion, and a power to the number of dimensions changing. The next discussion joins the same operations into a small program.
