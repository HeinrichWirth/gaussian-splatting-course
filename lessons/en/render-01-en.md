[Jupyter notebook](../../notebooks/en/render-01.ipynb)


# S01. One soft spot: from distance to weight

R09 recovered cameras and a sparse cloud from photographs. A cloud point records where a feature lies, but does not yet paint an image. A soft neighborhood gives it influence: strong near the center and weaker farther away. For now there is one coordinate and one bell. Color, overlap and 3D will follow separately, once the shape is clear.

This spot has no hard edge. At coordinate 4 its weight is about 0.606531 when the center is 2 and the width scale is 2. Five simple operations produce that number. The first experiment keeps all five visible.

```python
%matplotlib inline
from pathlib import Path
import sys
import math
import json
import copy
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "render_foundations.py").is_file())
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
import render_foundations as rf
from camera_math import linear_to_srgb, srgb_to_linear
LANG = 'en'
t = lambda ru, en: en if LANG == 'en' else ru
np.set_printoptions(precision=6, suppress=True)
```

```python
x = np.linspace(-6, 10, 801)
fig, ax = plt.subplots(figsize=(9, 3.8))
for mu, sigma, label in [(2, 2, "μ=2, σ=2"), (-2, 2, "μ=-2, σ=2"), (2, 1, "μ=2, σ=1")]:
    ax.plot(x, rf.gaussian_1d(x, mu, sigma), label=label)
point = rf.gaussian_trace(4, 2, 2)
ax.scatter([4], [point['weight']], color='#c9573b', zorder=5)
ax.axvline(4, color='#c9573b', alpha=.3)
ax.set(xlim=(-6, 10), ylim=(0, 1.06), xlabel=t('Координата x, px', 'Coordinate x, px'),
       ylabel=t('Вес G, без единиц', 'Weight G, unitless'))
ax.legend(); ax.grid(alpha=.2); plt.show()
print(point)
```

![Figure 1](../../assets/render1/en/figure-01.png)

```text
{'delta': 2.0, 'relative': 1.0, 'squared': 1.0, 'exponent': -0.5, 'weight': 0.6065306597126334}
```

## Position, center and width do different jobs

$x$ is the measurement position, $\mu$ (“mu”) is the spot center, and $\sigma$ (“sigma”) is its positive width scale. All three use pixels, px, here. Fractional coordinates are valid: a geometric center can lie between pixel centers. $G(x)$ is the resulting unitless weight; parentheses mark a function input, not multiplication by the coordinate.

Moving the center from 2 to −2 translates the entire bell. Changing the width from 2 to 1 squeezes it while leaving the peak at 1. Moving $x$ only changes the measurement location. Fixed plot axes make these three effects distinguishable.

Our starting values are $x=4$, $\mu=2$, $\sigma=2$. Coordinate 4 alone says nothing about distance to the spot. Subtracting the center gives:

```math
d=x-\mu=4-2=2\ \mathrm{px}.
```

$d$ is displacement: positive to the right, negative to the left. At coordinate 0 it would be $d=0-2=-2$ px. Next, measure displacement in spot widths:

```math
u=\frac{d}{\sigma}=\frac{2\ \mathrm{px}}{2\ \mathrm{px}}=1.
```

Pixels cancel. $u$ is a unitless relative displacement. Width 1 would give $u=2$ at the same point; width 4 would give $u=0.5$. The same distance in pixels can be far for a narrow spot and close for a broad one.

Both sides of the bell should have the same weight. Squaring removes the sign difference:

```math
q=u^2=u\cdot u=1\cdot1=1.
```

On the left, $(-1)(-1)=1$ as well. The square is 0 at the center, 4 at two widths, and 9 at three widths. This number grows outward, while influence should fall. Dividing by two and reversing the sign gives:

```math
h=-\frac{q}{2}=-\frac12=-0.5.
```

$h$ is the exponent we will use, also unitless. It is 0 at the center and −2 at two widths. The minus sign belongs to the exponent, not to the final weight.

## The exponential does not hide another geometric operation

One step remains: turn zero into one and negative numbers into positive values below one. The exponential does this: $\exp(h)=e^h$. On the left, `exp` is a function name; on the right is a power of the constant $e\approx2.718281828$.

An integer power is repeated multiplication: $2^3=2\cdot2\cdot2=8$. Reducing the exponent by 1 divides the result by the base: 8, 4, 2, 1, 0.5. Thus $2^0=1$ and $2^{-1}=1/2$. The same rule gives $e^0=1$ and $e^{-1}=1/e$.

A power of $1/2$ means a square root: the nonnegative number whose square recovers the base. For example, $\sqrt9=3$ because $3\cdot3=9$. Multiplying two half powers gives power 1, so $e^{1/2}=\sqrt e$. Our exponent −0.5 now breaks into familiar operations:

```math
\begin{aligned}
\sqrt e&\approx1.648721271,\\
e^{-0.5}&=\frac{1}{\sqrt e}\approx\frac{1}{1.648721271}\approx0.606530660.
\end{aligned}
```

A negative exponent does not produce a negative weight. It places a positive number in the denominator.

The number $e$ can be built without a Gaussian. Splitting a unit relative increase into $n$ small relative increases produces the factor $(1+1/n)^n$. For $n=1$ this is 2; for 10 it is 2.593742; for 1000 it is 2.716924. With finer subdivision the values approach $e$. A numerical library evaluates arbitrary exponential inputs; there is no need to multiply a fractional count of factors by hand.

The exponential with base $e$ changes at a rate equal to its current value. This connects the shape to derivatives in M02. Other positive scales in the exponent could also make soft shapes; the conventional choice $-u^2/2$ makes $\sigma^2$ the variance of the normalized distribution with this shape. S02 explains that connection. Here it is a convention fixing the meaning of width.

```python
for n in (1, 10, 1000, 100000):
    print(n, (1 + 1/n)**n)
print("sqrt(e), 1/sqrt(e):", math.sqrt(math.e), 1/math.sqrt(math.e))
for x0 in (2, 4, 0, 6, 8):
    print("x =", x0, rf.gaussian_trace(x0, 2, 2))
```

```text
1 2.0
10 2.5937424601000023
1000 2.7169239322355936
100000 2.7182682371922975
sqrt(e), 1/sqrt(e): 1.6487212707001282 0.6065306597126334
x = 2 {'delta': 0.0, 'relative': 0.0, 'squared': 0.0, 'exponent': -0.0, 'weight': 1.0}
x = 4 {'delta': 2.0, 'relative': 1.0, 'squared': 1.0, 'exponent': -0.5, 'weight': 0.6065306597126334}
x = 0 {'delta': -2.0, 'relative': -1.0, 'squared': 1.0, 'exponent': -0.5, 'weight': 0.6065306597126334}
x = 6 {'delta': 4.0, 'relative': 2.0, 'squared': 4.0, 'exponent': -2.0, 'weight': 0.1353352832366127}
x = 8 {'delta': 6.0, 'relative': 3.0, 'squared': 9.0, 'exponent': -4.5, 'weight': 0.011108996538242306}
```

## The assembled formula, and what it does not mean

Substituting each operation into the next gives:

```math
G(x)=\exp\left(-\frac12\left(\frac{x-\mu}{\sigma}\right)^2\right).
```

Squaring a fraction multiplies it by itself. Therefore:

```math
\begin{aligned}
\left(\frac{x-\mu}{\sigma}\right)^2
&=\frac{(x-\mu)(x-\mu)}{\sigma\sigma}\\
&=\frac{(x-\mu)^2}{\sigma^2},\\
G(x)&=\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).
\end{aligned}
```

These are two notations for one function. The numerator has units px² and so does the denominator, leaving a unitless exponent. The square applies to the whole difference: $(4-2)^2=4$, whereas $4-2^2=0$ is a different operation.

At the center the difference is zero, so $G(\mu)=\exp(0)=1$ for every positive width. At distance $\sigma$ the weight is about 0.606531; at two widths it is 0.135335; at three, 0.011109. “Three sigma” is not an edge: a small tail continues beyond it. A very distant tail can round to zero in computation; that is a numerical limit, not the mathematical boundary of the function.

The weight 0.606531 is not yet a probability, brightness or transparency. It is only spatial influence. A probability density divides this shape by $\sigma\sqrt{2\pi}$ so that the area under the curve equals 1. Our kernel has no such factor: its peak stays at 1 while its area grows with width. [NIST gives the normalized form](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm); the missing factor matters when moving formulas between statistics and rendering.

## Working backward: where the spot falls to half strength

Now the weight is known and the distance is unknown. At what distance $r=|x-\mu|$ does the weight equal 0.5? Vertical bars denote absolute value: distance without a sign. $r$ is nonnegative and measured in pixels.

The natural logarithm $\ln(w)$ returns the **exponent** needed for base $e$ to produce the positive number $w$. Since $e^0=1$, $\ln(1)=0$. Since $e^{-0.5}=0.606531\ldots$, the logarithm of that value is −0.5. Logarithm undoes exponential, just as subtraction undoes addition. The real natural logarithm is undefined for zero and negative inputs.

With a level $0<w\leq1$, the inverse calculation undoes the exponential, then the remaining operations one at a time:

```math
\begin{aligned}
w&=\exp\left(-\frac{r^2}{2\sigma^2}\right),\\
\ln(w)&=-\frac{r^2}{2\sigma^2},\\
-2\ln(w)&=\frac{r^2}{\sigma^2},\\
r&=\sigma\sqrt{-2\ln(w)}.
\end{aligned}
```

The second line applies logarithm to both sides. The third multiplies both sides by −2. The last takes the nonnegative square root and multiplies by the positive width. For $w=0.5$ and $\sigma=2$:

```math
\begin{aligned}
\ln(0.5)&\approx-0.693147181,\\
-2\ln(0.5)&\approx1.386294361,\\
\sqrt{1.386294361}&\approx1.177410023,\\
r&\approx2\cdot1.177410023=2.354820045\ \mathrm{px}.
\end{aligned}
```

On either side of center 2 lie coordinates −0.354820 and 4.354820. Their separation is 4.709640 px: the full width at half maximum, FWHM. Thus $\sigma=2$ does not mean a full width of 2 px.

At level 0.01 the radius is approximately $3.034854\sigma$. Such a threshold can bound tail computations, but it introduces an approximation: nonzero values outside it are discarded. The threshold is an implementation decision, not a finite edge of a Gaussian.

```python
mu, sigma, level = 2, 2, .5
radius = rf.gaussian_radius(level, sigma)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(x, rf.gaussian_1d(x, mu, sigma), color='#425cd6')
ax.axhline(level, color='#d77a49', label=f"G={level}")
ax.scatter([mu-radius, mu+radius], [level, level], color='#d77a49')
ax.annotate('', xy=(mu-radius, .55), xytext=(mu+radius, .55), arrowprops={'arrowstyle':'<->'})
ax.text(mu, .6, f"FWHM = {2*radius:.6f} px", ha='center')
ax.set(xlabel='x, px', ylabel='G', ylim=(0, 1.05)); ax.grid(alpha=.2); ax.legend(); plt.show()
print(t('Точки уровня:', 'Level positions:'), mu-radius, mu+radius)
print(t('Обратная проверка:', 'Forward check:'), rf.gaussian_1d([mu-radius, mu+radius], mu, sigma))
```

![Figure 2](../../assets/render1/en/figure-02.png)

```text
Level positions: -0.3548200450309493 4.35482004503095
Forward check: [0.5 0.5]
```

## How a small formula change creates a different spot

Zero width causes division by zero. A negative width would produce the same picture after squaring, but would no longer represent a length; the code rejects both cases. A negative coordinate, in contrast, is ordinary.

Without the square, the function loses symmetry: $u=-1$ produces $\exp(0.5)\approx1.648721$, while $u=1$ produces 0.606531. Without the minus sign, both sides grow outward and quickly exceed 1. Without division by 2, the bell stays soft but narrows: recovering the original shape requires replacing its width by $\sqrt2\,\sigma$ in the modified formula. This checks a parameter’s meaning rather than a preference in notation.

One bell has only one maximum and a symmetric profile. It cannot exactly represent two separate bright patches or a sharp edge. That requires changing the collection of spots, not the sign inside the exponential. A very narrow spot can change pixel-center values sharply under a tiny shift; the area of a pixel returns in S08.

### A different scale and a different condition

The changed example has center −1 px, width 3 px and measurement position 5 px. A second calculation finds the radius where one quarter of the peak remains. Would expressing coordinates in units of 10 px change either weight?

<details>
<summary>Calculation</summary>

The displacement is $5-(-1)=6$ px. Dividing by 3 px gives 2, squaring gives 4, the exponent is −2, and the weight is $\exp(-2)\approx0.135335283$.

For level 0.25 the logarithm is approximately −1.386294361. Multiplication by −2 gives 2.772588722, the square root gives 1.665109222, and multiplication by 3 px gives radius 4.995327667 px. The two level positions are about −5.995328 and 3.995328 px.

In units of 10 px, divide position, center and width by 10: 0.5, −0.1 and 0.3. Relative displacement $(0.5-(-0.1))/0.3=2$ is unchanged. The radius is now written 0.499532767, but physical distance and weight are the same. Converting coordinates without converting width would change the spot.

</details>

```python
example = rf.gaussian_trace(5, -1, 3)
radius = rf.gaussian_radius(.25, 3)
assert np.isclose(example['weight'], math.exp(-2))
assert np.isclose(rf.gaussian_1d(-1 + radius, -1, 3), .25)
assert np.isclose(rf.gaussian_1d(.5, -.1, .3), example['weight'])
print(example)
print(t('Радиус четверти высоты:', 'Quarter-height radius:'), radius)
```

```text
{'delta': 6.0, 'relative': 2.0, 'squared': 4.0, 'exponent': -2.0, 'weight': 0.1353352832366127}
Quarter-height radius: 4.995327666946186
```
