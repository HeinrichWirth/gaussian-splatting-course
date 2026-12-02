[Jupyter notebook](../../notebooks/en/render-02.ipynb)


# S02. A plane, spread and a rotated spot

The bell gains a second coordinate. A spot must now distinguish motion along its long side from motion across it. Rotation preserves its own shape but changes the numbers describing that shape relative to the image.

First, two ordinary divisions produce a weight. Then a rotation leads to a covariance matrix encoding the same operations. Its four entries introduce no new physics: they shorten a calculation already made explicit. As in camera geometry, $x$ points right and $y$ points down. A positive angle therefore looks clockwise in the image.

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
axis = np.linspace(-4, 4, 241)
xx, yy = np.meshgrid(axis, axis)
points = np.stack((xx, yy), axis=-1)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
for ax, scales, angle in zip(axes, [(1, 1), (2, 1), (2, 1)], [0, 0, 45]):
    covariance = rf.covariance_2d(scales, angle)
    weight = rf.gaussian_2d(points, [0, 0], covariance)
    ax.imshow(weight, extent=(-4, 4, 4, -4), vmin=0, vmax=1, cmap='magma', origin='upper')
    ax.contour(xx, yy, weight, levels=[math.exp(-.5)], colors=['white'])
    ax.scatter([2], [0], marker='+', s=90, color='#69d9df')
    ax.set(title=f"s={scales}, θ={angle}°", xlabel='x, px', ylabel='y, px', ylim=(4, -4))
fig.tight_layout(); plt.show()
print(rf.gaussian_2d_trace([2, 0], [0, 0], rf.covariance_2d([2, 1], 45)))
```

![Figure 1](../../assets/render2/en/figure-01.png)

```text
{'delta': [2.0, 0.0], 'covariance': [[2.5000000000000004, 1.5000000000000004], [1.5000000000000004, 2.5000000000000004]], 'determinant': 4.000000000000002, 'inverse': [[0.6249999999999999, -0.37499999999999994], [-0.37499999999999994, 0.6249999999999999]], 'transformed': [1.2499999999999998, -0.7499999999999999], 'squared': 2.4999999999999996, 'exponent': -1.2499999999999998, 'weight': 0.28650479686019015}
```

## Two displacements instead of one

The center has coordinates $\mu_x,\mu_y$ and the point has $x,y$, all in pixels. Initially the spot’s own axes align with the image axes. The positive scales $s_1,s_2$ are also in pixels. Our example uses center $(0,0)$, scales $(2,1)$ and point $(2,1)$.

```math
\begin{aligned}
d_x&=x-\mu_x=2-0=2\ \mathrm{px},\\
d_y&=y-\mu_y=1-0=1\ \mathrm{px},\\
u&=d_x/s_1=2/2=1,\\
v&=d_y/s_2=1/1=1,\\
q&=u^2+v^2=1+1=2,\\
G&=\exp(-q/2)=\exp(-1)\approx0.367879441.
\end{aligned}
```

$u,v$ are unitless displacements measured in the spot’s widths, and $q$ is their sum of squares. The squares add because squared distance in orthogonal coordinates is the sum of squared components. Both vanish at the center, giving weight 1. At $(2,0)$ only the first component is 1: $q=1$ and the weight is 0.606531. The equation $q=1$ draws the contour in the figure. It is a level of equal weight, not the spot boundary.

When $s_1=s_2$, equal weights lie on circles. Different scales stretch them into ellipses. The level $q=1$ crosses the spot’s own axes at distances $s_1$ and $s_2$ from its center: the semiaxes of that contour. At level $q=4$, the semiaxes are twice as large.

Two one-dimensional Gaussians produce the same shape:

```math
\exp(-u^2/2)\exp(-v^2/2)=\exp\bigl(-(u^2+v^2)/2\bigr).
```

Multiplying powers of the same base adds their exponents. On the left, weight decreases separately along each axis; on the right, one exponential combines both decreases.

## From a point cloud’s spread to variance and covariance

Four points make the matrix’s name concrete. They are not mandatory particles of a Gaussian and do not establish that the set follows a normal distribution. They are a small set for calculating spread:

| Point | x, px | y, px | x², px² | xy, px² | y², px² |
|---|---:|---:|---:|---:|---:|
| A | −2 | −1 | 4 | 2 | 1 |
| B | −2 | 1 | 4 | −2 | 1 |
| C | 2 | −1 | 4 | −2 | 1 |
| D | 2 | 1 | 4 | 2 | 1 |
| Mean | 0 | 0 | 4 | 0 | 1 |

The mean of $x$ is $(-2-2+2+2)/4=0$ px, and the mean of $y$ is also 0. Deviations from the mean therefore equal the original coordinates. A set around a different center first subtracts its means $\bar x,\bar y$; the bar denotes a mean.

The mean squared deviation is the **variance**. Horizontally it is $(4+4+4+4)/4=4$ px²; vertically it is 1 px². A square root restores length units: the standard deviations are 2 and 1 px.

The mean product of the two deviations is the **covariance**. Matching signs contribute positively; different signs contribute negatively. Here it is $(2-2-2+2)/4=0$ px². Zero covariance does not imply that any distribution is independent along its axes; it says the set has no net linear association between these deviations.

The general notation adds no new operations:

```math
\begin{aligned}
v_x&=\frac1N\sum_{i=1}^{N}(x_i-\bar x)^2,\\
b&=\frac1N\sum_{i=1}^{N}(x_i-\bar x)(y_i-\bar y),\\
v_y&=\frac1N\sum_{i=1}^{N}(y_i-\bar y)^2.
\end{aligned}
```

$N$ is the point count, 4 here. Index $i$ visits each point, and the summation sign adds their contributions. We describe this complete set and divide by $N$. The divisor $N-1$ belongs to another task: unbiased estimation of an unknown covariance from an independent random sample. The divisor does not change within this experiment.

Three results form a symmetric matrix:

```math
\Sigma=\begin{bmatrix}v_x&b\\b&v_y\end{bmatrix}
=\begin{bmatrix}4&0\\0&1\end{bmatrix}\ \mathrm{px}^2.
```

Capital $\Sigma$ names a matrix; lowercase $\sigma$ in S01 was a length. The matrix has two variances on its diagonal and one covariance repeated in two equal entries. Spot dimensions can also be set directly: in its own axes, $D=\mathrm{diag}(s_1^2,s_2^2)$. Squared scales match the variances of the normalized Gaussian distribution with that shape. Our weight still has peak 1.

The scale–variance connection can be checked on the shape itself, rather than on four corner points. We use 2401 evenly spaced positions from −12 to 12 px, at spacing 0.01 px, weighted by a Gaussian of width 2 px. Positions now make **different** contributions: large near the center, small far away. Dividing each weight by the sum of weights gives fractions $p_i=G_i/\sum_jG_j$ that sum to 1. This is a numerical experiment on a finite grid, not a new renderer normalization.

The weighted mean is $\bar x=\sum_i p_ix_i$. Symmetry gives 0 px here. The variance is then $\sum_i p_i(x_i-\bar x)^2$. The code yields about 3.999999713 px², almost $2^2=4$ px²; its square root is almost 2 px. The small difference comes from the finite range and grid spacing. This checks the scale’s meaning on the Gaussian profile itself, while pixel rendering still uses the unnormalized peak-one weight.


```python
grid = np.linspace(-12, 12, 2401)
weights = rf.gaussian_1d(grid, 0, 2)
fractions = weights / weights.sum()
weighted_mean = np.sum(fractions * grid)
weighted_variance = np.sum(fractions * (grid - weighted_mean)**2)
assert np.isclose(weighted_variance, 4, rtol=1e-7)
print(t('Среднее и дисперсия профиля:', 'Profile mean and variance:'), weighted_mean, weighted_variance)
samples = np.array([[-2, -1], [-2, 1], [2, -1], [2, 1]], dtype=float)
angle = math.radians(45)
rotation = np.array([[math.cos(angle), -math.sin(angle)],
                     [math.sin(angle), math.cos(angle)]])
rotated = samples @ rotation.T
print(t('Исходный разброс:', 'Original spread:'), rf.covariance_from_samples(samples))
print(t('После поворота:', 'Rotated spread:'), rf.covariance_from_samples(rotated))
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.scatter(*samples.T, label=t('Исходные точки', 'Original points'))
ax.scatter(*rotated.T, label=t('Поворот 45°', '45° rotation'))
for old, new in zip(samples, rotated):
    ax.annotate('', new, old, arrowprops={'arrowstyle':'->', 'alpha':.4})
ax.set(xlim=(-3, 3), ylim=(3, -3), xlabel='x, px', ylabel='y, px', aspect='equal')
ax.grid(alpha=.2); ax.legend(); plt.show()
```

```text
Profile mean and variance: 0.0 3.99999971259069
Original spread: {'mean': [0.0, 0.0], 'deviations': [[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]], 'covariance': [[4.0, 0.0], [0.0, 1.0]]}
Rotated spread: {'mean': [2.7755575615628914e-17, 0.0], 'deviations': [[-0.7071067811865476, -2.121320343559643], [-2.121320343559643, -0.7071067811865476], [2.121320343559643, 0.7071067811865476], [0.7071067811865476, 2.121320343559643]], 'covariance': [[2.5000000000000004, 1.5000000000000002], [1.5000000000000002, 2.5000000000000004]]}
```

![Figure 2](../../assets/render2/en/figure-02.png)

## The spot rotates; the point returns to its axes

The rotation from G03 acts on a coordinate column. At angle $\theta$ its matrix is:

```math
R=\begin{bmatrix}c&-s\\s&c\end{bmatrix},\qquad
c=\cos\theta,\quad s=\sin\theta.
```

At 45°, both numbers are about 0.707107. Sine and cosine are unitless; degrees are converted to radians by multiplying by $\pi/180$ before library calls. The first column of $R$ shows where the spot’s horizontal axis moved; the second shows its vertical axis.

Finding the fixed pixel’s position relative to the rotated spot requires undoing the rotation. An orthogonal rotation’s inverse is its transpose: rows and columns exchange roles.

```math
R^\mathsf T=\begin{bmatrix}c&s\\-s&c\end{bmatrix},\qquad
\begin{bmatrix}\ell_1\\\ell_2\end{bmatrix}
=R^\mathsf T\begin{bmatrix}d_x\\d_y\end{bmatrix}.
```

$\ell_1,\ell_2$ are displacements along the spot’s axes, still in pixels. For point $(2,0)$ relative to center $(0,0)$:

```math
\begin{aligned}
\ell_1&=0.707107\cdot2+0.707107\cdot0\approx1.414214,\\
\ell_2&=-0.707107\cdot2+0.707107\cdot0\approx-1.414214,\\
u&=\ell_1/2\approx0.707107,\\
v&=\ell_2/1\approx-1.414214,\\
q&=u^2+v^2=0.5+2=2.5,\\
G&=\exp(-1.25)\approx0.286504797.
\end{aligned}
```

Without rotation, the same point had weight 0.606531. Rotation puts it farther across the narrow side. Its pixel distance to the center has not changed; its components along the spot’s axes have.

## The same shape in image coordinates

In the spot’s own axes the covariance $D$ is diagonal. Expressing the shape in image axes puts a rotation on the left and its transpose on the right:

```math
\Sigma=RDR^\mathsf T.
```

Why is there a matrix on the right too? Covariance stores products of **two** coordinates. If a deviation is $d=R\ell$, its column-times-row product is $dd^\mathsf T=R\ell\ell^\mathsf TR^\mathsf T$. Averaging changes the middle into $D$, leaving both rotations. This derives the rule rather than introducing another convention.

Let $s_1^2=4$, $s_2^2=1$. First, multiplying $R D$ scales its first column by 4 and its second by 1:

```math
RD=\begin{bmatrix}4c&-s\\4s&c\end{bmatrix}.
```

Each next entry is a row-times-column product:

```math
\Sigma=\begin{bmatrix}
4c^2+s^2&4cs-sc\\
4sc-cs&4s^2+c^2
\end{bmatrix}.
```

At 45°, $c^2,s^2$ and $cs$ are all 0.5. The top-left entry is therefore $4\cdot0.5+0.5=2.5$, and the top-right is $4\cdot0.5-0.5=1.5$. This gives:

```math
\Sigma=\begin{bmatrix}2.5&1.5\\1.5&2.5\end{bmatrix}\ \mathrm{px}^2.
```

Positive covariance now means $x$ and $y$ tend to increase together: a down-right slant in our image. The number 1.5 is not an angle; with other dimensions, the same covariance can accompany another orientation.

For arbitrary scales, the same expressions contain $s_1^2$ and $s_2^2$ in place of 4 and 1. Doubling both lengths multiplies the whole matrix by 4. Equal scales cancel the off-diagonal entries at every angle: rotating a circle does not change it.

## Determinant and inverse recover the weight

Covariance describes spread. Weight needs the reverse operation: measure displacement relative to that spread. For a symmetric matrix with entries $a,b,c$:

```math
\Sigma=\begin{bmatrix}a&b\\b&c\end{bmatrix},\qquad
\det\Sigma=ac-b^2.
```

The determinant is one number. Here it is $2.5\cdot2.5-1.5^2=6.25-2.25=4$ px⁴. A nonzero determinant permits an inverse:

```math
\Sigma^{-1}=\frac1{ac-b^2}
\begin{bmatrix}c&-b\\-b&a\end{bmatrix}
=\begin{bmatrix}0.625&-0.375\\-0.375&0.625\end{bmatrix}\ \mathrm{px}^{-2}.
```

This swaps the diagonal entries, reverses the signs of the other entries, and divides all four numbers by the determinant. The first diagonal entry of the product checks as $2.5\cdot0.625+1.5\cdot(-0.375)=1$. Its neighbor is $2.5\cdot(-0.375)+1.5\cdot0.625=0$. The second row gives 0 and 1: the product is the identity matrix.

The displacement of $(2,0)$ is the column $d$. First comes the inverse matrix, then the dot product from G02:

```math
\begin{aligned}
v&=\Sigma^{-1}d
=\begin{bmatrix}0.625\cdot2-0.375\cdot0\\-0.375\cdot2+0.625\cdot0\end{bmatrix}
=\begin{bmatrix}1.25\\-0.75\end{bmatrix}\ \mathrm{px}^{-1},\\
q&=d^\mathsf Tv=2\cdot1.25+0\cdot(-0.75)=2.5,\\
G&=\exp\left(-\frac12d^\mathsf T\Sigma^{-1}d\right)
=\exp(-1.25)\approx0.286504797.
\end{aligned}
```

Vector $v$ uses inverse pixels; its product with $d$ is unitless again. This is the same weight obtained by rotating the point backward. The general code solves $\Sigma v=d$; explicitly constructing the inverse is only needed for the visible worked calculation.

A valid two-dimensional shape needs more than invertibility. Its matrix is symmetric and positive definite: $q>0$ for every nonzero displacement. For this table that means $a>0$ and $ac-b^2>0$. A matrix with diagonal $(1,-1)$ is invertible, but weight grows outward along one axis; it is not a Gaussian spot. Points lying exactly on a line can have zero covariance determinant: their spread has no second width, so no invertible 2D shape exists.

The covariance determinant is $s_1^2s_2^2$ and is unchanged by rotation. Its square root is $s_1s_2$, in px². The contour $q=1$ has area $\pi s_1s_2=\pi\sqrt{\det\Sigma}$, about 6.283185 px² here. A long ellipse and a nearly circular ellipse can share that area, so the determinant alone does not describe the shape.

```python
sigma = rf.covariance_2d([2, 1], 45)
trace = rf.gaussian_2d_trace([2, 0], [0, 0], sigma)
local = rotation.T @ np.array([2, 0])
q_local = np.sum((local / [2, 1])**2)
assert np.isclose(q_local, trace['squared'])
assert np.allclose(sigma @ np.asarray(trace['inverse']), np.eye(2))
print(t('Обратный поворот:', 'Inverse rotation:'), local, 'q =', q_local)
print(t('Матричный расчёт:', 'Matrix calculation:'), trace)
print(t('Площадь контура q=1:', 'Area inside q=1:'), math.pi * math.sqrt(trace['determinant']))
```

```text
Inverse rotation: [ 1.414214 -1.414214] q = 2.5000000000000004
Matrix calculation: {'delta': [2.0, 0.0], 'covariance': [[2.5000000000000004, 1.5000000000000004], [1.5000000000000004, 2.5000000000000004]], 'determinant': 4.000000000000002, 'inverse': [[0.6249999999999999, -0.37499999999999994], [-0.37499999999999994, 0.6249999999999999]], 'transformed': [1.2499999999999998, -0.7499999999999999], 'squared': 2.4999999999999996, 'exponent': -1.2499999999999998, 'weight': 0.28650479686019015}
Area inside q=1: 6.283185307179588
```

## A changed case and the model’s limits

Rotating a very small width beside a very large one produces a nearly singular matrix. Rounding errors then have a stronger effect on the inverse operation. Positive scales guarantee a mathematically valid shape, not unlimited numerical accuracy. Two independent calculations, in local axes and through the linear system, help identify a numerical problem. Removing off-diagonal entries does not repair rounding; it draws a different spot.

Doubling image dimensions doubles centers and scales in pixels and multiplies covariance by 4. Scaling only the center changes the shape in physical coordinates. Perspective projection of a volumetric covariance is a separate transformation in S05; the current shape is defined directly on a plane.

### The same long axis, rotated by 90°

The changed example uses center $(1,2)$ px, scales $(3,1)$ px, angle 90° and point $(1,5)$ px. What is the weight? What happens when the point moves to $(4,2)$ px while the spot stays fixed?

<details>
<summary>Calculation</summary>

Rotation points the long axis downward. In image coordinates, covariance is diagonal with entries 1 and 9 px². Its inverse has diagonal 1 and 1/9 in inverse square pixels.

The first point has displacement $(0,3)$ px. Thus $q=0^2\cdot1+3^2/9=1$ and the weight is $\exp(-0.5)\approx0.606531$.

The second displacement is $(3,0)$ px: $q=3^2\cdot1+0^2/9=9$, giving $\exp(-4.5)\approx0.011109$. Both points are 3 px from the center, but one lies along the long side and the other across it. The determinant remains 9 px⁴ in both cases; moving the query point never changes the shape matrix.

</details>

```python
changed = rf.covariance_2d([3, 1], 90)
values = rf.gaussian_2d([[1, 5], [4, 2]], [1, 2], changed)
assert np.allclose(values, [math.exp(-.5), math.exp(-4.5)])
print(changed)
print(values)
singular = rf.covariance_from_samples([[-1, -1], [1, 1]])['covariance']
try:
    rf.gaussian_2d([0, 0], covariance=singular)
except ValueError as error:
    print(t('Линия вместо двумерной формы:', 'A line instead of a two-dimensional shape:'), error)
```

```text
[[1. 0.]
 [0. 9.]]
[0.606531 0.011109]
A line instead of a two-dimensional shape: covariance must be positive definite
```
