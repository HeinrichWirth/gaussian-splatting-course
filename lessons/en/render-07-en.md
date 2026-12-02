[Jupyter notebook](../../notebooks/en/render-07.ipynb)


# S07. Color changes with viewing direction

A small splat already has a position, shape and opacity. One awkward case remains: two cameras see the same detail, yet its RGB differs. On a matte surface the cause might be exposure or incorrect geometry. A glossy surface can really change appearance with viewing direction. One constant color per splat cannot describe that change.

Geometry and illumination stay fixed here. We isolate directional color: define a known function, take several measurements, recover coefficients and evaluate other directions. These are synthetic measurements, not colors extracted from project A photographs. A splat usually mixes with its neighbors in a photograph; one pixel does not reveal its isolated color.

```python
%matplotlib inline
from pathlib import Path
import sys
course_root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'render_appearance.py').is_file())
if str(course_root) not in sys.path:
    sys.path.insert(0, str(course_root))
import math
import numpy as np
import matplotlib.pyplot as plt
import render_appearance as ra
np.set_printoptions(precision=6, suppress=True)
```

## A direction and four simple functions first

The camera center is $K=(-3,0,0)$ and the splat center is $P=(0,0,4)$ in the same world units. The camera-to-splat vector is $(3,0,4)$ and its length is 5. Dividing all coordinates by 5 leaves only direction:

```math
d=\frac{P-K}{\lVert P-K\rVert}=(0.6,0,0.8),\qquad d_x^2+d_y^2+d_z^2=1.
```

The norm means length: the square root of the sum of squares. Direction has no meters; each component ranges from −1 to 1. Doubling camera distance along the same ray leaves direction and color unchanged. Coincident centers give an undefined division by zero. These axes are fixed in the world rather than rotating with the camera. The **camera-to-splat** convention matches original 3DGS; reversing it changes the sign of odd degrees. [Direction and SH-to-RGB conversion in the original implementation](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/gaussian_renderer/__init__.py).

The simplest experiment needs no SH yet. Let one channel use four functions $1,x,y,z$:

```math
c(d)=a_0+a_x x+a_y y+a_z z.
```

A function is a rule producing a number, such as “return the third direction coordinate.” A coefficient multiplies that rule. With $a=(0.5,0.2,0,0.1)$ and our direction, color is $0.5+0.2\cdot0.6+0\cdot0+0.1\cdot0.8=0.70$. The opposite side gives $0.30$. Independent rules form a basis of the selected function space. Independence means that no rule can be assembled from the others using constant coefficients. Four rules describe constant and linear variation, not an arbitrary highlight.

Coefficients may be negative. This is not a negative amount of light: the sign determines whether a map adds or subtracts color. The constraint concerns the resulting channel. RGB here is linear: 0 means no signal and 1 is the chosen white. Display uses sRGB encoding. SH themselves specify no color space. The $+0.5$ convention below is not gamma correction either. Fitting JPEG values without decoding sRGB describes encoded values, and blending then ceases to be linear in light.

```python
direction = np.array([3., 0., 4.])
direction /= np.linalg.norm(direction)
simple_coefficients = np.array([.5, .2, 0., .1])
for d in (direction, -direction):
    print('direction:', d, 'linear color:', np.r_[1, d] @ simple_coefficients)
```

```text
direction: [0.6 0.  0.8] linear color: 0.7
direction: [-0.6 -0.  -0.8] linear color: 0.3
```

## Averaging directions: where the integral comes from

One camera's color and the average from all sides are different quantities. Four equally representative directions with values $0.2,0.4,0.6,0.8$ have mean $(0.2+0.4+0.6+0.8)/4=0.5$. Four cameras clustered on one side do not represent the whole sphere. Their ordinary mean describes that particular capture.

To average the entire sphere, divide the unit sphere surface into small patches. Patch $i$ has area $\Delta\Omega_i$ and approximately constant color $c_i$. It contributes $c_i\Delta\Omega_i$ to the sum. The sphere has area $4\pi\approx12.5664$, which supplies the divisor for the mean. Area on the unit sphere is called solid angle, measured in steradians. Four equal patches each have area $\pi$, recovering the previous mean from a weighted sum.

```math
\overline c\approx\frac{\sum_i c_i\Delta\Omega_i}{4\pi},\qquad
\overline c=\frac{1}{4\pi}\int_{\mathbb S^2}c(d)\,d\Omega.
```

The integral is the limit of this sum as the patches become finer. $\mathbb S^2$ denotes the sphere surface, not a squared number. $d\Omega$ indicates a tiny area element. Constant color $0.5$ gives a sum approaching $0.5\cdot4\pi=2\pi$, then division returns $0.5$. An integral alone is not a mean.

For computation, convenient coordinates are height $z\in[-1,1]$ and longitude $\phi\in[0,2\pi)$ in radians:

```math
\begin{aligned}
x&=\sqrt{1-z^2}\cos\phi,\\
y&=\sqrt{1-z^2}\sin\phi,\\
d\Omega&=d\phi\,dz.
\end{aligned}
```

The horizontal circle has radius $\sqrt{1-z^2}$, making $x^2+y^2+z^2=1$. The last line says that equal-height spherical strips have equal area. Using polar angle $\theta$ instead gives $z=\cos\theta$ and $d\Omega=\sin\theta\,d\theta\,d\phi$: strips near the poles are narrower. Equal steps in $\theta$ without a $\sin\theta$ weight overrepresent the poles.

## Normalization separates one map from another

For maps $f,g$, the sum of products over the sphere defines a function inner product:

```math
\langle f,g\rangle=\int_{\mathbb S^2}f(d)g(d)\,d\Omega.
```

There is no division by $4\pi$ here. Equal positive and negative contributions on opposite halves cancel. For example, $\int z\,d\Omega=0$. Maps with zero inner product are orthogonal: over a fully covered sphere, one does not leak its coefficient into another.

Normalization makes the integral of each map's **square** equal 1. A constant map $Y_0=k$ gives $4\pi k^2=1$, hence $k=1/\sqrt{4\pi}\approx0.282095$. For the map $kz$:

```math
\begin{aligned}
\int z^2\,d\Omega&=2\pi\int_{-1}^{1}z^2\,dz
=2\pi\left[\frac{z^3}{3}\right]_{-1}^{1}=\frac{4\pi}{3},\\
k^2\frac{4\pi}{3}&=1,\qquad k=\sqrt{\frac{3}{4\pi}}\approx0.488603.
\end{aligned}
```

The bracket means the upper value minus the lower: $1/3-(-1/3)=2/3$. The antiderivative $z^3/3$ appears because its derivative is $z^2$, reversing the derivative operation from M03. Symmetry gives $x,y,z$ the same normalization. Thus 0.282095 and 0.488603 set map lengths; they are not empirical tuning parameters.

```python
# Equal-area midpoint sums: 160 strips x 320 longitude intervals.
z = -1 + (np.arange(160)+.5)*2/160
phi = (np.arange(320)+.5)*2*np.pi/320
zz, pp = np.meshgrid(z, phi, indexing='ij')
rays = np.stack([np.sqrt(1-zz**2)*np.cos(pp), np.sqrt(1-zz**2)*np.sin(pp), zz], axis=-1).reshape(-1,3)
basis = ra.real_sh_basis(rays, 3)
area = 4*np.pi/len(rays)
gram = basis.T @ basis * area
print('integral(1):', len(rays)*area)
print('integral(z^2):', np.sum(rays[:,2]**2)*area, 'exact:', 4*np.pi/3)
print('max |integral(Y_i Y_j) - identity|:', np.max(np.abs(gram-np.eye(16))))
fig, ax = plt.subplots(figsize=(6,5))
image = ax.imshow(gram, vmin=-1, vmax=1, cmap='coolwarm')
ax.set(xlabel='basis j', ylabel='basis i', title='Integral of basis products')
fig.colorbar(image, ax=ax)
plt.show()
```

```text
integral(1): 12.566370614359174
integral(z^2): 4.188626580169017 exact: 4.1887902047863905
max |integral(Y_i Y_j) - identity|: 0.0005467566210786146
```

![Figure 1](../../assets/render7/en/figure-01.png)

## From polynomials to all sixteen maps

Degree $l$ groups maps by angular complexity. Degree 0 has one map; successive degrees add 3, 5 and 7. Through degree 3 there are $1+3+5+7=16$ maps. Within each group, $m$ ranges from $-l$ to $+l$. Its magnitude controls the number of longitude oscillations; its sign selects sine or cosine.

One rule generates the maps. Start with four Legendre polynomials of height:

```math
\begin{aligned}
P_0(z)&=1,&P_1(z)&=z,\\
P_2(z)&=(3z^2-1)/2,&P_3(z)&=(5z^3-3z)/2.
\end{aligned}
```

Why does degree 2 subtract anything? The map $z^2$ is nonnegative and has mean $1/3$. Subtracting $1/3$ removes its constant part; multiplying by $3/2$ gives the conventional polynomial. Degree 3 removes the $z$ contribution from $z^3$. New maps do not merely reintroduce lower-degree behavior.

For integer $q=|m|$ between 0 and $l$, differentiate $q$ times, then multiply by a latitude factor and a sign:

```math
P_l^q(z)=(-1)^q(1-z^2)^{q/2}\frac{d^qP_l(z)}{dz^q}.
```

The superscript $q$ denotes order here, **not a power of the polynomial**. Differentiation zero times leaves a function unchanged. For example, $P_1^1=-\sqrt{1-z^2}$, $P_2^1=-3z\sqrt{1-z^2}$, $P_2^2=3(1-z^2)$. The factor $(-1)^q$ is negative for odd $q$. This sign convention, called the Condon–Shortley phase, matters when exchanging coefficients.

Normalization and the real maps are:

```math
\begin{aligned}
N_{lq}&=\sqrt{\frac{2l+1}{4\pi}\frac{(l-q)!}{(l+q)!}},\\
Y_{l0}&=N_{l0}P_l(z),\\
Y_{l,-q}&=\sqrt2 N_{lq}P_l^q(z)\sin(q\phi),\quad q>0,\\
Y_{l,+q}&=\sqrt2 N_{lq}P_l^q(z)\cos(q\phi),\quad q>0.
\end{aligned}
```

Factorial means the product of positive integers up to its argument: $3!=1\cdot2\cdot3=6$, while $0!=1$. The square root in $N$ converts squared-function normalization into a function scale. For nonzero $q$, the mean squared sine or cosine over a circle is $1/2$, supplying the extra $\sqrt2$. These are real spherical harmonics; [NIST DLMF definitions and orthogonality](https://dlmf.nist.gov/14.30) fix the underlying normalization.

One complete derivation: $l=2,q=1$ gives $N_{21}=\sqrt{5/(24\pi)}$. Multiplication by $\sqrt2$, by $-3z\sqrt{1-z^2}$ and by $\cos\phi$ produces $-3\sqrt{5/(12\pi)}xz=-1.092548xz$. At $x=0.6,z=0.8$, this map is $-1.092548\cdot0.48=-0.524423$. For $l=3,q=3$, the third derivative of $P_3$ is 15. The identity $\cos(3\phi)=\cos^3\phi-3\cos\phi\sin^2\phi$ turns the result into $-0.590044x(x^2-3y^2)$. The same procedure generates every row below.

Here $x,y,z$ are unit direction components. Array index is $j=l^2+l+m$. Signs and ordering match [the original 3DGS polynomials](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/utils/sh_utils.py).

| j | l, m | Map Y, rounded constants |
|---|---|---|
| 0 | 0, 0 | $0.282095$ |
| 1 | 1, −1 | $-0.488603y$ |
| 2 | 1, 0 | $0.488603z$ |
| 3 | 1, 1 | $-0.488603x$ |
| 4 | 2, −2 | $1.092548xy$ |
| 5 | 2, −1 | $-1.092548yz$ |
| 6 | 2, 0 | $0.315392(2z^2-x^2-y^2)$ |
| 7 | 2, 1 | $-1.092548xz$ |
| 8 | 2, 2 | $0.546274(x^2-y^2)$ |
| 9 | 3, −3 | $-0.590044y(3x^2-y^2)$ |
| 10 | 3, −2 | $2.890611xyz$ |
| 11 | 3, −1 | $-0.457046y(4z^2-x^2-y^2)$ |
| 12 | 3, 0 | $0.373176z(2z^2-3x^2-3y^2)$ |
| 13 | 3, 1 | $-0.457046x(4z^2-x^2-y^2)$ |
| 14 | 3, 2 | $1.445306z(x^2-y^2)$ |
| 15 | 3, 3 | $-0.590044x(x^2-3y^2)$ |

The implementation uses a polynomial recurrence rather than rounded table constants. Negative map regions do not mean negative RGB: the figure shows individual basis values.

```python
longitude = np.linspace(-np.pi, np.pi, 181)
height = np.linspace(-1, 1, 91)
hh, aa = np.meshgrid(height, longitude, indexing='ij')
map_rays = np.stack([np.sqrt(1-hh**2)*np.cos(aa), np.sqrt(1-hh**2)*np.sin(aa), hh], axis=-1)
maps = ra.real_sh_basis(map_rays)
fig, axes = plt.subplots(4,4,figsize=(11,8), constrained_layout=True)
for index, ax in enumerate(axes.flat):
    ax.imshow(maps[...,index], extent=[-180,180,-1,1], origin='lower', aspect='auto', cmap='coolwarm', vmin=-.75, vmax=.75)
    ax.set(title=f'Y{index}', xlabel='longitude, deg', ylabel='z')
plt.show()
print('all 16 values at (0.6, 0, 0.8):', ra.real_sh_basis([.6,0,.8]))
```

![Figure 2](../../assets/render7/en/figure-02.png)

```text
all 16 values at (0.6, 0, 0.8): [ 0.282095 -0.        0.390882 -0.293162  0.       -0.        0.29016
 -0.524423  0.196659 -0.        0.       -0.        0.059708 -0.6033
  0.416248 -0.127449]
```

## RGB from coefficients, and coefficients from RGB

Each splat stores 16 coefficients for red, green and blue: 48 numbers total. Channel $h$ combines maps evaluated at the current direction:

```math
c_h(d)=0.5+\sum_{j=0}^{15}a_{jh}Y_j(d).
```

Index $h$ selects a channel and $j$ selects a table row. The sum means 16 multiplications followed by addition. $Y_j$ changes with camera motion; $a_{jh}$ remains a splat parameter. The $0.5$ offset is the original 3DGS storage convention. Constant color $c=0.2$ becomes $a_0=(0.2-0.5)/0.282095\approx-1.063472$, with other coefficients zero. Reversing it gives $0.5+(-1.063472)\cdot0.282095\approx0.2$.

For red, keep only $a_2=0.4,a_3=0.6$. Direction $(0.6,0,0.8)$ gives $Y_2=0.390882$, $Y_3=-0.293162$. The result is $0.5+0.4\cdot0.390882+0.6\cdot(-0.293162)=0.480456$. The opposite direction gives $0.519544$. The earlier four-function example used a different basis, so its coefficients cannot be copied without conversion.

With full spherical coverage, orthonormality recovers a coefficient directly:

```math
a_{jh}=\int_{\mathbb S^2}(c_h(d)-0.5)Y_j(d)\,d\Omega.
```

Substitution of the sum into the integral leaves only its matching term: the integral of $Y_iY_j$ is 1 for $i=j$ and 0 otherwise. Finite camera sets instead require a fit. Each row of $B$ contains 16 map values for one camera. With $N$ observations, $B$ is $N\times16$ and the color table is $N\times3$. Each channel minimizes squared discrepancies:

```math
\min_a\;\lVert Ba-(c-0.5)\rVert^2+\lambda\lVert a\rVert^2.
```

The first norm sums $N$ squared differences. The second term, with $\lambda\ge0$, penalizes large coefficients, including the constant one. This is ridge regularization: a preference for smaller departures from 0.5, not additional measurements. With M04's SVD, $B=U\mathrm{diag}(s)V^{\mathsf T}$, components solve independently:

```math
a=V\mathrm{diag}\!\left(\frac{s_k}{s_k^2+\lambda}\right)U^{\mathsf T}(c-0.5).
```

For $\lambda=0$ and nonzero $s_k$, the factor is $1/s_k$. Tiny $s_k$ amplify noise, making rank and the largest-to-smallest singular-value ratio useful diagnostics. Zero directions are unobservable; the minimum-length solution is selected. The code computes SVD directly rather than inverting $B^{\mathsf T}B$, which would worsen conditioning.

```python
coefficients = np.zeros((16,3))
coefficients[2,0], coefficients[3,0] = .4,.6
print('forward:', ra.evaluate_sh(coefficients, [.6,0,.8]))
print('opposite:', ra.evaluate_sh(coefficients, [-.6,0,-.8]))
constant = (np.array([[.2,.5,.8]])-.5)*np.sqrt(4*np.pi)
print('constant coefficients:',constant)
print('constant RGB:',ra.evaluate_sh(constant,[1,2,3]))
```

```text
forward: [0.480456 0.5      0.5     ]
opposite: [0.519544 0.5      0.5     ]
constant coefficients: [[-1.063472  0.        1.063472]]
constant RGB: [0.2 0.5 0.8]
```

## New directions reveal what fitting error misses

The known color in the next experiment contains a narrow lobe: red is $0.25+0.55\max(z,0)^{20}$. It equals 0.8 at $z=1$, but only about 0.2563 at $z=0.8$. Degree 3 cannot exactly represent this sharp variation. Eighty directions fit the model; 300 different ones evaluate it. RMSE is the square root of the mean squared difference across all three channels, in linear RGB units. It is measured **before clipping**, since clipping would hide the extent of incorrect predictions.

A separate capture restricts observations to a narrow belt $|z|<0.12$. Random noise has standard deviation 0.01. Many cameras in the belt cannot replace pole views. Rank can be full while a small singular value reveals a weak constraint. An overly flexible model fits noise and produces large or negative values outside the belt. Regularization reduces these excursions but cannot recover the missing highlight.

```python
rng = np.random.default_rng(1707)
def sphere_directions(count):
    d = rng.normal(size=(count,3))
    return d/np.linalg.norm(d,axis=1,keepdims=True)
def known_color(d):
    return np.column_stack([.25+.55*np.maximum(d[:,2],0)**20, .4+.1*d[:,0], .35+.12*d[:,1]])
train, heldout = sphere_directions(80), sphere_directions(300)
measured = known_color(train) + rng.normal(0,.01,(80,3))
belt = train.copy(); belt[:,2] *= .04; belt /= np.linalg.norm(belt,axis=1,keepdims=True)
belt_measured = known_color(belt)+rng.normal(0,.01,(80,3))
angle = np.linspace(-np.pi,np.pi,361)
orbit = np.column_stack([np.sin(angle),np.zeros_like(angle),np.cos(angle)])
fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax, directions, observations, title in zip(axes,[train,belt],[measured,belt_measured],['whole sphere','narrow belt']):
    ax.plot(np.rad2deg(angle),known_color(orbit)[:,0],color='black',lw=3,label='known red')
    for degree in range(4):
        fit = ra.fit_sh(directions,observations,degree)
        prediction = ra.evaluate_sh(fit['coefficients'],heldout)
        evaluation = np.sqrt(np.mean((prediction-known_color(heldout))**2))
        print(title,'degree',degree,'rank',fit['rank'],'condition',round(fit['condition'],2),'train RMSE',round(fit['rmse'],5),'new directions RMSE',round(evaluation,5))
        ax.plot(np.rad2deg(angle),ra.evaluate_sh(fit['coefficients'],orbit)[:,0],label=f'degree {degree}')
    regularized = ra.fit_sh(directions,observations,3,ridge=.02)
    ax.plot(np.rad2deg(angle),ra.evaluate_sh(regularized['coefficients'],orbit)[:,0],'--',label='degree 3, ridge .02')
    ax.set(xlabel='orbit angle, deg',ylabel='linear red, unclipped',title=title)
    ax.legend(fontsize=8)
plt.show()
```

```text
whole sphere degree 0 rank 1 condition 1.0 train RMSE 0.0559 new directions RMSE 0.0663
whole sphere degree 1 rank 4 condition 1.35 train RMSE 0.01799 new directions RMSE 0.03787
whole sphere degree 2 rank 9 condition 1.98 train RMSE 0.01548 new directions RMSE 0.03463
whole sphere degree 3 rank 16 condition 3.03 train RMSE 0.01289 new directions RMSE 0.03119
narrow belt degree 0 rank 1 condition 1.0 train RMSE 0.06504 new directions RMSE 0.06684
narrow belt degree 1 rank 4 condition 13.32 train RMSE 0.00994 new directions RMSE 0.04129
narrow belt degree 2 rank 9 condition 122.68 train RMSE 0.00971 new directions RMSE 0.06088
narrow belt degree 3 rank 16 condition 2202.76 train RMSE 0.00923 new directions RMSE 2.05049
```

![Figure 3](../../assets/render7/en/figure-03.png)

## When the solution is genuinely undetermined

If every camera lies exactly in the plane $z=0$, degree 3 provides only seven independent columns instead of sixteen. Maps containing a factor $z$ vanish; others become dependent. Low error on those cameras does not establish correct color from above. A hundred more cameras in the same plane do not fix rank. Different directions are needed, not just more photographs.

Across the full sphere, degree 3 coefficients describe broad, smooth changes. A narrow mirror-like highlight needs a richer model or higher degree with sufficient coverage. Directional color can also conceal errors in position, exposure or visibility. Full training compares identical held-out frames with fixed geometry and different SH degrees; improvement confined to training views indicates fitting the observations too closely. Geometry is known in this isolated experiment, making the appearance error visible separately.

```python
azimuth = np.arange(40)*2*np.pi/40
equator = np.column_stack([np.cos(azimuth),np.sin(azimuth),np.zeros(40)])
for ridge in [0,.02]:
    fit = ra.fit_sh(equator,known_color(equator),3,ridge=ridge)
    print('ridge:',ridge,'rank:',fit['rank'],'of 16; condition:',fit['condition'])
    print('north pole prediction / truth:',ra.evaluate_sh(fit['coefficients'],[0,0,1]), known_color(np.array([[0,0,1]]))[0])
```

```text
ridge: 0 rank: 7 of 16; condition: inf
north pole prediction / truth: [0.666667 0.566667 0.6     ] [0.8  0.4  0.35]
ridge: 0.02 rank: 7 of 16; condition: inf
north pole prediction / truth: [0.666203 0.566481 0.599722] [0.8  0.4  0.35]
```

## The same coefficients inside the S06 renderer

Color now enters the shared renderer rather than remaining a separate curve. The S06 scene keeps one spherical splat. The camera travels along an arc and always looks at its center. Distance is fixed at 4 units, as is splat scale. The footprint therefore keeps its central position and shape while SH color changes. Coefficients are stored in `sh_coefficients` in the same scene format.

At angle $\theta$, direction is $(\sin\theta,0,\cos\theta)$ and the camera is at $P-4d$. Rotation rows are the right, down and forward axes; the final row equals $d$. The center consequently projects to pixel $(4,3)$. At $\theta=0$, the splat's own red channel is $0.5+0.4\cdot0.488603=0.695441$. Opacity 0.5 blends it with white: $0.5\cdot0.695441+0.5\cdot1=0.847721$.

The teaching renderer limits SH color to 0–1 before compositing and preserves the raw value in the pixel ledger. This is an explicit choice for the scene's linear RGB. Original 3DGS clamps SH from below at zero, while the final image can be clipped separately. Matching coefficients therefore do not promise bitwise-identical renders outside the range. All colors in this example remain inside it.

```python
import render_scene as renderer
scene = renderer.manual_scene()
scene['splats'] = scene['splats'][:1]
scene['splats'][0]['scales'] = [.5,.5,.5]
scene['splats'][0]['sh_coefficients'] = coefficients.tolist()
fig, axes = plt.subplots(1,3,figsize=(10,3),constrained_layout=True)
for ax, angle_deg in zip(axes,[-50,0,50]):
    angle = np.deg2rad(angle_deg)
    sn, cs = np.sin(angle), np.cos(angle)
    direction = np.array([sn,0,cs])
    scene['camera']['center'] = (np.array([0,0,4])-4*direction).tolist()
    scene['camera']['world_to_camera'] = [[cs,0,-sn],[0,1,0],[sn,0,cs]]
    frame = renderer.render_image(scene)
    ax.imshow(frame['srgb'],interpolation='nearest')
    ax.set(title=f'{angle_deg} deg',xticks=[],yticks=[])
    print(angle_deg,'center linear RGB:',frame['linear'][3,4])
plt.show()

```

```text
-50 center linear RGB: [0.925101 0.75     0.75    ]
0 center linear RGB: [0.847721 0.75     0.75    ]
50 center linear RGB: [0.700526 0.75     0.75    ]
```

![Figure 4](../../assets/render7/en/figure-04.png)

## Two changed conditions

The splat becomes constantly blue with linear RGB $(0.1,0.2,0.9)$. Which coefficients change? What happens if an existing scene is read with a splat-to-camera direction instead?

<details><summary>Discussion</summary>

Only the three row-0 coefficients remain: approximately $(-1.417963,-1.063472,1.417963)$. Multiplication by 0.282095 followed by addition of 0.5 restores the color. To reverse the direction convention while preserving the physical appearance, all odd-degree coefficients change sign: rows 1–3 and 9–15. Even degrees stay unchanged. Reversing the vector alone moves appearance to the opposite side.

</details>

Fifty cameras lie in one plane and fitting error is almost zero. Does regularization change the observation rank or the selected solution?

<details><summary>Discussion</summary>

Data rank remains unchanged. The penalty favors a shorter coefficient vector among weakly constrained solutions. It may improve new views if that preference happens to suit the scene, but it does not measure color from above. A new direction remains a separate evaluation.

</details>
