[Jupyter notebook](../../notebooks/en/geometry-06.ipynb)


# G06. A straight grid through a distorting lens

An ideal camera projects a straight spatial line to a straight image line, unless it passes through the projection centre itself. A real lens can bend lines near the image edges. Rotating the camera or changing focal length cannot remove that curvature: another mapping is needed between the ray direction and the pixel.

This experiment uses a known synthetic grid and specified coefficients. It checks a model and its inverse; it does not calibrate a real lens. Estimating coefficients from photographs follows in the next part.

```python
%matplotlib inline
import math
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
np.set_printoptions(precision=6, suppress=True)
def label(ru,en):
    return en
```

## Radius is measured after division by depth

Let the normalized point be $x=0.4$, $y=0.3$. As in G04, these are the ratios $X/Z$ and $Y/Z$, not pixel coordinates. The squared radius from the optical axis is

```math
r^2=x^2+y^2=0.4^2+0.3^2=0.16+0.09=0.25.
```

Thus $r=\sqrt{0.25}=0.5$, and $r^4=(r^2)^2=0.25^2=0.0625$. All are dimensionless.

The radial part changes distance from the centre without changing the direction from that centre. Our model uses the multiplier

```math
a=1+k_1r^2+k_2r^4.
```

Coefficients $k_1=-0.2$ and $k_2=0.03$ are also dimensionless. The constant 1 preserves the original image when both coefficients vanish. Radius-dependent terms affect the edges more strongly while leaving the centre fixed:

```math
a=1-0.2\cdot0.25+0.03\cdot0.0625
=1-0.05+0.001875=0.951875.
```

The radial part alone would give $x_r=0.4\cdot0.951875=0.38075$ and $y_r=0.3\cdot0.951875=0.2855625$. The point moves towards the centre. With a small negative $k_1$ and the other coefficients zero, this produces barrel distortion; a positive value produces pincushion distortion. With mixed coefficients, the sign of $k_1$ alone no longer describes the entire image.

Inserting a radius measured in pixels would define a different model with different coefficients. Here the principal point and focal lengths are always removed first.

```python
coeff=np.array([-.2,.03,.001,-.002])  # k1, k2, p1, p2
def distortion_parts(x,y,coefficients):
    k1,k2,p1,p2=coefficients
    r2=x*x+y*y
    radial=1+k1*r2+k2*r2*r2
    tx=2*p1*x*y+p2*(r2+2*x*x)
    ty=p1*(r2+2*y*y)+2*p2*x*y
    return radial,tx,ty
def distort(x,y,coefficients):
    a,tx,ty=distortion_parts(x,y,coefficients)
    return x*a+tx,y*a+ty
x,y=.4,.3
radial,tx,ty=distortion_parts(x,y,coeff)
print("r2:",x*x+y*y,"radial:",radial)
```

```text
r2: 0.25 radial: 0.9518749999999999
```

## An asymmetric addition

Small misalignment of lens elements can produce tangential distortion. The Brown model represents it with two additions controlled by $p_1,p_2$:

```math
\begin{aligned}
t_x&=2p_1xy+p_2(r^2+2x^2),\\
t_y&=p_1(r^2+2y^2)+2p_2xy,\\
x_d&=xa+t_x,\qquad y_d=ya+t_y.
\end{aligned}
```

Subscript $d$ marks distorted coordinates. Here $t_x,t_y$ are not the camera translation from G03: they are position-dependent local additions. Coefficients $p_1=0.001$, $p_2=-0.002$ are dimensionless. Every contribution can be traced:

```math
\begin{aligned}
t_x&=2\cdot0.001\cdot0.4\cdot0.3
-0.002(0.25+2\cdot0.16)\\
&=0.00024-0.00114=-0.0009,\\
t_y&=0.001(0.25+2\cdot0.09)
+2(-0.002)\cdot0.4\cdot0.3\\
&=0.00043-0.00048=-0.00005,\\
x_d&=0.38075-0.0009=0.37985,\\
y_d&=0.2855625-0.00005=0.2855125.
\end{aligned}
```

Only then are normalized coordinates converted to pixels. For an $800\times600$ image with $f_x=f_y=800$ and $(c_x,c_y)=(399.5,299.5)$:

```math
\begin{aligned}
u_d&=800\cdot0.37985+399.5=303.88+399.5=703.38,\\
v_d&=800\cdot0.2855125+299.5=228.41+299.5=527.91.
\end{aligned}
```

Without distortion the point would be at $(719.5,539.5)$. Its displacement is $(-16.12,-11.59)$ pixels. The displacement varies across the frame, so one constant image translation cannot correct it.

The model approximates a lens's behaviour. Focal length alone does not determine these coefficients; observations are needed to estimate them. Variants include $k_3r^6$ and other terms, but the additional coefficients are zero in this experiment.

```python
xd,yd=distort(x,y,coeff)
print("Tangential:",tx,ty,"distorted:",xd,yd)
print("Pixel:",800*xd+399.5,800*yd+299.5)
np.testing.assert_allclose([xd,yd],[.37985,.2855125])
fig,ax=plt.subplots(figsize=(8,6))
for fixed in np.linspace(-.35,.35,9):
    u=np.linspace(-.48,.48,121)
    dx,dy=distort(u,np.full_like(u,fixed),coeff)
    ax.plot(800*dx+399.5,800*dy+299.5,color="#26a69a")
for fixed in np.linspace(-.45,.45,11):
    v=np.linspace(-.35,.35,121)
    dx,dy=distort(np.full_like(v,fixed),v,coeff)
    ax.plot(800*dx+399.5,800*dy+299.5,color="#26a69a")
ax.plot([719.5,703.38],[539.5,527.91],"-o",color="#ef6c00")
ax.set(xlim=(-.5,799.5),ylim=(599.5,-.5),xlabel="u (px)",ylabel="v (px)")
ax.set_aspect("equal");display(fig);plt.close(fig)
```

```text
Tangential: -0.0009000000000000002 -5.000000000000002e-05 distorted: 0.37984999999999997 0.28551249999999995
Pixel: 703.38 527.91
```

![Figure 1](../../assets/geometry6/en/figure-01.png)

## Bringing a distorted point back

A measured pixel supplies $x_d,y_d$, while the unknowns are $x,y$. Reversing the coefficient signs does not undo the model: its radius was evaluated at the **undistorted** point, which is still unknown.

The equation $x_d=xa+t_x$ can be rearranged as $x=(x_d-t_x)/a$, but $a,t_x$ themselves depend on $x,y$. The initial estimate is therefore $(x_d,y_d)$, followed by familiar operations:
1. The current estimate gives $r^2,a,t_x,t_y$.
2. Subtracting those tangential additions from the **original observation** gives the numerator.
3. Division by the current radial multiplier gives the next estimate.

```math
x_{n+1}=\frac{x_d-t_x(x_n,y_n)}{a(x_n,y_n)},\qquad
y_{n+1}=\frac{y_d-t_y(x_n,y_n)}{a(x_n,y_n)}.
```

Index $n$ counts repetitions, not spatial coordinates. Both new coordinates use the same previous pair. Starting from $(0.37985,0.2855125)$, the code below prints each part of the first iteration and the subsequent estimates.

The first repetition gives $r_0^2=0.2258034102$, $a_0=0.9563689334$, $t_{x,0}=-0.0008118471$, and $t_{y,0}=-0.0000449695$. Substitution gives:

```math
\begin{aligned}
x_1&=\frac{0.37985+0.0008118471}{0.9563689334}\\
   &\approx0.3980282439,\\
y_1&=\frac{0.2855125+0.0000449695}{0.9563689334}\\
   &\approx0.2985850539.
\end{aligned}
```

This is closer to $(0.4,0.3)$, but not there yet.

A small change between estimates is not sufficient evidence. The recovered point passes through the forward model again. The pixel residual is the length of the difference between predicted and observed pixels. A residual above a chosen tolerance, such as 0.001 pixel, leaves the result unconfirmed. Even a small residual does not prove uniqueness.

This fixed-point method is suitable for moderate distortion over a checked region. Division by nearly zero $a$, growing numbers, or a large residual signals failure. More robust methods need derivatives, introduced later.

```python
def inverse_distortion(xd,yd,coefficients,iterations=30):
    x=np.array(xd,dtype=float,copy=True);y=np.array(yd,dtype=float,copy=True)
    for _ in range(iterations):
        a,tx,ty=distortion_parts(x,y,coefficients)
        safe=np.abs(a)>1e-12
        x_new=np.divide(xd-tx,a,out=np.full_like(x,np.nan),where=safe)
        y_new=np.divide(yd-ty,a,out=np.full_like(y,np.nan),where=safe)
        x,y=x_new,y_new
    px,py=distort(x,y,coefficients)
    residual=np.sqrt((px-xd)**2+(py-yd)**2)
    return x,y,residual
a0,tx0,ty0=distortion_parts(xd,yd,coeff)
print("First iteration: a,tx,ty:",a0,tx0,ty0)
print("First estimate:",(xd-tx0)/a0,(yd-ty0)/a0)
for n in [1,2,3,5,10,30]:
    recovered_x,recovered_y,res=inverse_distortion(xd,yd,coeff,n)
    print(n,float(recovered_x),float(recovered_y),"residual px:",800*float(res))
np.testing.assert_allclose([recovered_x,recovered_y],[.4,.3],atol=1e-10)
```

```text
First iteration: a,tx,ty: 0.9563689333698957 -0.0008118470640624996 -4.496950703125006e-05
First estimate: 0.39802824389406793 0.2985850538879705
1 0.39802824389406793 0.2985850538879705 residual px: 1.6638441813974951
2 0.39980257577392775 0.2998583527137293 residual px: 0.16647132339731394
3 0.39998018886410536 0.29998578622898503 residual px: 0.016703837269856185
5 0.3999998004144009 0.29999985680486274 residual px: 0.00016828000990109625
10 0.3999999999979666 0.29999999999854104 residual px: 1.7144424574426478e-09
30 0.4 0.3 residual px: 0.0
```

## When the inverse has more than one answer

Strong coefficients can fold the mapping over itself. With $k_1=-1$, all other coefficients zero, and $y=0$, the mapping becomes $x_d=x(1-x^2)$. For $x=0.9$, it gives $x_d=0.9(1-0.81)=0.171$. A smaller positive point near 0.1765 also gives approximately 0.171.

The graph rises and then falls. One observation intersects it twice. An iteration starting near 0.171 converges to the nearer solution and fails to recover the original 0.9. Increasing the iteration count indefinitely cannot fix this. The model has lost uniqueness outside its useful region. The remedy is a restricted domain, a suitable model, and calibration checks, especially at the edges.

The moderate example below constructs images only where the inverse residual is small and source coordinates exist.

```python
strong=np.array([-1.,0,0,0])
observed=distort(.9,0.,strong)[0]
recovered,_,res=inverse_distortion(observed,0.,strong)
print("Original:",.9,"observed:",observed,"recovered:",float(recovered),"residual:",float(res))
xx=np.linspace(0,1,250)
fig,ax=plt.subplots(figsize=(7,4))
ax.plot(xx,xx*(1-xx*xx),color="#26a69a")
ax.axhline(observed,color="#ef6c00",linestyle="--")
ax.scatter([.9,float(recovered)],[observed,observed],color="#7e57c2")
ax.set(xlabel=label("Идеальная x","Ideal x"),ylabel=label("Искажённая x","Distorted x"));ax.grid(alpha=.2)
display(fig);plt.close(fig)
```

```text
Original: 0.9 observed: 0.17099999999999996 recovered: 0.17649820430708335 residual: 0.0
```

![Figure 2](../../assets/geometry6/en/figure-02.png)

## Correcting a point and correcting an image use different directions

A measured point needs the inverse model: distorted coordinates → ideal coordinates. For a whole corrected image, however, it is easier to visit **output** pixels and find where their colours come from. Scattering source pixels instead can leave holes and overlaps.

For an output pixel $(u,v)$:
1. The **output** ideal-camera parameters give $x=(u-c_x)/f_x$, $y=(v-c_y)/f_y$.
2. The forward model produces $x_d,y_d$.
3. The **input** camera parameters produce source address $(u_d,v_d)$ in the distorted image.
4. Colour is sampled at that address.

Both intrinsic matrices are identical here. Output position $(719.5,539.5)$ reads from source position $(703.38,527.91)$. Image correction uses **forward** distortion, even though the operation is called correction. It searches backwards for each output pixel's source.

The source usually lies between four pixels. Bilinear interpolation blends horizontally and then vertically. For $(u_d,v_d)=(10.25,20.5)$, the upper-left neighbour has centre $(10,20)$, with fractional parts $a=0.25$, $b=0.5$. Suppose the four values, reading across the top and then bottom rows, are $10,20,30,40$:

```math
\begin{aligned}
I_{\mathrm{top}}&=(1-a)10+a20=0.75\cdot10+0.25\cdot20=12.5,\\
I_{\mathrm{bottom}}&=(1-a)30+a40=22.5+10=32.5,\\
I&=(1-b)12.5+b32.5=6.25+16.25=22.5.
\end{aligned}
```

Equivalently, four weights give

```math
\begin{aligned}
I&=0.375\cdot10+0.125\cdot20\\
 &\quad+0.375\cdot30+0.125\cdot40\\
 &=3.75+2.5+11.25+5=22.5.
\end{aligned}
```

Here $I$ is the intensity at the selected location between samples.  The weights are nonnegative and sum to 1. RGB repeats this operation separately per channel. Interpolation blends available values; it cannot recover lost detail.

```python
a,b=.25,.5
weights=np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
print("Weights:",weights,"sum:",weights.sum(),"value:",weights@np.array([10,20,30,40]))
def bilinear(image,u,v):
    height,width=image.shape
    finite=np.isfinite(u)&np.isfinite(v)
    # Coordinates outside the source are masked, not wrapped around.
    valid=finite&(u>=0)&(u<=width-1)&(v>=0)&(v<=height-1)
    safe_u=np.where(valid,u,0);safe_v=np.where(valid,v,0)
    x0=np.floor(safe_u).astype(int);y0=np.floor(safe_v).astype(int)
    x1=np.minimum(x0+1,width-1);y1=np.minimum(y0+1,height-1)
    a=safe_u-x0;b=safe_v-y0
    result=(1-a)*(1-b)*image[y0,x0]+a*(1-b)*image[y0,x1]
    result+=(1-a)*b*image[y1,x0]+a*b*image[y1,x1]
    return np.where(valid,result,0.),valid
```

```text
Weights: [0.375 0.125 0.375 0.125] sum: 1.0 value: 22.5
```

## A grid goes through the model and back

In an image array, the first index is row $v$ and the second is column $u$: `image[v,u]`. The `meshgrid` call below creates two equally sized tables: one stores each pixel's column and the other its row. The preceding formulas then apply to every entry at once.

Creating a synthetic distorted input requires a backward lookup in the ideal grid: the model is inverted at each distorted address. This only constructs the test input. A real photograph already exists and needs no such synthesis stage.

The ideal output then uses the forward model and bilinear sampling of the distorted input. Two interpolation passes introduce some blur even with exact coefficients. Black regions indicate missing valid source data, not a recovered scene colour. Error is compared only where all four source neighbours were known.

```python
width,height=800,600
fx=fy=800.;cx=399.5;cy=299.5
U,V=np.meshgrid(np.arange(width,dtype=float),np.arange(height,dtype=float))
ideal=np.where((U%64<3)|(V%60<3),.15,.9)
xn,yn=(U-cx)/fx,(V-cy)/fy
source_x,source_y,inverse_res=inverse_distortion(xn,yn,coeff)
distorted,observed_valid=bilinear(ideal,fx*source_x+cx,fy*source_y+cy)
observed_valid &= inverse_res*max(fx,fy)<.001
distorted=np.where(observed_valid,distorted,0)
lookup_x,lookup_y=distort(xn,yn,coeff)
lookup_u,lookup_v=fx*lookup_x+cx,fy*lookup_y+cy
corrected,inside=bilinear(distorted,lookup_u,lookup_v)
coverage,_=bilinear(observed_valid.astype(float),lookup_u,lookup_v)
valid=inside&(coverage>1-1e-12)
corrected=np.where(valid,corrected,0)
error=np.mean(np.abs(corrected[valid]-ideal[valid]))
print("Valid output fraction:",valid.mean(),"mean absolute intensity error:",error)
fig,axes=plt.subplots(1,3,figsize=(15,5))
titles=["Ideal grid","Distorted input","Corrected output"]
if 'en'=="ru":titles=["Идеальная сетка","Искажённый вход","Исправленный выход"]
for ax,img,title in zip(axes,[ideal,distorted,corrected],titles):
    ax.imshow(img,cmap="gray",vmin=0,vmax=1)
    ax.set_title(title);ax.set(xlabel="u (px)",ylabel="v (px)")
fig.tight_layout();display(fig);plt.close(fig)
```

```text
Valid output fraction: 0.9933520833333334 mean absolute intensity error: 0.01479352658228404
```

![Figure 3](../../assets/geometry6/en/figure-03.png)

## A different file size does not mean a different lens

Cropping and resizing change $K$ using the rules from G04. Normalized coefficients remain valid if the optics and the model remain unchanged. Halving our image gives $f'_x=f'_y=400$, $c'_x=199.5$, $c'_y=149.5$. The same distorted point has $u'_d=400\cdot0.37985+199.5=351.44$ and $v'_d=400\cdot0.2855125+149.5=263.705$. The resize rule also gives $(703.38+0.5)/2-0.5=351.44$.

Changing focus, zoom, lens, or built-in image correction is more than changing an array's dimensions. Old coefficients are not automatically valid. A strong fisheye also needs a suitable model, rather than indefinitely larger coefficients in this approximation.

<details>
<summary>A changed experiment: positive radial distortion alone</summary>

With $k_1=0.2$ and $k_2=p_1=p_2=0$, the same point has $a=1+0.2\cdot0.25=1.05$. Thus $(x_d,y_d)=(0.42,0.315)$, giving pixel $(735.5,551.5)$. The offset from the ideal position is $(16,12)$ pixels outwards. At $x=y=0$, all additions vanish for any finite coefficients in this model.

</details>

The model and its applicability are described in [OpenCV's calibration documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html). Our code uses the same four-coefficient order: $k_1,k_2,p_1,p_2$.

The world-point-to-pixel chain now includes pose, perspective, distortion, and intrinsics. The next part uses a known target to estimate these parameters from observations. A close fit on those same points will not yet be a sufficient camera check.

```python
positive=distort(.4,.3,np.array([.2,0,0,0]))
print("Positive radial pixel:",800*np.array(positive)+[399.5,299.5])
np.testing.assert_allclose(800*np.array(positive)+[399.5,299.5],[735.5,551.5])
original_pixel=800*np.array([xd,yd])+[399.5,299.5]
new_pixel=400*np.array([xd,yd])+[199.5,149.5]
np.testing.assert_allclose((original_pixel+.5)*.5-.5,new_pixel)
```

```text
Positive radial pixel: [735.5 551.5]
```
