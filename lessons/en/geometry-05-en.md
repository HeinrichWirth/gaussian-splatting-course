[Jupyter notebook](../../notebooks/en/geometry-05.ipynb)


# G05. One pixel gives a ray; two views give depth

A point appears at image coordinates $(u,v)=(379.5,259.5)$. The intrinsics are known: $f_x=f_y=800$, $c_x=319.5$, $c_y=239.5$ pixels. Its direction can be recovered. One photograph cannot determine its distance along that direction.

This lesson starts with **known** cameras. Their positions are not automatically recovered from the photographs. Two parallel cameras with a known separation reveal how depth appears without hiding the calculation inside a solver.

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

## Undo two operations

G04 used $u=f_xx+c_x$. Subtracting $c_x$ and then dividing by $f_x$ reverses it. The vertical calculation is the same:

```math
x=\frac{379.5-319.5}{800}=\frac{60}{800}=0.075,\qquad
y=\frac{259.5-239.5}{800}=\frac{20}{800}=0.025.
```

Pixels cancel, leaving dimensionless numbers. A camera-space direction is $r_c=(0.075,0.025,1)$. Its last component equals 1 because of our chosen scale for the direction, not because the object is one metre away.

At any positive depth $Z$, point $P_c=Zr_c$ projects to the same pixel. For example, $Z=2$ m gives $(0.15,0.05,2)$ m, while $Z=4$ m gives $(0.3,0.1,4)$ m.

For a camera with centre $C$ and orientation $R_{cw}$, the world ray is

```math
P_w(Z)=C+Z\,R_{cw}r_c,\qquad Z>0.
```

The direction is rotated first, then the world centre is added. The inverse intrinsic matrix produces the same $r_c$ from $(u,v,1)$, but the subtraction and division above expose the entire operation.

```python
fx=fy=800.;cx=319.5;cy=239.5
uv_left=np.array([379.5,259.5])
ray_left=np.array([(uv_left[0]-cx)/fx,(uv_left[1]-cy)/fy,1.])
def project_point(point,centre):
    q=np.asarray(point)-np.asarray(centre)
    if q[2]<=0:
        raise ValueError("Point is not in front")
    return np.array([fx*q[0]/q[2]+cx,fy*q[1]/q[2]+cy])
for depth in [2.,4.,8.]:
    point=depth*ray_left
    print("Depth",depth,"point",point,"pixel",project_point(point,[0,0,0]))
```

```text
Depth 2.0 point [0.15 0.05 2.  ] pixel [379.5 259.5]
Depth 4.0 point [0.3 0.1 4. ] pixel [379.5 259.5]
Depth 8.0 point [0.6 0.2 8. ] pixel [379.5 259.5]
```

## Depth and ray length

$Z$ measures forward displacement along the camera axis. Distance to the point follows the slanted ray. The direction has length

```math
\|r_c\|=\sqrt{0.075^2+0.025^2+1}
=\sqrt{0.005625+0.000625+1}
=\sqrt{1.00625}\approx1.003120.
```

At $Z=4$ m, distance is therefore $L=4\cdot1.003120\approx4.012481$ m. A parameter measured in metres **along the ray** requires a unit direction: $\hat r_c=r_c/\|r_c\|$. Then $P_w(L)=C+L\,R_{cw}\hat r_c$. The two forms describe the same ray, but replacing $Z$ with $L$ without changing the direction produces a different point.

```python
ray_length=np.sqrt(np.dot(ray_left,ray_left))
unit_ray=ray_left/ray_length
distance=4*ray_length
print("Ray length:",ray_length,"distance (m):",distance)
np.testing.assert_allclose(distance*unit_ray,4*ray_left)
```

```text
Ray length: 1.003120132386944 distance (m): 4.012480529547776
```

## The second camera removes the extra possibilities

The left camera is at $(0,0,0)$ m and the right camera at $(0.2,0,0)$ m. Their centre separation is the baseline: $b=0.2$ m. Their axes are parallel and their orientations identical. Intrinsics also match, and lens distortion is absent for now.

For point $P=(0.3,0.1,4)$ m, the left camera measures a horizontal displacement of 0.3 m and the right measures $0.3-0.2=0.1$ m:

```math
\begin{aligned}
u_L&=800\cdot0.3/4+319.5=379.5,\\
u_R&=800\cdot0.1/4+319.5=339.5.
\end{aligned}
```

Vertical coordinates agree: $v_L=v_R=800\cdot0.1/4+239.5=259.5$. The horizontal difference is called disparity:

```math
d=u_L-u_R=379.5-339.5=40\ \text{pixels}.
```

These observations must refer to **the same object point** in both images. Inserting a random similar-looking feature does not turn its numbers into valid geometry.

Subtracting the projections removes the principal point and the unknown horizontal position:

```math
\begin{aligned}
d&=\left(f_x\frac{X}{Z}+c_x\right)
-\left(f_x\frac{X-b}{Z}+c_x\right)\\
&=f_x\frac{X-X+b}{Z}=\frac{f_xb}{Z}.
\end{aligned}
```

Multiplying by $Z$ gives $dZ=f_xb$, and dividing by nonzero $d$ gives

```math
Z=\frac{f_xb}{d}=\frac{800\cdot0.2}{40}=\frac{160}{40}=4\ \text{m}.
```

Pixels cancel between numerator and denominator; metres remain. The left ray supplies the other coordinates: $X=0.075\cdot4=0.3$ m and $Y=0.025\cdot4=0.1$ m. The right ray starts elsewhere and has direction $(0.025,0.025,1)$; depth 4 m brings it to the same point.

```python
baseline=.2
left=np.array([0.,0,0]);right=np.array([baseline,0,0])
point=np.array([.3,.1,4.])
ul=project_point(point,left);ur=project_point(point,right)
disparity=ul[0]-ur[0]
depth=fx*baseline/disparity
reconstructed=left+depth*ray_left
ray_right=np.array([(ur[0]-cx)/fx,(ur[1]-cy)/fy,1.])
print("Pixels:",ul,ur,"disparity:",disparity,"depth:",depth)
np.testing.assert_allclose(reconstructed,point)
np.testing.assert_allclose(right+depth*ray_right,point)
fig,ax=plt.subplots(figsize=(8,5))
for centre,ray,color,ray_name in [(left,ray_left,"#26a69a","L"),(right,ray_right,"#ef6c00","R")]:
    endpoint=centre+5*ray
    ax.plot([centre[0],endpoint[0]],[centre[2],endpoint[2]],color=color,label=ray_name)
    ax.scatter([centre[0]],[centre[2]],color=color)
ax.scatter([point[0]],[point[2]],color="#7e57c2",s=60)
ax.set(xlabel=label("мировая X (м)","world X (m)"),ylabel=label("мировая Z (м)","world Z (m)"),title=label("Известные параллельные камеры","Known parallel cameras"))
ax.grid(alpha=.2);ax.legend()
display(fig);plt.close(fig)
```

```text
Pixels: [379.5 259.5] [339.5 259.5] disparity: 40.0 depth: 4.0
```

![Figure 1](../../assets/geometry5/en/figure-01.png)

## One pixel of error means different distances

If measured disparity is one pixel larger, depth is $160/41\approx3.902439$ m. If it is one pixel smaller, depth is $160/39\approx4.102564$ m. Equal pixel errors do not produce symmetric depth errors because the formula divides by disparity.

At 20 m, disparity is only $160/20=8$ pixels. A one-pixel error gives $160/9\approx17.777778$ m or $160/7\approx22.857143$ m. Distant points are much more sensitive to inaccurate matches.

A zero baseline means coincident camera centres. Different orientations can expose new viewing directions, but cannot supply rays from different positions. With a nonzero baseline and zero disparity, this model reaches only the infinite-depth limit. Negative disparity under our camera ordering does not describe a point in front: camera order, matching, or the assumptions may be wrong.

Real cameras with different orientations generally do not share image rows. Even after geometric rectification, noise can produce $v_L\ne v_R$: the two rays pass near each other rather than meeting exactly. The horizontal formula is then a special approximation, not a general solution for two observations. Finding a point with the smallest combined error comes with least squares in M04 and general triangulation.

```python
print("Depth at disparity 39,40,41:",[fx*baseline/d for d in [39,40,41]])
print("Depth at disparity 7,8,9:",[fx*baseline/d for d in [7,8,9]])
ds=np.linspace(3,80,250)
fig,ax=plt.subplots(figsize=(7,4))
ax.plot(ds,fx*baseline/ds,color="#26a69a")
ax.scatter([8,40],[20,4],color="#ef6c00")
ax.set(xlabel=label("Диспаратность (пикс.)","Disparity (px)"),ylabel=label("Глубина (м)","Depth (m)"),ylim=(0,55))
ax.grid(alpha=.2);display(fig);plt.close(fig)
```

```text
Depth at disparity 39,40,41: [4.102564102564102, 4.0, 3.902439024390244]
Depth at disparity 7,8,9: [22.857142857142858, 20.0, 17.77777777777778]
```

![Figure 2](../../assets/geometry5/en/figure-02.png)

## Why photographs do not supply metres on their own

Doubling the point and both camera positions doubles $X,Y,Z,b$. The scale cancels between numerator and denominator in projection: $800(0.6/8)+319.5=379.5$. Disparity stays at 40 pixels, although depth is now 8 m and the baseline is 0.4 m.

This is global scale ambiguity. Images preserve size ratios, but metres require an external measurement: a known baseline, target size, or another reference. Our 0.2 m baseline supplied that reference.

<details>
<summary>A changed example: a 0.1 m baseline</summary>

For the same point, the right centre is now $(0.1,0,0)$ m. Its projection is $800(0.3-0.1)/4+319.5=359.5$, giving disparity $379.5-359.5=20$ pixels. The updated formula returns $800\cdot0.1/20=4$ m. Inserting the old 0.2 m baseline would incorrectly return 8 m. A one-pixel error now matters more: $80/19\approx4.210526$ m and $80/21\approx3.809524$ m.

</details>

The next layer accounts for lens distortion: [G06](geometry-06-en.md). Before cameras are estimated from photographs, that layer needs to be modelled or excluded for a justified reason.

```python
for factor in [1.,2.,.5]:
    scaled_point=point*factor
    pixels=[project_point(scaled_point,c*factor) for c in [left,right]]
    print("Scale:",factor,"pixels:",pixels)
    np.testing.assert_allclose(pixels,[ul,ur])
small_right=np.array([.1,0,0])
small_ur=project_point(point,small_right)
np.testing.assert_allclose(fx*.1/(ul[0]-small_ur[0]),4.)
```

```text
Scale: 1.0 pixels: [array([379.5, 259.5]), array([339.5, 259.5])]
Scale: 2.0 pixels: [array([379.5, 259.5]), array([339.5, 259.5])]
Scale: 0.5 pixels: [array([379.5, 259.5]), array([339.5, 259.5])]
```
