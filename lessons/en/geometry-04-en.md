[Jupyter notebook](../../notebooks/en/geometry-04.ipynb)


# G04. How a metre becomes a pixel

The camera already knows the point's position relative to the lens: $(X,Y,Z)=(1,0.5,4)$ m. A photograph contains no metres, only columns and rows. Division by depth and the image parameters connect these two descriptions.

The model is ideal for now: one projection centre, straight rays, and no lens distortion. Exposure and blur from chapter C remain physically important, but they do not change this geometric description of position.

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

## Two similar triangles

Viewed from the side, the ray forms a large triangle with sides $X$ and $Z$. At a virtual plane $f$ metres in front of the camera, it forms a smaller triangle with sides $x_s$ and $f$. Equal angles give equal side ratios:

```math
\frac{x_s}{f}=\frac{X}{Z},\qquad x_s=f\frac{X}{Z}.
```

A real sensor behind a pinhole receives an inverted image. Geometry is easier on a virtual plane in front: right stays right and down stays down. This is a coordinate convention, not a different lens.

First, the plane's size can be removed. Normalized coordinates are

```math
x=\frac{X}{Z}=\frac{1}{4}=0.25,\qquad
y=\frac{Y}{Z}=\frac{0.5}{4}=0.125.
```

Metres cancel, leaving dimensionless $x,y$. They describe a ray direction: a horizontal step of 0.25 for each unit forward. At a depth of 8 m, the same ray passes through $(2,1,8)$ m.

Division by zero depth is undefined. Negative depth puts the point behind the camera. Therefore, $Z>0$ is checked before division. Very small positive depth can produce enormous coordinates; a computation can use an explicit near limit such as 0.001 m.

```python
Pc=np.array([1.,.5,4.])
normalized=Pc[:2]/Pc[2]
print("Normalized coordinates:",normalized)
fig,ax=plt.subplots(figsize=(7,4))
ax.plot([0,4],[0,1],color="#26a69a",label=label("луч","ray"))
ax.plot([1,1],[0,.25],color="#ef6c00",linewidth=3,label=label("виртуальная плоскость","virtual plane"))
ax.plot([0,4,4],[0,0,1],"--",color="#90a4ae")
ax.scatter([1,4],[.25,1])
ax.set(xlabel="Z (m)",ylabel="X (m)",xlim=(-.2,4.4),ylim=(-.1,1.2))
ax.grid(alpha=.2);ax.legend()
display(fig);plt.close(fig)
```

```text
Normalized coordinates: [0.25  0.125]
```

![Figure 1](../../assets/geometry4/en/figure-01.png)

## Four intrinsic parameters

Focal length in pixels describes how far a projection moves when its normalized coordinate changes by one. $f_x$ applies to columns and $f_y$ to rows; both are positive. For a 45 mm focal length, a 36 mm sensor width, and 640 image columns, horizontal pixel pitch is $36/640=0.05625$ mm. Thus $f_x=45/0.05625=800$ pixels. Square pixel spacing also gives $f_y=800$; otherwise it needs its own calculation.

The principal point $(c_x,c_y)$ is where the optical axis reaches the image. Its coordinates are measured in pixels and need not equal the image centre. Here the image is $640\times480$, with the principal point at the geometric centre: $(319.5,239.5)$.

```math
\begin{aligned}
u&=f_xx+c_x=800\cdot0.25+319.5=519.5,\\
v&=f_yy+c_y=800\cdot0.125+239.5=339.5.
\end{aligned}
```

$u$ increases rightward and $v$ downward. The result lies between pixel centres, which is normal: projection is continuous.

Pixel centres have integer coordinates: 0 through 639 horizontally and 0 through 479 vertically. The image's outer edges are at -0.5 and 639.5, and at -0.5 and 479.5. This lesson tests frame membership using $-0.5\le u<639.5$ and $-0.5\le v<479.5$. That differs from requiring an integer pixel centre at the projected position. Interpolation near an edge also needs its own rule for missing neighbours.

Changing only $f_y$ from 800 to 820 gives $v=820\cdot0.125+239.5=342$. The horizontal coordinate stays 519.5. One number called “focal length” cannot always replace both parameters.

```python
K=np.array([[800.,0,319.5],[0,800.,239.5],[0,0,1.]])
def project(point,intrinsics,near=.001):
    X,Y,Z=point
    if Z<near:
        return None
    fx,fy,cx,cy=intrinsics
    return np.array([fx*X/Z+cx,fy*Y/Z+cy])
intrinsics=[800.,800.,319.5,239.5]
uv=project(Pc,intrinsics)
print("Pixel coordinates:",uv)
fig,ax=plt.subplots(figsize=(8,6))
ax.axvline(intrinsics[2],color="#90a4ae",linestyle="--")
ax.axhline(intrinsics[3],color="#90a4ae",linestyle="--")
ax.plot([intrinsics[2],uv[0]],[intrinsics[3],uv[1]],color="#26a69a")
ax.scatter([uv[0]],[uv[1]],s=80,color="#ef6c00")
ax.text(uv[0]-100,uv[1]+25,f"({uv[0]:.1f}, {uv[1]:.1f})",fontsize=13)
ax.set(xlim=(-.5,639.5),ylim=(479.5,-.5),xlabel="u (px)",ylabel="v (px)")
ax.set_aspect("equal");ax.grid(alpha=.2)
display(fig);plt.close(fig)
```

```text
Pixel coordinates: [519.5 339.5]
```

![Figure 2](../../assets/geometry4/en/figure-02.png)

## The same projection in one matrix

The four parameters form the intrinsic matrix $K$:

```math
K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}.
```

The zeros mean that the horizontal direction is not mixed into the vertical one in this model. A more general model can include a skew parameter; here it is explicitly zero.

Multiplication produces an **intermediate** column, not pixels yet:

```math
K\begin{bmatrix}1\\0.5\\4\end{bmatrix}
=\begin{bmatrix}800\cdot1+319.5\cdot4\\800\cdot0.5+239.5\cdot4\\4\end{bmatrix}
=\begin{bmatrix}2078\\1358\\4\end{bmatrix}.
```

The first two entries have units of pixel·metre, while the last has units of metre. Dividing the first two by the third gives $(2078/4,1358/4)=(519.5,339.5)$ pixels. Matrix multiplication does not perform this additional division.

Together with G03, the sequence is explicit: world address → subtract $C$ → multiply by $R_{cw}^T$ → check depth → divide by depth → scale by $f_x,f_y$ and shift by $c_x,c_y$.

```python
intermediate=K@Pc
print("Before division:",intermediate)
np.testing.assert_allclose(intermediate[:2]/intermediate[2],uv)
print("fy=820:",project(Pc,[800.,820.,319.5,239.5]))
for point in [[1,.5,0],[1,.5,-4],[10,.5,4]]:
    result=project(point,intrinsics)
    inside=result is not None and -.5<=result[0]<639.5 and -.5<=result[1]<479.5
    print(point,"projection:",result,"inside:",inside)
```

```text
Before division: [2078. 1358.    4.]
fy=820: [519.5 342. ]
[1, 0.5, 0] projection: None inside: False
[1, 0.5, -4] projection: None inside: False
[10, 0.5, 4] projection: [2319.5  339.5] inside: False
```

## Cropping changes the origin

Cropping removes 80 columns from the left and 40 rows from the top, leaving $480\times400$. Ray angles and pixel spacing stay the same. Thus $f_x,f_y$ stay fixed while coordinates shift:

```math
\begin{aligned}
u_{\mathrm{crop}}&=519.5-80=439.5,\\
v_{\mathrm{crop}}&=339.5-40=299.5,\\
c_{x,\mathrm{crop}}&=319.5-80=239.5,\\
c_{y,\mathrm{crop}}&=239.5-40=199.5.
\end{aligned}
```

The cropped image is then reduced by half: $480\times400\rightarrow240\times200$. The scales $s_x=s_y=0.5$ are dimensionless. This course uses resizing that aligns the **outer edges** of the images. With integer pixel centres, its rule is

```math
u'=(u_{\mathrm{crop}}+0.5)s_x-0.5.
```

Adding 0.5 moves the origin from the first pixel centre to the left edge. Scaling changes the distance from that edge. Subtracting 0.5 restores the origin at the new first pixel centre. For the point:

```math
u'=(439.5+0.5)\cdot0.5-0.5=220-0.5=219.5,
```

and $v'=(299.5+0.5)\cdot0.5-0.5=149.5$. The principal point follows the same operation: $c'_x=119.5$, $c'_y=99.5$. Focal lengths become $f'_x=f'_y=400$ pixels. Projection confirms the result: $400\cdot0.25+119.5=219.5$.

Simply using $u'=0.5u$ would give 219.75. The 0.25-pixel difference is small but systematic. Other conventions exist, such as keeping every second pixel centre; those require different transformations. The name resize does not define the geometry by itself.

With different $s_x,s_y$, each row of parameters uses its own scale. Resizing before cropping also requires expressing crop offsets in the new pixels.

```python
offset=np.array([80.,40.]);scale=np.array([.5,.5])
cropped_uv=uv-offset
cropped_c=np.array(intrinsics[2:])-offset
resized_uv=(cropped_uv+.5)*scale-.5
resized_c=(cropped_c+.5)*scale-.5
new_K=np.r_[np.array(intrinsics[:2])*scale,resized_c]
print("Cropped:",cropped_uv,"resized:",resized_uv,"intrinsics:",new_K)
np.testing.assert_allclose(project(Pc,new_K),resized_uv)
fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,size,point,centre in zip(axes,[(640,480),(480,400),(240,200)],
                              [uv,cropped_uv,resized_uv],[intrinsics[2:],cropped_c,resized_c]):
    w,h=size
    ax.scatter(*point,color="#ef6c00",s=50);ax.scatter(*centre,color="#26a69a",marker="+")
    ax.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5),title=f"{w} × {h}",xlabel="u (px)",ylabel="v (px)")
    ax.set_aspect("equal");ax.grid(alpha=.2)
fig.tight_layout();display(fig);plt.close(fig)
```

```text
Cropped: [439.5 299.5] resized: [219.5 149.5] intrinsics: [400.  400.  119.5  99.5]
```

![Figure 3](../../assets/geometry4/en/figure-03.png)

## A longer lens or a closer camera

Two points lie $X=1$ m to the right, at depths of 4 and 8 m. With $f_x=800$, their offsets from the principal point are 200 and 100 pixels. Doubling $f_x$ doubles both offsets: 400 and 200.

Moving the camera forward by 2 m changes their depths to 2 and 6 m. The offsets become 400 and approximately 133.33 pixels. The near point matches the longer-lens result; the far point does not. Their relative arrangement changes. This is one reason a new viewpoint carries depth information.

<details>
<summary>A changed example</summary>

Point $(0,0,2)$ m always projects to the principal point. After our crop and resize this is $(119.5,99.5)$, not the old centre $(319.5,239.5)$. Point $(1,0.5,8)$ m initially projects to $(419.5,289.5)$; after processing it gives:

<div align="center">

$`\displaystyle \begin{aligned} u'&=(419.5-80+0.5)/2-0.5=169.5,\\ v'&=(289.5-40+0.5)/2-0.5=124.5. \end{aligned}`$

</div>

</details>

[Camera modelling in MIT VisionBook](https://visionbook.mit.edu/imaging_geometry.html). The reverse journey, from a pixel into space, follows in [G05](geometry-05-en.md).

```python
depths=np.array([4.,8.])
print("Original offsets:",800/depths)
print("Double focal length:",1600/depths)
print("Camera forward 2 m:",800/(depths-2))
np.testing.assert_allclose(project([1,.5,8],new_K),[169.5,124.5])
```

```text
Original offsets: [200. 100.]
Double focal length: [400. 200.]
Camera forward 2 m: [400.       133.333333]
```
