[Jupyter notebook](../../notebooks/en/geometry-01.ipynb)


# G01. One point has two addresses

[Course programme](../../CURRICULUM.md)

A wire frame stands on the table. The camera moves right, and one corner moves left relative to the lens. The wire itself has not moved. This observation separates an object's position from the numbers used to describe it.

Pixels come later. First come three rulers and a clear starting point for each measurement. All axes remain parallel here. Rotation will enter after the basis has a concrete meaning.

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

## Three rulers give an address

The world origin is fixed to the table. The $x$ axis points right, $y$ down and $z$ forward. $P=(2,1,4)$ means 2 meters along the first ruler, 1 along the second and 4 along the third. $P$ names the point; the triple is its address in the chosen frame.

The camera has its own origin, $C=(1,0,0)$ in world coordinates. The arrow from camera to point comes from subtracting its start from its end:

```math
\begin{aligned}
d&=P-C,\\
d_x&=2-1=1\text{ m},\\
d_y&=1-0=1\text{ m},\\
d_z&=4-0=4\text{ m}.
\end{aligned}
```

$d=(1,1,4)$ m is a **displacement vector**, direction together with magnitude. The subscripts $x,y,z$ select components, not three different points. A component's sign identifies a side of the origin: $-1$ along the rightward axis means one meter left. Distance itself cannot be negative.

The rulers are parallel and use the same units, so these components also describe $P$ relative to the camera. Once the camera rotates, subtraction alone will not be enough.

```python
P=np.array([2.,1.,4.])
C=np.array([1.,0.,0.])
d=P-C
print("P [m]:",P," C [m]:",C," P-C [m]:",d)
np.testing.assert_allclose(C+d,P)
```

```text
P [m]: [2. 1. 4.]  C [m]: [1. 0. 0.]  P-C [m]: [1. 1. 4.]
```

## Two pictures of one displacement

The top view shows $x$ and $z$. The front view shows $x$ and $y$, with positive $y$ downward. Two views matter because one flat view hides the third component.

Blue marks the camera and orange the corner. Moving the camera one meter right reduces $d_x$ from 1 to 0. Moving both marks one meter preserves the arrow. The coordinate fields change the addresses; the calculation describes the same arrow.

```python
def frame_picture(point=(2,1,4),center=(1,0,0)):
    point,center=np.asarray(point,float),np.asarray(center,float)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5))
    for ax,a,b,title in [(axes[0],0,2,label("Сверху: x, z","Top: x, z")),(axes[1],0,1,label("Спереди: x, y","Front: x, y"))]:
        ax.axhline(0,color=".75",lw=1);ax.axvline(0,color=".75",lw=1)
        ax.scatter(*center[[a,b]],color="#5470c6",label="C")
        ax.scatter(*point[[a,b]],color="#dd9955",label="P")
        ax.annotate("",point[[a,b]],center[[a,b]],arrowprops={"arrowstyle":"->","color":"#dd9955","lw":2})
        ax.text(*(point[[a,b]]+[.12,.12]),f"d = {point-center}")
        ax.set(xlim=(-2,6),ylim=(-2,6),xlabel="x [m]",ylabel=("z" if b==2 else "y")+" [m]",title=title)
        if b==1:ax.invert_yaxis()
        ax.set_aspect("equal");ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();return fig
fig=frame_picture()
display(fig);plt.close(fig)
```

![Figure 1](../../assets/geometry1/en/figure-01.png)

## Addition acts component by component

The frame has its own origin, $O=(1,0,0)$. Its local coordinates for the corner are $p=(1,1,4)$. Lowercase $p$ and uppercase $P$ refer to the same corner but different origins. With parallel axes:

```math
P=O+p=(1+1,\;0+1,\;0+4)=(2,1,4).
```

Adding displacement to a point gives another point. Subtracting two points gives displacement. Adding two addresses without a defined purpose usually does not describe a useful physical action. A midpoint comes from a meaningful construction: find the displacement, then travel halfway along it.

For $C$ and $P$, the midpoint is $C+0.5(P-C)=(1.5,0.5,2)$ m. The coefficient $0.5$ has no unit; it halves every component. A negative coefficient would reverse the arrow, while zero would leave its starting point.

```python
O=np.array([1.,0.,0.]);p_local=np.array([1.,1.,4.])
print("World corner:",O+p_local)
for fraction in [0,.5,1,-1]:
    print("fraction",fraction,"point [m]",C+fraction*(P-C))
```

```text
World corner: [2. 1. 4.]
fraction 0 point [m] [1. 0. 0.]
fraction 0.5 point [m] [1.5 0.5 2. ]
fraction 1 point [m] [2. 1. 4.]
fraction -1 point [m] [ 0. -1. -4.]
```

## Distance comes from squared components

Camera-to-corner distance is not the depth of 4 m: there is also rightward and downward displacement. In the $x,z$ plane, a right triangle has legs 1 and 4. The Pythagorean theorem gives its squared diagonal: $1^2+4^2=17$ m². Adding the perpendicular $y$ displacement forms another right triangle.

```math
\begin{aligned}
\|d\|^2&=d_x^2+d_y^2+d_z^2=1^2+1^2+4^2=18\text{ m}^2,\\
\|d\|&=\sqrt{18}\text{ m}\approx4.243\text{ m}.
\end{aligned}
```

Double vertical bars denote the **length of a vector**, also called its norm. Each component is multiplied by itself, the squares are added, and the square root restores a length in the original unit. Squaring removes component signs, so the length is nonnegative.

The wire edge from $U=(1,0,3)$ to $P=(2,1,4)$ has displacement $(1,1,1)$ and length $\sqrt{1+1+1}=\sqrt3\approx1.732$ m. This is a different segment. Camera-to-corner distance and wire length cannot be substituted for one another.

```python
U=np.array([1.,0.,3.])
def length(vector):
    a,b,c=np.asarray(vector,float)
    return np.sqrt(a*a+b*b+c*c)
print("Camera to corner:",length(P-C),"m")
print("Wire edge:",length(P-U),"m")
print("Behind-camera example: z =",-4,"but length =",length([1,1,-4]),"m")
assert length([0,0,0])==0
```

```text
Camera to corner: 4.242640687119285 m
Wire edge: 1.7320508075688772 m
Behind-camera example: z = -4 but length = 4.242640687119285 m
```

## A common translation cancels

The camera and frame move by $s=(3,-1,2)$ m. Their new addresses are $P'=(5,0,6)$ and $C'=(4,-1,2)$. A prime marks a new value. Displacement stays the same:

```math
P'-C'=(P+s)-(C+s)=P-C=(1,1,4).
```

The same $s$ was added to both addresses and cancels in subtraction. The wire keeps its length too. A world origin can change without changing the arrangement of objects.

Units must agree. Subtracting $C=(1,0,0)$ in meters from $P=(200,100,400)$ in centimeters would mix unrelated scales. Values are converted to one unit before a shared operation. Converting both addresses to centimeters multiplies components and lengths by 100 while leaving the physical scene unchanged.

```python
shift=np.array([3.,-1.,2.])
np.testing.assert_allclose((P+shift)-(C+shift),P-C)
np.testing.assert_allclose(length((P+shift)-(U+shift)),length(P-U))
print("Displacement after common move:",(P+shift)-(C+shift))
print("Same displacement in cm:",100*P-100*C)
print("Length ratio cm/m:",length(100*(P-C))/length(P-C))
```

```text
Displacement after common move: [1. 1. 4.]
Same displacement in cm: [100. 100. 400.]
Length ratio cm/m: 100.00000000000001
```

## Direction without a chosen length

A nonzero arrow can store direction separately: each component is divided by the same length.

```math
\widehat d=d/\|d\|\approx(0.235702,\;0.235702,\;0.942809).
```

The hat marks a unit vector. Meters cancel against meters, leaving dimensionless components. Its squared length is approximately $0.055556+0.055556+0.888889=1$. A zero arrow has no such direction: division by zero is undefined.

For a ray, direction will say where it goes; a separate positive number will say how far from the origin a point lies.

## Another frame

The camera is at $C=(-1,2,1)$ m and the corner at $P=(2,0,5)$ m. How does the corner's address relative to the camera change when the whole scene moves two meters forward? What is the arrow's length before the move?

<details>
<summary>Worked answer</summary>

Subtraction gives $d=(3,-2,4)$ m. The squares are $9$, $4$ and $16$ m². Their sum is $29$ m², so length is $\sqrt{29}\approx5.385$ m. A common shift $s=(0,0,2)$ gives addresses $(-1,2,3)$ and $(2,0,7)$, with the same difference $(3,-2,4)$. If only the camera moves, the new depth is $5-3=2$ m. That is a different experiment.

</details>

The numbers still belong to parallel rulers. [The next discussion](geometry-02-en.md) turns the measurement directions while leaving the point in place.

```python
unit=d/length(d)
print("Unit direction:",unit,"length:",length(unit))
other=np.array([2.,0.,5.])-np.array([-1.,2.,1.])
print("Other displacement:",other,"length:",length(other))
np.testing.assert_allclose(length(unit),1)
```

```text
Unit direction: [0.235702 0.235702 0.942809] length: 1.0
Other displacement: [ 3. -2.  4.] length: 5.385164807134504
```
