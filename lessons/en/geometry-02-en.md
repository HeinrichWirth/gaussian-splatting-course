[Jupyter notebook](../../notebooks/en/geometry-02.ipynb)


# G02. Coordinates change; the arrow stays

In G01 the camera moved while its rulers remained parallel. Now it has turned. The arrow from the lens to the point is still $(1,1,4)$ m in world coordinates. Its first component no longer measures displacement to the camera's right.

Three new rulers make the rotation concrete. Their directions come first; matrix multiplication follows. Each piece of notation will stand for something visible.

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

## Three directions instead of three letters

A basis is a set of directions that can assemble every displacement in the space in exactly one way. A three-dimensional space needs three. Here they have unit length and are perpendicular:

```math
b_1=\begin{bmatrix}0.8\\0\\-0.6\end{bmatrix},\qquad
b_2=\begin{bmatrix}0\\1\\0\end{bmatrix},\qquad
b_3=\begin{bmatrix}0.6\\0\\0.8\end{bmatrix}.
```

Each column contains world components: the first row follows world axis $x$, the second follows $y$, and the third follows $z$. These numbers are dimensionless. The columns point right, down, and forward relative to the camera.

The new coordinates $q=(q_1,q_2,q_3)$ are measured in metres. The displacement is the sum of three steps:

```math
d=q_1b_1+q_2b_2+q_3b_3.
```

For $q=(-1.6,1,3.8)$ m, the first step goes **against** direction $b_1$. Component by component:

```math
\begin{aligned}
-1.6b_1&=(-1.28,0,0.96)\ \text{m},\\
1b_2&=(0,1,0)\ \text{m},\\
3.8b_3&=(2.28,0,3.04)\ \text{m},\\
d&=(-1.28+0+2.28,\ 0+1+0,\ 0.96+0+3.04)\\
&=(1,1,4)\ \text{m}.
\end{aligned}
```

The drawing joins these steps head to tail. A different address describes the same arrow.

```python
B=np.array([[.8,0,.6],[0,1,0],[-.6,0,.8]])
q=np.array([-1.6,1.,3.8])
steps=[q[i]*B[:,i] for i in range(3)]
d=sum(steps)
print("Steps:",steps,"sum:",d)
fig,ax=plt.subplots(figsize=(7,5))
origin=np.zeros(3)
for i,step in enumerate(steps):
    ax.arrow(origin[0],origin[2],step[0],step[2],length_includes_head=True,
             head_width=.12,color=["#26a69a","#ffa726","#ab47bc"][i])
    origin=origin+step
ax.plot([0,d[0]],[0,d[2]],"--",color="#546e7a",label="d")
ax.scatter([d[0]],[d[2]],s=60)
for i in [0,2]:
    axis=B[:,i]
    ax.arrow(0,0,axis[0],axis[2],head_width=.1,color="black",alpha=.4)
    ax.text(axis[0],axis[2],f"b{i+1}",fontsize=13)
ax.set(xlabel=label("мировая x (м)","world x (m)"),ylabel=label("мировая z (м)","world z (m)"),xlim=(-2,2),ylim=(-1,5))
ax.set_aspect("equal");ax.grid(alpha=.2);ax.legend()
display(fig);plt.close(fig)
```

```text
Steps: [array([-1.28, -0.  ,  0.96]), array([0., 1., 0.]), array([2.28, 0.  , 3.04])] sum: [1. 1. 4.]
```

![Figure 1](../../assets/geometry2/en/figure-01.png)

## Multiply matching entries, then add

The dot product of two equally sized vectors is the sum of products of matching components. It produces one number:

```math
a\cdot b=a_xb_x+a_yb_y+a_zb_z.
```

The subscripts $x,y,z$ select components; they are not additional multiplications. For two directions:

```math
b_1\cdot b_3=0.8\cdot0.6+0\cdot0+(-0.6)\cdot0.8=0.48-0.48=0.
```

Zero means perpendicular directions here. A direction dotted with itself gives its squared length: $b_1\cdot b_1=0.64+0+0.36=1$. Its length is therefore $\sqrt{1}=1$. The remaining pairs pass the same checks.

Why does a dot product extract a coordinate? Substituting the sum of steps gives

```math
\begin{aligned}
b_1\cdot d
&=q_1(b_1\cdot b_1)+q_2(b_1\cdot b_2)+q_3(b_1\cdot b_3)\\
&=q_1\cdot1+q_2\cdot0+q_3\cdot0=q_1.
\end{aligned}
```

Perpendicular contributions disappear. For our displacement:

```math
\begin{aligned}
q_1&=0.8\cdot1+0\cdot1-0.6\cdot4=0.8-2.4=-1.6\ \text{m},\\
q_2&=0\cdot1+1\cdot1+0\cdot4=1\ \text{m},\\
q_3&=0.6\cdot1+0\cdot1+0.8\cdot4=0.6+3.2=3.8\ \text{m}.
\end{aligned}
```

A dimensionless direction dotted with a displacement in metres produces metres. Two displacements measured in metres would produce square metres. The same operation serves different purposes.

```python
def dot(a,b):
    return sum(a[i]*b[i] for i in range(len(a)))
recovered=np.array([dot(B[:,i],d) for i in range(3)])
pair_checks=np.array([[dot(B[:,i],B[:,j]) for j in range(3)] for i in range(3)])
print("Coordinates:",recovered)
print("Axis pair products:\n",pair_checks)
np.testing.assert_allclose(recovered,q)
np.testing.assert_allclose(pair_checks,np.eye(3),atol=1e-14)
```

```text
Coordinates: [-1.6  1.   3.8]
Axis pair products:
 [[1. 0. 0.]
 [0. 1. 0.]
 [0. 0. 1.]]
```

## A matrix stores all three rulers

A rectangular table of numbers is a matrix. $B$ has three rows and three columns: shape $3\times3$. Each **column** holds one direction:

```math
B=\begin{bmatrix}0.8&0&0.6\\0&1&0\\-0.6&0&0.8\end{bmatrix},\qquad d=Bq.
```

In $B_{13}=0.6$, the first index selects the row and the second selects the column, counting from one. NumPy calls the same entry `B[0,2]`, counting from zero. `B[:,2]` selects every row of the third column.

Matrix-vector multiplication takes the dot product of each **row** with the vector. The first row gives $d_x=0.8q_1+0q_2+0.6q_3$. It is the same sum of steps, grouped by world component.

Transposition exchanges rows and columns. The superscript $T$ names that operation; it is not a numerical power:

```math
B^T=\begin{bmatrix}0.8&0&-0.6\\0&1&0\\0.6&0&0.8\end{bmatrix},\qquad q=B^Td.
```

When multiplying two matrices, each output entry is a dot product between a row of the first and a column of the second. Entry $(i,j)$ of $B^TB$ is therefore $b_i\cdot b_j$. The direction checks have already supplied the answer:

```math
B^TB=I=\begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix}.
```

$I$ is the identity matrix: $Iq=q$. An inverse matrix undoes the original transformation. For this orthonormal basis, meaning perpendicular unit axes, $B^{-1}=B^T$. The superscript $-1$ means the inverse transformation, not replacing every entry by its reciprocal.

In Python, `@` performs this matrix multiplication. NumPy's `*` multiplies array entries individually and does not replace `@`.

```python
print("B13 =",B[0,2])
print("B q =",B@q)
print("B.T d =",B.T@d)
print("B.T B =\n",B.T@B)
print("Lengths squared:",dot(d,d),dot(q,q))
np.testing.assert_allclose(B@(B.T@d),d)
np.testing.assert_allclose(dot(q,q),2.56+1+14.44)
```

```text
B13 = 0.6
B q = [1. 1. 4.]
B.T d = [-1.6  1.   3.8]
B.T B =
 [[ 1.  0. -0.]
 [ 0.  1.  0.]
 [-0.  0.  1.]]
Lengths squared: 18.0 18.0
```

## When transposition is not enough

A basis can be oblique: its directions need not be perpendicular. For example,

```math
A=\begin{bmatrix}1&1&0\\0&1&0\\0&0&1\end{bmatrix},\qquad d=(3,2,4).
```

The equation $d=Aq$ contains three ordinary equations: $3=q_1+q_2$, $2=q_2$, $4=q_3$. The last two give $q_2=2$, $q_3=4$, and the first gives $q_1=3-2=1$. The answer is $(1,2,4)$.

Transposition would return $(3,5,4)$: the directions now affect each other's readings. The correct inverse matrix records the operations just found: $q_1=d_x-d_y$, $q_2=d_y$, $q_3=d_z$:

```math
A^{-1}=\begin{bmatrix}1&-1&0\\0&1&0\\0&0&1\end{bmatrix}.
```

If two directions coincide, one ruler is lost. Two columns equal to $(1,0,0)$ and a third equal to $(0,0,1)$ cannot assemble a displacement along $y$. Meanwhile, many combinations of the first two steps produce the same displacement along $x$. There is no unique inverse.

A camera uses perpendicular unit axes: rotating it must not stretch the world. The main example preserves length: $1^2+1^2+4^2=18$, and $(-1.6)^2+1^2+3.8^2=2.56+1+14.44=18$.

```python
A=np.array([[1.,1,0],[0,1,0],[0,0,1]])
Ainv=np.array([[1.,-1,0],[0,1,0],[0,0,1]])
other=np.array([3.,2,4])
print("Transpose:",A.T@other,"inverse:",Ainv@other)
np.testing.assert_allclose(Ainv@A,np.eye(3))
np.testing.assert_allclose(A@(Ainv@other),other)
```

```text
Transpose: [3. 5. 4.] inverse: [1. 2. 4.]
```

## A different arrow

For $d=(3,0,4)$ m, the same camera should measure depth alone. This checks what the columns mean, rather than recalling a formula.

<details>
<summary>Calculation</summary>

$q_1=0.8\cdot3-0.6\cdot4=2.4-2.4=0$ m, $q_2=0$ m, and $q_3=0.6\cdot3+0.8\cdot4=1.8+3.2=5$ m. The point lies in the forward direction: $5b_3=(3,0,4)$ m. Its distance remains 5 m.

</details>

The next step constructs these axes from a rotation angle and combines rotation with translation: [G03](geometry-03-en.md).

```python
changed=np.array([3.,0.,4.])
print(B.T@changed)
np.testing.assert_allclose(B.T@changed,[0,0,5],atol=1e-14)
```

```text
[0. 0. 5.]
```
