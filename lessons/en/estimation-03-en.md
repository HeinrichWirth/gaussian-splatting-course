[Jupyter notebook](../../notebooks/en/estimation-03.ipynb)


# M03. How an error travels back to the camera

```python
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

np.set_printoptions(precision=6, suppress=True)
LANGUAGE = 'en'
def text(ru, en):
    return ru if LANGUAGE == 'ru' else en

```

A pixel was not produced by one operation. Coordinates were divided by depth, multiplied by focal length, and shifted by the principal point. Perturbing every number and repeating the entire calculation is possible, but each small operation already has its own slope. Those slopes can be connected in reverse order.

## One point passes through a camera

The point is already in camera coordinates: $X=0.2$, $Y=0.1$, $Z=2$ m. Axes point right, down, and forward. This experiment requires positive depth. Rotation and translation were introduced in G03; they remain fixed here so a large chain does not hide the derivative path.

The focal lengths are $f_x=f_y=800$ px and the principal point is $(c_x,c_y)=(320,240)$ px. Distortion is zero. The observed pixel is $(u_o,v_o)=(398,282)$ px. Subscript $o$ means observation. The prediction is $(u,v)$.

| Operation | Substitution | Result |
|---|---|---|
| Normalized horizontal coordinate $a=X/Z$ | $0.2/2$ | $0.1$, dimensionless |
| Scaling $b=f_x a$ | $800\cdot0.1$ | $80$ px |
| Pixel $u=b+c_x$ | $80+320$ | $400$ px |
| Horizontal residual $r_u=u-u_o$ | $400-398$ | $2$ px |
| Normalized vertical coordinate $d=Y/Z$ | $0.1/2$ | $0.05$, dimensionless |
| Pixel $v=f_y d+c_y$ | $800\cdot0.05+240$ | $280$ px |
| Vertical residual $r_v=v-v_o$ | $280-282$ | $-2$ px |

For this calculation, the loss is **half the sum of the squared** residuals:

```math
L=\frac12(r_u^2+r_v^2)=\frac12(4+4)=4\text{ px}^2.
```

This does not rename point RMS or the previous five-mark MSE. The factor is explicit, chosen so that the derivative of half a square is the residual itself. Changing a positive constant factor does not move the minimum, but changes the gradient's numerical size and the suitable step size.

```python
# Parameter order: X, Y, Z in meters; fx, fy, cx, cy in pixels.
theta=np.array([.2,.1,2.,800.,800.,320.,240.])
observation=np.array([398.,282.])
def projection(parameters):
    X,Y,Z,fx,fy,cx,cy=np.asarray(parameters,dtype=float)
    if not np.isfinite(parameters).all() or Z<=0 or fx<=0 or fy<=0:
        raise ValueError('finite parameters, positive depth and positive focal lengths are required')
    return np.array([fx*X/Z+cx,fy*Y/Z+cy])
def point_loss(parameters):
    residual=projection(parameters)-observation
    return .5*float(residual@residual)
def point_jacobian(parameters):
    X,Y,Z,fx,fy,cx,cy=np.asarray(parameters,dtype=float)
    return np.array([[fx/Z,0.,-fx*X/Z**2,X/Z,0.,1.,0.],
                     [0.,fy/Z,-fy*Y/Z**2,0.,Y/Z,0.,1.]])

uv=projection(theta);residual=uv-observation
fig,ax=plt.subplots(figsize=(6,4))
ax.scatter(*observation,label=text('измерено','observed'),color='#5470c6')
ax.scatter(*uv,label=text('прогноз','prediction'),color='#dd9955')
ax.quiver(*observation,*residual,angles='xy',scale_units='xy',scale=1,color='#dd9955',width=.008)
ax.set(xlim=(394,404),ylim=(286,276),xlabel='u, px',ylabel='v, px')
ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend();fig.tight_layout()
display(fig);plt.close(fig)
print('prediction:',uv,'residual:',residual,'loss:',point_loss(theta))
print('Jacobian rows u,v; columns X,Y,Z,fx,fy,cx,cy:\n',point_jacobian(theta))
print('loss gradient:',point_jacobian(theta).T@residual)
```

![Figure 1](../../assets/estimation3/en/figure-01.png)

```text
prediction: [400. 280.] residual: [ 2. -2.] loss: 4.0
Jacobian rows u,v; columns X,Y,Z,fx,fy,cx,cy:
 [[400.     0.   -40.     0.1    0.     1.     0.  ]
 [  0.   400.   -20.     0.     0.05   0.     1.  ]]
loss gradient: [ 800.  -800.   -40.     0.2   -0.1    2.    -2. ]
```

## Division has two inputs too

When only $X$ changes in $a=X/Z$, adding $h$ gives $a+h/Z$. Hence $\partial a/\partial X=1/Z$. At $Z=2$, this is $0.5$ per meter: changing $X$ by $0.001$ m changes $a$ by $0.0005$.

Changing the denominator acts differently. The difference of two fractions can be expanded without assuming a derivative rule:

```math
\begin{aligned}
\frac{X/(Z+h)-X/Z}{h}
&=\frac{XZ-X(Z+h)}{hZ(Z+h)},\\
&=\frac{-Xh}{hZ(Z+h)}=-\frac{X}{Z(Z+h)}.
\end{aligned}
```

As $h\to0$, this becomes $\partial a/\partial Z=-X/Z^2$. The arrow means approaching zero; the finite-difference calculation never divides by a zero $h$. For our point, $-0.2/2^2=-0.05$ per meter. Increasing depth reduces a positive normalized coordinate.

For multiplication $b=f_xa$, the partial slopes are $\partial b/\partial a=f_x$ and $\partial b/\partial f_x=a$: changing one factor leaves the other scaling the increment. In the sum $u=b+c_x$, both slopes are 1. Subtracting a fixed observation also has slope 1.

A small residual change in half a square gives

```math
\frac{(r+h)^2/2-r^2/2}{h}=r+h/2\longrightarrow r.
```

Each operation now has a local slope. The next step is connecting them.

```python
X,Y,Z,fx,fy,cx,cy=theta
for h in [.1,.01,.001]:
    difference=((X/(Z+h))-(X/Z))/h
    print('h:',h,'depth difference quotient:',difference,'limit:',-X/Z**2)
print('local slopes:',{'da/dX':1/Z,'da/dZ':-X/Z**2,'db/da':fx,'db/dfx':X/Z})
```

```text
h: 0.1 depth difference quotient: -0.04761904761904773 limit: -0.05
h: 0.01 depth difference quotient: -0.04975124378109319 limit: -0.05
h: 0.001 depth difference quotient: -0.049975012493749804 limit: -0.05
local slopes: {'da/dX': np.float64(0.5), 'da/dZ': np.float64(-0.05), 'db/da': np.float64(800.0), 'db/dfx': np.float64(0.1)}
```

## Slopes multiply along a path and add across branches

A small change in $X$ is first multiplied by $1/Z=0.5$, then by $f_x=800$, then by the addition slope 1. The pixel therefore changes by approximately $400\Delta X$. This is the chain rule: successive change factors multiply.

The reverse pass starts at the loss. The notation $g_a=\partial L/\partial a$ means the sensitivity of the **whole loss** to intermediate value $a$. The horizontal branch gives

| Reverse step | Numbers | Value |
|---|---|---|
| Square to residual | $g_{r_u}=r_u$ | $2$ |
| To pixel and scaled value | $g_u=g_b=2\cdot1$ | $2$ |
| To normalized coordinate | $g_a=g_bf_x=2\cdot800$ | $1600$ |
| To $X$ | $g_X=g_a/Z=1600/2$ | $800$ px²/m |
| To depth along this branch | $g_Z^{(u)}=g_a(-X/Z^2)=1600(-0.05)$ | $-80$ px²/m |
| To focal length | $g_{f_x}=g_ba=2\cdot0.1$ | $0.2$ px |
| To principal point | $g_{c_x}=g_u$ | $2$ px |

The vertical branch starts at $r_v=-2$. Multiplication by $800$ and $1/2$ gives $g_Y=-800$. Through $-Y/Z^2=-0.025$, it contributes $(-2)800(-0.025)=40$ to depth. The same depth is used **twice**, so its contributions add: $g_Z=-80+40=-40$ px²/m. The vertical parameters receive $g_{f_y}=(-2)0.05=-0.1$ and $g_{c_y}=-2$ px.

Adding contributions does not mean averaging them: the loss was already defined above. If a parameter is used ten times, the reverse pass adds ten paths, including whatever factors belong to the actual loss function.

```python
a,b=X/Z,fx*X/Z
d=Y/Z
ru,rv=projection(theta)-observation
ga,gd=ru*fx,rv*fy
manual=np.array([ga/Z,gd/Z,ga*(-X/Z**2)+gd*(-Y/Z**2),
                 ru*a,rv*d,ru,rv])
print('depth contributions:',ga*(-X/Z**2),gd*(-Y/Z**2))
print('manual reverse:',manual)
assert np.allclose(manual,[800,-800,-40,.2,-.1,2,-2])
```

```text
depth contributions: -80.0 40.0
manual reverse: [ 800.  -800.   -40.     0.2   -0.1    2.    -2. ]
```

## A Jacobian is a table, not another camera

The sensitivities of the **pixel** to every input can be collected in one table. Parameter order is $\boldsymbol\theta=(X,Y,Z,f_x,f_y,c_x,c_y)$. The first three use meters; the last four use pixels. The letter $\theta$ (“theta”) denotes a parameter list here, not a rotation angle.

Two rows correspond to outputs $u,v$; seven columns correspond to inputs. The $u$ row is

```math
J_u=\begin{bmatrix}f_x/Z&0&-f_xX/Z^2&X/Z&0&1&0\end{bmatrix}.
```

The $v$ row is

```math
J_v=\begin{bmatrix}0&f_y/Z&-f_yY/Z^2&0&Y/Z&0&1\end{bmatrix}.
```

This table is the Jacobian $J$. Entry $J_{ij}$ is the derivative of output $i$ with respect to input $j$. Zeros mean no direct dependence in this model. The first three columns have units px/m; the remaining columns have units px/px. Writing mixed units in one matrix does not remove them.

For a small parameter step $\Delta\boldsymbol\theta$, matrix-vector multiplication approximates $\Delta\mathbf p\approx J\Delta\boldsymbol\theta$. For example, changing only $Z$ by $0.01$ m predicts $(\Delta u,\Delta v)\approx(-40,-20)0.01=(-0.4,-0.2)$ px. The exact new pixel is approximately $(399.6020,279.8010)$. Its difference from the linear prediction is small but nonzero: division by depth curves the function.

The same table assembles the loss gradient:

```math
\nabla_{\boldsymbol\theta} L=J^\mathsf T\mathbf r.
```

Transposition exchanges rows and columns. A $7\times2$ matrix multiplies a $2\times1$ vector, producing seven numbers. The depth component is the familiar $(-40)\cdot2+(-20)(-2)=-40$. Residuals have the same Jacobian as predictions because the observation is fixed.

```python
J=point_jacobian(theta)
delta=np.zeros(7);delta[2]=.01
print('linear pixel change:',J@delta)
print('exact pixel change:',projection(theta+delta)-projection(theta))
step_sizes=np.array([1e-6,1e-6,1e-6,1e-3,1e-3,1e-3,1e-3])
numerical_J=np.zeros((2,7));numerical_gradient=np.zeros(7)
for k,h in enumerate(step_sizes):
    delta=np.zeros(7);delta[k]=h
    numerical_J[:,k]=(projection(theta+delta)-projection(theta-delta))/(2*h)
    numerical_gradient[k]=(point_loss(theta+delta)-point_loss(theta-delta))/(2*h)
print('analytic Jacobian:\n',J)
print('numerical Jacobian:\n',numerical_J)
print('gradient maximum disagreement:',np.max(np.abs(numerical_gradient-manual)))
assert np.allclose(J,numerical_J,atol=1e-6)
assert np.allclose(manual,numerical_gradient,atol=1e-6)
```

```text
linear pixel change: [-0.4 -0.2]
exact pixel change: [-0.39801  -0.199005]
analytic Jacobian:
 [[400.     0.   -40.     0.1    0.     1.     0.  ]
 [  0.   400.   -20.     0.     0.05   0.     1.  ]]
numerical Jacobian:
 [[400.     0.   -40.     0.1    0.     1.     0.  ]
 [  0.   400.   -20.     0.     0.05   0.     1.  ]]
gradient maximum disagreement: 2.633521489769919e-08
```

## The same reverse pass in PyTorch

A tensor is an array whose operations PyTorch can record. `requires_grad=True` enables recording for an adjustable input. The forward calculation still divides, multiplies, and adds. `backward()` follows the recorded connections in reverse and adds contributions to shared inputs, just like the two depth branches above. This is automatic differentiation, not a search over small perturbations.

The code uses double-precision `float64` so rounding does not overwhelm the numerical comparison. `torch.stack` joins the two calculated pixels while preserving their parameter connections. Calling `.item()` is useful when printing a scalar, but putting that scalar into a new tensor does not restore its former connection.

After `backward()`, `parameters.grad` holds seven derivatives. They **accumulate**: another reverse pass without clearing adds another set. `parameters.grad=None` removes the previous accumulation. Updating parameters belongs to the fitting algorithm and normally happens outside gradient recording; automatic differentiation does not optimize anything by itself.

```python
import torch
parameters=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
target=torch.tensor(observation,dtype=torch.float64)
def torch_projection(p):
    X,Y,Z,fx,fy,cx,cy=p.unbind()
    return torch.stack((fx*X/Z+cx,fy*Y/Z+cy))
def torch_loss(p):
    return .5*((torch_projection(p)-target)**2).sum()
torch_loss(parameters).backward()
print('PyTorch gradient:',parameters.grad.detach().numpy())
assert np.allclose(parameters.grad.detach().numpy(),manual)
torch_loss(parameters).backward()
print('without clearing:',parameters.grad.detach().numpy())
assert np.allclose(parameters.grad.detach().numpy(),2*manual)
parameters.grad=None
torch_loss(parameters).backward()
torch_J=torch.autograd.functional.jacobian(torch_projection,parameters)
assert np.allclose(torch_J.detach().numpy(),J)
print('gradcheck:',torch.autograd.gradcheck(torch_loss,(parameters,),eps=1e-6,atol=1e-5,rtol=1e-4))
```

```text
PyTorch gradient: [ 800.  -800.   -40.     0.2   -0.1    2.    -2. ]
without clearing: [ 1600.  -1600.    -80.      0.4    -0.2     4.     -4. ]
```

```text
gradcheck: True
```

## A derivative does not repair incorrect geometry

As $Z\to0$, both $1/Z$ and $1/Z^2$ grow. Sensitivity becomes enormous and a reliable linear step becomes small. A point behind the camera does not become a valid observation merely because a computer can divide negative numbers. This experiment rejects such depths before projection.

Clipping a coordinate to the image boundary also changes the problem. If a prediction is clamped to an edge first, its derivative beyond that edge becomes zero, hiding a large mismatch from the fit. Visibility selection, image interpolation, index rounding, and lost correspondences need their own rules. The path checked here is the smooth one from a valid point to a continuous pixel coordinate.

A numerical check is useful on a **changed** example, beyond one convenient setting. It compares an independent way of calculating the slope. Agreement among three methods checks the derivative of the specified model, not whether that model describes a real camera correctly.

```python
changed=np.array([-.3,.15,1.2,650.,700.,300.,220.])
changed_J=point_jacobian(changed)
numerical=np.empty_like(changed_J)
for k,h in enumerate(step_sizes):
    d=np.zeros(7);d[k]=h
    numerical[:,k]=(projection(changed+d)-projection(changed-d))/(2*h)
print('changed pixel:',projection(changed))
print('changed Jacobian maximum difference:',np.max(np.abs(changed_J-numerical)))
assert np.allclose(changed_J,numerical,atol=1e-6)
for Z in [2.,.2,.02]:
    p=theta.copy();p[2]=Z
    print('Z:',Z,'du/dX:',point_jacobian(p)[0,0],'du/dZ:',point_jacobian(p)[0,2])
```

```text
changed pixel: [137.5 307.5]
changed Jacobian maximum difference: 1.7545744412927888e-08
Z: 2.0 du/dX: 400.0 du/dZ: -40.0
Z: 0.2 du/dX: 4000.0 du/dZ: -3999.999999999999
Z: 0.02 du/dX: 40000.0 du/dZ: -400000.0
```

## When the point is twice as far away

With the same $X=0.2$, $Y=0.1$, and focal lengths 800, depth becomes 4 m. What are $\partial u/\partial X$ and $\partial u/\partial Z$? Do they shrink by the same factor? What happens to the projection if $X,Y,Z$ all double together?

<details>
<summary>Worked answer</summary>

The first derivative is $800/4=200$ px/m instead of 400: it halves. The second is $-800\cdot0.2/4^2=-160/16=-10$ px/m instead of $-40$: it quarters because depth is squared. Doubling all three coordinates preserves $X/Z$ and $Y/Z$, so the pixel is unchanged. This is the familiar scale freedom, not a derivative failure. For a step in direction $(X,Y,Z)$, the three geometric Jacobian columns contribute a total of zero.

</details>

The sensitivity table now has a numerical meaning. In M04, it becomes a system matrix: a small change to several parameters should explain several observed residuals together.

[PyTorch: autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) describes recording a graph and accumulating gradients. [Gradcheck mechanics](https://docs.pytorch.org/docs/stable/notes/gradcheck.html) compares an analytical reverse pass with finite differences.
