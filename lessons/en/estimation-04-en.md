[Jupyter notebook](../../notebooks/en/estimation-04.ipynb)


# M04. Several measurements, one solution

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

One error has a direction. Several errors may pull in different directions: a correction that helps one corner can hurt another. The task is now to find shared camera parameters that explain all observations together.

Two numbers are enough to begin. Let a horizontal coordinate follow $\hat u=aq+c$. Here $q$ is a known dimensionless marker position, $a$ is a scale in pixels, and $c$ is an offset in pixels. This has the same form as $u=f_x(X/Z)+c_x$, with smaller numbers for now.

## Two rows can be solved by hand

The marker at $q=-1$ lands at pixel 2; the marker at $q=1$ lands at pixel 5:

```math
\begin{aligned}
-a+c&=2,\\
a+c&=5.
\end{aligned}
```

Adding the rows cancels $a$: $(-a+a)+(c+c)=2+5$, so $2c=7$ and $c=3.5$. Substitution into the second row gives $a+3.5=5$, hence $a=1.5$. This is **eliminating an unknown**: two statements about the same parameters become one statement about one parameter.

But the central marker at $q=0$ was measured at 3. The fitted line predicts 3.5. The three observations do not agree exactly, while there are still only two unknowns. An extra equation does not guarantee an exact solution.

```python
q = np.array([-1., 0., 1.])
b = np.array([2., 3., 5.])
def line_experiment(middle=3., repeated=False):
    positions = np.ones(3) if repeated else q
    observations = np.array([2., middle, 5.])
    A = np.column_stack([positions, np.ones(3)])
    theta, _, rank, singular = np.linalg.lstsq(A, observations, rcond=None)
    predictions = A @ theta
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.linspace(-1.2, 1.3, 100)
    ax.plot(grid, theta[0]*grid+theta[1], label=text('Общая прямая', 'Shared line'))
    ax.scatter(positions, observations, marker='x', s=90, label=text('Наблюдения', 'Observations'))
    ax.scatter(positions, predictions, label=text('Прогноз', 'Prediction'))
    for x, y, yhat in zip(positions, observations, predictions):
        ax.plot([x, x], [y, yhat], color='tab:red')
    ax.set(xlabel='q', ylabel='u [px]', ylim=(0, 7))
    ax.grid(alpha=.2); ax.legend(); display(fig); plt.close(fig)
    print('a, c:', theta, '\nr:', predictions-observations)
    print(text('Ранг и сингулярные значения:', 'Rank and singular values:'), rank, singular)
    return theta
line_experiment()
```

![Figure 1](../../assets/estimation4/en/figure-01.png)

```text
a, c: [1.5      3.333333]
r: [-0.166667  0.333333 -0.166667]
Rank and singular values: 2 [1.732051 1.414214]
```

```text
array([1.5     , 3.333333])
```

## The compromise can also be derived by hand

Each row has residual $r_i=aq_i+c-b_i$, where $b_i$ is the observed pixel. The objective is the sum of squares $E=r_1^2+r_2^2+r_3^2$, in px². Dividing by 3 would change the objective value but not the location of its minimum.

The scale derivative is $2\sum q_i r_i$; the offset derivative is $2\sum r_i$. Both vanish at the minimum. Substituting all three rows keeps every operation visible:

```math
\begin{aligned}
0&=(-1)(-a+c-2)+0(c-3)+1(a+c-5)\\
 &=a-c+2+a+c-5=2a-3,\\
0&=(-a+c-2)+(c-3)+(a+c-5)\\
 &=3c-10.
\end{aligned}
```

Thus $a=3/2=1.5$ and $c=10/3$. Predictions are $(11/6,10/3,29/6)$ and residuals are $(-1/6,1/3,-1/6)$. Their squared sum is:

```math
E=\frac{1}{36}+\frac{1}{9}+\frac{1}{36}=\frac{6}{36}=\frac16\approx0.166667\ \mathrm{px}^2.
```

The line through the two outer points had $E=0^2+0.5^2+0^2=0.25$. The central miss has now shrunk while the outer misses have grown a little. Their total square is smaller. **Least squares** means precisely this compromise, not passing through every point.

In matrix form, each row stores the coefficients of the unknowns:

```math
A=\begin{bmatrix}-1&1\\0&1\\1&1\end{bmatrix},\quad
\theta=\begin{bmatrix}a\\c\end{bmatrix},\quad
b=\begin{bmatrix}2\\3\\5\end{bmatrix},\quad r=A\theta-b.
```

$A$ is $3\times2$: three observations and two parameters. Multiplying row $[-1,1]$ by column $[a,c]^T$ means $-1\cdot a+1\cdot c$. Superscript $T$ exchanges rows and columns. The two derivative sums combine into $A^T(A\theta-b)=0$:

```math
\begin{aligned}
A^T A&=\begin{bmatrix}(-1)^2+0^2+1^2&-1+0+1\\-1+0+1&1+1+1\end{bmatrix}
=\begin{bmatrix}2&0\\0&3\end{bmatrix},\\
A^T b&=\begin{bmatrix}-1\cdot2+0\cdot3+1\cdot5\\2+3+5\end{bmatrix}
=\begin{bmatrix}3\\10\end{bmatrix}.
\end{aligned}
```

So $A^T A\theta=A^T b$ again gives $2a=3$ and $3c=10$. These are the **normal equations**. They are useful for a hand derivation, but solving a system does not require computing its inverse. In code, `lstsq` works with the original $A$ and is more reliable when the problem is poorly conditioned.

```python
A = np.column_stack([q, np.ones(3)])
theta = np.array([1.5, 10/3])
r = A @ theta - b
print('A.T @ A =', A.T @ A)
print('A.T @ b =', A.T @ b)
print('a, c =', theta, 'r =', r, 'SSE =', r @ r)
assert np.allclose(A.T @ r, 0)
assert np.allclose(theta, np.linalg.lstsq(A, b, rcond=None)[0])
# A shifted image changes the offset but leaves the slope and residuals alone.
shifted = np.linalg.lstsq(A, b-1, rcond=None)[0]
print(text('После сдвига измерений на −1 px:', 'After shifting observations by −1 px:'), shifted)
assert np.allclose(shifted, [1.5, 7/3])
```

```text
A.T @ A = [[2. 0.]
 [0. 3.]]
A.T @ b = [ 3. 10.]
a, c = [1.5      3.333333] r = [-0.166667  0.333333 -0.166667] SSE = 0.16666666666666652
After shifting observations by −1 px: [1.5      2.333333]
```

## A hundred identical rows do not add a second direction

With $q=1$ in every observation, each row says only $a+c\approx b_i$. Parameter pairs $(a,c)=(1,2)$ and $(2,1)$ predict the same value, 3. A change $(\Delta a,\Delta c)=(t,-t)$ leaves the prediction unchanged, however many repeated rows there are. This is a **null direction** of the system.

The number of independent directions is its **rank**. The previous $A$ has rank 2. Repeated row $[1,1]$ has rank 1. Repeated measurements can average independent noise, but they do not create missing geometry. `lstsq` returns a minimum-length solution: for a mean observation of 3 this is $(1.5,1.5)$. That is a numerical convention, not evidence that these are the physical parameters.

Nearly identical rows already give a unique solution, but it is fragile. In the system

```math
\begin{aligned}
a+c&=3,\\
a+(1+\varepsilon)c&=3+\varepsilon\cdot2+\delta
\end{aligned}
```

subtracting the first row from the second gives $\varepsilon c=2\varepsilon+\delta$, so $c=2+\delta/\varepsilon$. At $\varepsilon=0.001$, measurement error $\delta=0.01$ changes the correct $c=2$ into $c=12$. Then $a=3-12=-9$. A small input change caused a large answer change. This is **poor conditioning**; a small residual alone does not reveal it.

```python
repeated_A = np.ones((3, 2))
repeated_b = np.array([2.9, 3., 3.1])
answer, _, rank, singular = np.linalg.lstsq(repeated_A, repeated_b, rcond=None)
print(text('Повторные измерения:', 'Repeated measurements:'), answer, 'rank =', rank)
print('A @ [1, 2] =', repeated_A @ [1, 2])
print('A @ [2, 1] =', repeated_A @ [2, 1])
eps, delta = .001, .01
near_A = np.array([[1., 1.], [1., 1+eps]])
clean_b = near_A @ np.array([1., 2.])
noisy_b = clean_b + [0., delta]
print(text('Без шума / с шумом:', 'Clean / noisy:'), np.linalg.solve(near_A, clean_b), np.linalg.solve(near_A, noisy_b))
fig, ax = plt.subplots(figsize=(7, 4))
c_values = np.linspace(-2, 14, 300)
ax.plot(c_values, 3-c_values, label='a+c=3')
ax.plot(c_values, noisy_b[1]-(1+eps)*c_values, '--', label='a+1.001c=3.012')
ax.scatter([2, 12], [1, -9], c=['tab:green', 'tab:red'])
ax.set(xlabel='c [px]', ylabel='a [px]', title=text('Почти параллельные ограничения', 'Nearly parallel constraints'))
ax.legend(); ax.grid(alpha=.2); display(fig); plt.close(fig)
```

```text
Repeated measurements: [1.5 1.5] rank = 1
A @ [1, 2] = [3. 3. 3.]
A @ [2, 1] = [3. 3. 3.]
Clean / noisy: [1. 2.] [-9. 12.]
```

![Figure 2](../../assets/estimation4/en/figure-02.png)

## SVD without a black box

**Singular value decomposition**, or SVD, exposes independent directions. It has three pieces: input directions, stretches along them, and output directions. A unitless matrix is enough to begin:

```math
B=\begin{bmatrix}2&1\\1&2\end{bmatrix}.
```

Two diagonal directions, $v_1=(1,1)^T/\sqrt2$ and $v_2=(1,-1)^T/\sqrt2$, have length 1: $\sqrt{(1/\sqrt2)^2+(1/\sqrt2)^2}=1$. Their dot product is $1/2-1/2=0$, so they are perpendicular. Direct multiplication gives:

```math
\begin{aligned}
Bv_1&=\frac1{\sqrt2}\begin{bmatrix}2+1\\1+2\end{bmatrix}=3v_1,\\
Bv_2&=\frac1{\sqrt2}\begin{bmatrix}2-1\\1-2\end{bmatrix}=v_2.
\end{aligned}
```

The first direction stretches by three; the second stays unchanged. The values **3 and 1** came from multiplication, not a library call. Every input vector can be written $h=\alpha v_1+\beta v_2$, where $\alpha=v_1^Th$ and $\beta=v_2^Th$ are its coordinates in these directions. Then $Bh=3\alpha v_1+\beta v_2$.

Matrix $V=[v_1\ v_2]$ stores input directions as columns. $V^T$ extracts coordinates $\alpha,\beta$. Diagonal matrix $\Sigma=\mathrm{diag}(3,1)$ multiplies them by the stretches; $U=[v_1\ v_2]$ returns the result to ordinary coordinates. Thus $B=U\Sigma V^T$.

This symmetric example has $U=V$. In general, input and output directions differ, and a rectangular matrix also changes the number of coordinates. **Singular values** are nonnegative stretches, conventionally ordered largest first. The number of nonzero values gives the rank.

For $Bh=(5,4)^T$, the right-hand side has coordinates $(9/\sqrt2,1/\sqrt2)$. Dividing by 3 and 1 yields $(3/\sqrt2,1/\sqrt2)$. Reconstruction gives $h=(2,1)^T$: its first coordinate is $3/2+1/2=2$, its second is $3/2-1/2=1$. Checking directly: $2\cdot2+1\cdot1=5$ and $1\cdot2+2\cdot1=4$.

```python
B = np.array([[2., 1.], [1., 2.]])
v1, v2 = np.array([1., 1.])/np.sqrt(2), np.array([1., -1.])/np.sqrt(2)
V = np.column_stack([v1, v2])
stretches = np.array([3., 1.])
assert np.allclose(B, V @ np.diag(stretches) @ V.T)
rhs = np.array([5., 4.])
solution = V @ ((V.T @ rhs)/stretches)
print('Bv1 =', B @ v1, '3v1 =', 3*v1)
print('Bv2 =', B @ v2, 'v2 =', v2, '\nh =', solution)
angles = np.linspace(0, 2*np.pi, 301)
circle = np.stack([np.cos(angles), np.sin(angles)])
ellipse = B @ circle
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(*circle, label=text('Вход: единичный круг', 'Input: unit circle'))
ax.plot(*ellipse, label=text('Выход после B', 'Output after B'))
for v, stretch in zip([v1, v2], stretches):
    ax.plot([0, stretch*v[0]], [0, stretch*v[1]], linewidth=3)
ax.set(xlabel='h₁ / (Bh)₁', ylabel='h₂ / (Bh)₂', aspect='equal')
ax.grid(alpha=.2); ax.legend(); display(fig); plt.close(fig)
```

```text
Bv1 = [2.12132 2.12132] 3v1 = [2.12132 2.12132]
Bv2 = [ 0.707107 -0.707107] v2 = [ 0.707107 -0.707107]
h = [2. 1.]
```

![Figure 3](../../assets/estimation4/en/figure-03.png)

## The last column of V: the least movement

Geometry estimation often produces a homogeneous system $Ah\approx0$. Without a constraint, $h=0$ is useless: it always works. Requiring $\|h\|=1$ fixes length while leaving direction free. The sign of $h$ can still change.

For our $B$, a unit vector has $\alpha^2+\beta^2=1$. Its squared length after multiplication is

```math
\|Bh\|^2=9\alpha^2+\beta^2=1+8\alpha^2.
```

The minimum 1 occurs at $\alpha=0$ and $\beta=1$ or $-1$, meaning $h=\pm v_2$. This is the least-stretched direction. For general $A=U\Sigma V^T$, the same sum contains all the squared singular values. A unit vector minimizes it by pointing entirely along the smallest one. The solution is therefore the last column of $V$, with values ordered largest first. NumPy returns `Vh`, which is $V^T$ for real matrices: the vector is in **the last row of `Vh`**.

Another matrix gives an exact null direction:

```math
B_0=\begin{bmatrix}1&-1\\2&-2\end{bmatrix}.
```

Direction $(1,1)^T/\sqrt2$ maps exactly to zero. The other direction $(1,-1)^T/\sqrt2$ becomes $(\sqrt2,2\sqrt2)^T$, whose length is $\sqrt{2+8}=\sqrt{10}$. The singular values are now $\sqrt{10}$ and 0, with rank 1. The homogeneous solution is exact here. With noisy data the final stretch is usually small but nonzero: the direction leaves the smallest residual, not necessarily zero residual.

R03 will use this construction to recover a plane transformation. The length constraint removes an arbitrary coefficient multiplier; it does not by itself establish the physical scale of the scene.

The nonhomogeneous system $A\theta\approx b$ uses a different operation: express $b$ in output directions $U$, divide by nonzero stretches, and reconstruct through $V$. Any part of $b$ outside the space of possible predictions remains as residual. Division by a zero stretch is impossible. Setting that input coordinate to zero gives the minimum-length solution.

```python
U, s, Vh = np.linalg.svd(B, full_matrices=False)
h = Vh[-1]
print('singular values =', s, 'h =', h, '||Bh|| =', np.linalg.norm(B @ h))
assert np.allclose(s, [3., 1.])
assert np.allclose(np.abs(h @ v2), 1)
assert np.allclose(U @ np.diag(s) @ Vh, B)
B0 = np.array([[1., -1.], [2., -2.]])
U0, s0, Vh0 = np.linalg.svd(B0)
print('B0: singular values =', s0, 'A @ h =', B0 @ Vh0[-1])
assert np.allclose(s0, [np.sqrt(10), 0])
# For the tall line matrix, the leftover observation component is the residual.
Ua, sa, Vha = np.linalg.svd(A, full_matrices=False)
theta_svd = Vha.T @ ((Ua.T @ b)/sa)
print('line: singular values =', sa, 'theta =', theta_svd)
assert np.allclose(theta_svd, [1.5, 10/3])
# Signs of corresponding U and V columns may flip together without changing A.
```

```text
singular values = [3. 1.] h = [-0.707107  0.707107] ||Bh|| = 1.0
B0: singular values = [3.162278 0.      ] A @ h = [0. 0.]
line: singular values = [1.732051 1.414214] theta = [1.5      3.333333]
```

## Recognizing a weak direction

For a full-rank system, the ratio of largest to smallest stretch is the condition number: $\kappa=s_{\max}/s_{\min}$. For $B$ this is $3/1=3$. A zero final value makes the ratio infinite. A small nonzero value is dangerous because it is a divisor: right-hand-side error 0.01 along a direction stretched by 0.001 changes the recovered coordinate by $0.01/0.001=10$.

In floating-point arithmetic, “nonzero” depends on precision and scale. The `rcond` threshold in `lstsq` compares small values with the largest one. Changing it may change numerical rank. It cannot recover an absent observation.

Parameter units also matter. A depth column measured in metres and a pixel-offset column are not two directly comparable numbers. Replacing metres with millimetres changes the numerical column by a thousand, although the camera stays the same. Parameters are therefore expressed using chosen characteristic scales before inspecting conditioning or restricting a step.

Normal equations further worsen numerical conditioning: stretches of $A^TA$ become $s_i^2$, so their ratio is $\kappa(A)^2$. They are convenient for hand calculations; QR or SVD of the original matrix retains more accuracy in real systems. QR is another decomposition using perpendicular directions; the calculations here use SVD through `lstsq`.

## Depth is in the denominator

The next camera has known focal length $f=800$ px. Three markers have horizontal positions $X=(-0.2,0,0.2)$ m and a shared unknown depth $Z>0$. The other unknown is principal pixel $c$. The model is:

```math
\hat u_i=\frac{800X_i}{Z}+c.
```

Observations $(240,320,400)$ px were generated synthetically at $Z=2$ m and $c=320$ px. Initial estimate $Z=1.5$ m, $c=325$ px predicts $(218.333333,325,431.666667)$ with residuals $(-21.666667,5,31.666667)$. Here the objective is $F=\tfrac12\sum r_i^2=748.611111$ px². The half simplifies derivatives; this is not MSE.

A linear system for $Z,c$ themselves is unavailable: depth is in the denominator. But a small step can use the Jacobian from M03:

```math
J_{i,:}=\begin{bmatrix}-800X_i/Z^2&1\end{bmatrix}.
```

At the current estimate the rows are $[71.111111,1]$, $[0,1]$, $[-71.111111,1]$. The first column has units px/m; the second has units px/px. For physical step $\Delta=(\Delta Z,\Delta c)^T$, the product $J\Delta$ is measured in pixels.

The local approximation is $r(\theta+\Delta)\approx r(\theta)+J\Delta$. If exact, eliminating the residual would require $J\Delta=-r$. Usually there are more observations than unknowns, so a **linear least-squares problem for the step** is solved:

```math
J\Delta\approx-r.
```

After the step, projection is evaluated again with the original fraction. This is the idea of **Gauss–Newton**: a nonlinear problem becomes a sequence of local linear problems. The Jacobian is refreshed every time, rather than frozen at the initial camera.

```python
X = np.array([-.2, 0., .2])
observed_u = np.array([240., 320., 400.])
def camera_residual(parameters, observations=observed_u):
    Z, c = np.asarray(parameters, dtype=float)
    if not np.isfinite([Z, c]).all() or Z <= 0:
        raise ValueError('Z must be positive; parameters must be finite')
    return 800*X/Z+c-observations
def camera_jacobian(parameters):
    Z, c = parameters
    return np.column_stack([-800*X/Z**2, np.ones(len(X))])
def camera_cost(parameters, observations=observed_u):
    r = camera_residual(parameters, observations)
    return .5*(r @ r)
start = np.array([1.5, 325.])
r0, J0 = camera_residual(start), camera_jacobian(start)
step = np.linalg.lstsq(J0, -r0, rcond=None)[0]
candidate = start+step
print('r =', r0, '\nJ =', J0)
print('step =', step, 'candidate =', candidate)
print('F before / after =', camera_cost(start), camera_cost(candidate))
assert np.allclose(step, [.375, -5.])
assert np.isclose(camera_cost(candidate), 28.4444444444)
```

```text
r = [-21.666667   5.        31.666667]
J = [[ 71.111111   1.      ]
 [ -0.         1.      ]
 [-71.111111   1.      ]]
step = [ 0.375 -5.   ] candidate = [  1.875 320.   ]
F before / after = 748.6111111111121 28.444444444444244
```

## One step, including scale and damping

A characteristic scale of 2 m is chosen for depth and 100 px for offset. These parameterize the step; they are not new measurements:

```math
\Delta=S d,\qquad S=\begin{bmatrix}2&0\\0&100\end{bmatrix}.
```

$d$ is a dimensionless two-entry column. The value $d=(0.1,-0.05)^T$ means physical step $(0.2\ \mathrm{m},-5\ \mathrm{px})^T$. Both columns of $A=JS$ now have units px:

```math
A=\begin{bmatrix}142.222222&100\\0&100\\-142.222222&100\end{bmatrix}.
```

Direct multiplication gives

```math
\begin{aligned}
A^TA&=\begin{bmatrix}40454.320988&0\\0&30000\end{bmatrix},\\
A^Tr&=\begin{bmatrix}142.222222(-21.666667)-142.222222(31.666667)\\100(-21.666667+5+31.666667)\end{bmatrix}\\
&=\begin{bmatrix}-7585.185185\\1500\end{bmatrix}.
\end{aligned}
```

Without a step penalty, $d_1=7585.185185/40454.320988=0.1875$ and $d_2=-1500/30000=-0.05$. Scaling back gives $\Delta Z=2\cdot0.1875=0.375$ m and $\Delta c=100(-0.05)=-5$ px. New parameters $(1.875,320)$ reduce the actual objective to 28.444444 px², although the linear model predicted zero residual. The difference comes from curvature of $1/Z$.

A step that travels too far makes the linear model unreliable. Adding $\tfrac12\lambda\|d\|^2$ penalizes a large **scaled step**:

```math
F_{\mathrm{local}}(d)=\tfrac12\|r+Ad\|^2+\tfrac12\lambda\|d\|^2.
```

$\lambda\ge0$ is damping. With this parameterization it has units px² because $d$ is dimensionless. The first derivative is $A^T(r+Ad)$; the second is $\lambda d$. Setting their sum to zero gives

```math
(A^TA+\lambda I)d=-A^Tr,\qquad I=\begin{bmatrix}1&0\\0&1\end{bmatrix}.
```

At $\lambda=10000$, the denominators become $50454.320988$ and $40000$. Thus $d_1\approx0.15033767$ and $d_2=-0.0375$, giving new parameters $(1.80067535,321.25)$. The actual objective is 80.764534 px². The shorter step is slower from this favorable starting point. More damping does not automatically mean a better result.

This is a **Levenberg–Marquardt** step in scaled coordinates. Implementations differ in the damping diagonal and in how $\lambda$ changes. Here every added term has an explicit meaning. The penalty applies to the current step; it does not require depth or the principal pixel to be near zero.

```python
scales = np.array([2., 100.])
def damped_camera_step(parameters, damping, observations=observed_u):
    if not np.isfinite(damping) or damping < 0:
        raise ValueError('damping must be finite and nonnegative')
    residual = camera_residual(parameters, observations)
    scaled_J = camera_jacobian(parameters)*scales
    # This augmented least-squares problem has exactly the same local objective.
    augmented = np.vstack([scaled_J, np.sqrt(damping)*np.eye(2)])
    target = np.concatenate([-residual, np.zeros(2)])
    scaled_step = np.linalg.lstsq(augmented, target, rcond=None)[0]
    candidate = np.asarray(parameters)+scales*scaled_step
    old_cost = .5*(residual @ residual)
    valid = np.isfinite(candidate).all() and candidate[0] > 0
    new_cost = camera_cost(candidate, observations) if valid else np.inf
    accepted = valid and new_cost < old_cost
    reason = 'lower cost' if accepted else ('nonpositive depth' if not valid else 'cost did not decrease')
    return dict(candidate=candidate, old_cost=old_cost, new_cost=new_cost,
                accepted=accepted, reason=reason, scaled_step=scaled_step)
for damping in [0., 10000.]:
    trial = damped_camera_step(start, damping)
    print('lambda =', damping, trial)
assert np.allclose(damped_camera_step(start, 10000)['candidate'], [1.80067535, 321.25])
```

```text
lambda = 0.0 {'candidate': array([  1.875, 320.   ]), 'old_cost': np.float64(748.6111111111121), 'new_cost': np.float64(28.444444444444244), 'accepted': np.True_, 'reason': 'lower cost', 'scaled_step': array([ 0.1875, -0.05  ])}
lambda = 10000.0 {'candidate': array([  1.800675, 321.25    ]), 'old_cost': np.float64(748.6111111111121), 'new_cost': np.float64(80.76453397328527), 'accepted': np.True_, 'reason': 'lower cost', 'scaled_step': array([ 0.150338, -0.0375  ])}
```

The code solves an augmented system with extra rows $\sqrt\lambda I$ and zero targets. Its squared residual is $\|r+Ad\|^2+\lambda\|d\|^2$, so the minimum is unchanged. This avoids explicitly forming $A^TA$ and worsening conditioning. At $\lambda=0$, the extra rows are zero.

## A bad step can be rejected

Starting at $Z=5$ m, $c=325$ px gives an objective of 2341.5 px². With zero damping the proposed $\Delta Z=-7.5$ m gives new depth $-2.5$ m. That is behind the camera, so the step is rejected. Clipping the result to a small positive value would replace the calculated step with a different one and would not guarantee improvement.

At $\lambda=100$, proposed depth is still negative, about $-0.74635$ m. At $\lambda=1000$, the candidate is $(3.14895155,320.16129032)$ with objective 852.062279 px². It is valid and improves the **actual** projection, so it becomes the new camera.

The loop keeps the previous parameters until checking the candidate. A rejected step multiplies $\lambda$ by 10; an accepted one divides it by three. This is a simple teaching policy, not the only LM policy. It does not promise a global minimum. Stopping at a small gradient, small accepted step, or iteration limit does not prove correct geometry either: rank, observations, and a held-out view still need separate checks.

```python
bad_start = np.array([5., 325.])
for damping in [0., 100., 1000.]:
    trial = damped_camera_step(bad_start, damping)
    print('lambda =', damping, 'candidate =', trial['candidate'],
          'F =', trial['new_cost'], trial['reason'])
assert not damped_camera_step(bad_start, 0)['accepted']
assert damped_camera_step(bad_start, 1000)['accepted']

def fit_depth_offset(initial, observations=observed_u, initial_damping=100., attempts=30):
    parameters = np.array(initial, dtype=float)
    damping = initial_damping
    history = []
    for attempt in range(attempts):
        residual = camera_residual(parameters, observations)
        scaled_gradient = (camera_jacobian(parameters)*scales).T @ residual
        if np.linalg.norm(scaled_gradient, ord=np.inf) < 1e-8:
            break
        trial = damped_camera_step(parameters, damping, observations)
        history.append((attempt, damping, *trial['candidate'], trial['new_cost'], trial['accepted']))
        if trial['accepted']:
            parameters = trial['candidate']
            damping = max(damping/3, 1e-9)
            if np.linalg.norm(trial['scaled_step']) < 1e-10:
                break
        else:
            damping = max(10*damping, 1.)
    return parameters, history
fitted, history = fit_depth_offset(bad_start)
print(text('Попытка, λ, кандидат Z, c, F, принят:', 'Attempt, lambda, candidate Z, c, F, accepted:'))
for row in history: print(row)
print(text('Итог:', 'Final:'), fitted)
assert np.allclose(fitted, [2, 320], atol=1e-7)
fig, ax = plt.subplots(figsize=(7, 4))
accepted = [(row[0], row[4]) for row in history if row[5]]
ax.semilogy([0]+[i+1 for i, _ in accepted], [camera_cost(bad_start)]+[max(f, 1e-20) for _, f in accepted], 'o-')
ax.set(xlabel=text('Попытка шага', 'Step attempt'), ylabel='F [px²]', title=text('Ошибки только принятых камер', 'Objectives of accepted cameras'))
ax.grid(alpha=.2); display(fig); plt.close(fig)
```

```text
lambda = 0.0 candidate = [ -2.5 320. ] F = inf nonpositive depth
lambda = 100.0 candidate = [ -0.746352 320.016611] F = inf nonpositive depth
lambda = 1000.0 candidate = [  3.148952 320.16129 ] F = 852.0622792295753 lower cost
Attempt, lambda, candidate Z, c, F, accepted:
(0, 100.0, np.float64(-0.7463524130190793), np.float64(320.01661129568106), inf, np.False_)
(1, 1000.0, np.float64(3.148951554591468), np.float64(320.16129032258067), np.float64(852.0622792295753), np.True_)
(2, 333.3333333333333, np.float64(1.5895178365288836), np.float64(320.00177242112727), np.float64(426.8131080224113), np.True_)
(3, 111.1111111111111, np.float64(1.9146262512316605), np.float64(320.00000654029935), np.float64(12.725084036930758), np.True_)
(4, 37.03703703703703, np.float64(1.9961575240727882), np.float64(320.0000000080645), np.float64(0.023714428589269327), np.True_)
(5, 12.345679012345677, np.float64(1.9999889505723636), np.float64(320.0000000000033), np.float64(1.9534592018486535e-07), np.True_)
(6, 4.115226337448559, np.float64(1.9999999963877806), np.float64(320.0), np.float64(2.0877011667443622e-14), np.True_)
(7, 1.3717421124828528, np.float64(1.9999999999996134), np.float64(320.0), np.float64(2.39055197027825e-22), np.True_)
Final: [  2. 320.]
```

![Figure 4](../../assets/estimation4/en/figure-04.png)

## Different observations, the same calculation

The true parameters are now $Z=3$ m and $c=310$ px. Known perturbations $(0.2,-0.1,0.1)$ px are added to the three pixels. The method no longer has to return exactly $(3,310)$: it fits noisy observations. A separate fourth marker at $X=0.1$ m does not participate in fitting. It reveals prediction error at a new position, although this is still a simple synthetic experiment, not an independent real capture.

```python
true_parameters = np.array([3., 310.])
new_observations = 800*X/true_parameters[0]+true_parameters[1]+[.2, -.1, .1]
new_fit, new_history = fit_depth_offset([1.5, 325.], new_observations)
heldout_X = .1
heldout_true = 800*heldout_X/true_parameters[0]+true_parameters[1]
heldout_prediction = 800*heldout_X/new_fit[0]+new_fit[1]
print('observed =', new_observations, 'fit =', new_fit)
print('fit residuals =', camera_residual(new_fit, new_observations))
print('held-out residual [px] =', heldout_prediction-heldout_true)
fig, ax = plt.subplots(figsize=(7, 4))
xgrid = np.linspace(-.25, .25, 100)
ax.plot(xgrid, 800*xgrid/new_fit[0]+new_fit[1], label=text('Найденная камера', 'Fitted camera'))
ax.scatter(X, new_observations, label=text('Данные подбора', 'Fit observations'))
ax.scatter([heldout_X], [heldout_true], marker='x', s=100, label=text('Отдельная метка', 'Held-out marker'))
ax.set(xlabel='X [m]', ylabel='u [px]'); ax.legend(); ax.grid(alpha=.2)
display(fig); plt.close(fig)
```

```text
observed = [256.866667 309.9      363.433333] fit = [  3.002815 310.066667]
fit residuals = [-0.083333  0.166667 -0.083333]
held-out residual [px] = 0.04166666672131214
```

![Figure 5](../../assets/estimation4/en/figure-05.png)

## A small step does not prove convergence

Very large $\lambda$ makes the step nearly zero. Does this mean the camera is already recovered? What changes in the depth problem if all three markers have $X=0$? Why cannot the prediction of a new marker replace its observation in evaluation?

<details>
<summary>Worked answer</summary>

Large damping suppresses motion by construction: a small step may mean only a strong penalty. With every $X=0$, the model becomes $u=c$, the depth-derivative column is zero, and arbitrarily precise pixel observations cannot recover $Z$. Replacing an independent observation with a prediction produces zero residual by construction: it compares the model with itself. Real calibration needs additional spatial directions, different target poses, and data outside the fit.

</details>

Estimation now has a complete small loop: pixel residual, derivative, linear system, rank check, trial step, and a check of the actual objective. R01 will apply it to camera intrinsics; R02 to position and rotation; R03 to observations of a planar target. A longer parameter vector makes the tables larger without removing any of these checks.

Exact array conventions are documented in [NumPy: SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) and [NumPy: least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). Solution length is minimized only among equivalent least-squares solutions; it is not an extra physical measurement.
