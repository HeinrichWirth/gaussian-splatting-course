[Jupyter notebook](../../notebooks/en/estimation-02.ipynb)


# M02. Which way should the focal length move?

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

Five marks lie along known directions. A camera predicts their horizontal pixels, but its focal length and principal point are still incorrect. Both parameters could be searched over a grid. Two numbers make that visible; dozens would make it expensive. The experiment starts with a grid, then asks what the slope of the error tells us.

## Five directions, two unknowns

Geometry has already provided the dimensionless ratios $q_i=X_i/Z_i$: $-0.2,-0.1,0,0.1,0.2$. All depths are positive. Horizontal perspective is $\hat u_i=fq_i+c$. Here $f$ is a positive horizontal focal length in pixels and $c$ is the horizontal principal point in pixels. Their usual $x$ subscripts are omitted for brevity. Distortion is zero, and directions and pose are known.

The observations were deliberately generated with $f=800$, $c=320$. For example, $q=-0.2$ gives $800(-0.2)+320=-160+320=160$ px. The complete observations are $160,240,320,400,480$ px. These true parameters are available only for checking the teaching example; the algorithm receives the directions and pixels.

The initial attempt is $f=760$, $c=325$. Its predictions are $173,249,325,401,477$ px, giving prediction-minus-observation residuals $13,9,5,1,-3$ px. The criterion is MSE for **one** coordinate, so the divisor is 5, not 10:

```math
L=\frac{13^2+9^2+5^2+1^2+(-3)^2}{5}
=\frac{169+81+25+1+9}{5}=57\text{ px}^2.
```

The graph connects direction $q$ to pixel $u$. Changing $c$ shifts the entire line; changing $f$ changes its slope around $q=0$. The error map uses the same two parameters as its coordinates. It is a space of camera settings, not a space of scene positions.

```python
q = np.array([-.2,-.1,0.,.1,.2])
u_observed = np.array([160.,240.,320.,400.,480.])
def loss(f, c):
    residual=f*q+c-u_observed
    return float(np.mean(residual**2))
def gradient(f, c):
    residual=f*q+c-u_observed
    return np.array([2*np.mean(residual*q),2*np.mean(residual)])
def gradient_experiment(f=760.,c=325.,eta=.25,steps=12):
    path=[np.array([f,c],dtype=float)]
    for _ in range(steps): path.append(path[-1]-eta*gradient(*path[-1]))
    path=np.array(path)
    fs=np.linspace(680,920,121); cs=np.linspace(290,350,121)
    ff,cc=np.meshgrid(fs,cs)
    surface=np.mean((ff[...,None]*q+cc[...,None]-u_observed)**2,axis=-1)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(q,u_observed,label=text('наблюдения','observations'))
    axes[0].plot(q,f*q+c,label=text('начало','start'))
    axes[0].plot(q,path[-1,0]*q+path[-1,1],label=text('после шагов','after steps'))
    axes[0].set(xlabel='q = X/Z',ylabel='u, px');axes[0].legend();axes[0].grid(alpha=.2)
    axes[1].contour(ff,cc,surface,levels=[1,5,20,57,100,400,900],colors='#5470c6')
    axes[1].plot(path[:,0],path[:,1],'o-',color='#dd9955',markersize=3)
    axes[1].scatter([800],[320],marker='x',color='black')
    axes[1].set(xlabel='f, px',ylabel='c, px',xlim=(680,920),ylim=(290,350))
    fig.tight_layout()
    print('L:',loss(f,c),'gradient:',gradient(f,c),'next:',path[1])
    return fig
fig=gradient_experiment();display(fig);plt.close(fig)
```

```text
L: 57.0 gradient: [-1.6 10. ] next: [760.4 322.5]
```

![Figure 1](../../assets/estimation2/en/figure-01.png)

## A grid search needs no derivative

The focal grid $720,740,\ldots,880$ and principal-point grid $300,305,\ldots,340$ contain $9\cdot9=81$ combinations. Each recomputes five predictions and one mean. The best grid combination is $(800,320)$, with zero error. If the true focal length had been 803, a grid spaced by 20 would not contain the exact answer.

Doubling the sampling density along two parameters roughly quadruples the combinations. Along ten parameters, the factor would be about $2^{10}=1024$. A grid is a transparent check for a small problem, but scales poorly as the camera model grows.

```python
candidates=[(loss(f,c),f,c) for f in np.arange(720.,881.,20.) for c in np.arange(300.,341.,5.)]
print('combinations:',len(candidates))
print('best (L, f, c):',min(candidates))
print('nearby focal values, c fixed at 325:')
for f in [750.,760.,770.]:print(f,loss(f,325.))
```

```text
combinations: 81
best (L, f, c): (0.0, np.float64(800.0), np.float64(320.0))
nearby focal values, c fixed at 325:
750.0 75.0
760.0 57.0
770.0 43.0
```

## Two neighboring calculations reveal a slope

With $c=325$, focal lengths 750, 760, and 770 give errors 75, 57, and 43 px². Increasing the focal length reduces error in this region. From 760 to 770, the slope is $(43-57)/(770-760)=-14/10=-1.4$ px²/px. That is an average over a finite interval, not the exact derivative at its starting point.

A more local check uses values on both sides of $f$:

```math
g_h=\frac{L(f+h,c)-L(f-h,c)}{2h}.
```

$h>0$ is a small focal-length change in pixels. The numerator has units px² and the denominator px, so the result has units px²/px. At $f=760$, $c=325$, and $h=0.01$, the errors are $56.984002$ and $57.016002$. Their difference $-0.032$, divided by $0.02$, gives $-1.6$.

A derivative is the limiting slope as the interval shrinks. For this quadratic function, the symmetric difference already gives the exact slope at finite $h$, apart from computer rounding. A general nonlinear expression retains an approximation error. Making $h$ excessively small also hurts: almost equal rounded values are subtracted.

```python
for h in [10.,.01,1e-6,1e-10]:
    plus,minus=loss(760+h,325),loss(760-h,325)
    print('h:',h,'L+:',plus,'L-:',minus,'slope:',(plus-minus)/(2*h))
```

```text
h: 10.0 L+: 43.0 L-: 75.0 slope: -1.6
h: 0.01 L+: 56.984001999999904 L-: 57.016001999999766 slope: -1.5999999999930736
h: 1e-06 L+: 56.99999839999981 L-: 57.00000159999994 slope: -1.6000000648830337
h: 1e-10 L+: 56.99999999983993 L-: 57.00000000016007 slope: -1.6007106751203537
```

## A derivative without guessing

For residual $r_i=fq_i+c-u_i$, adding $h$ to the focal length gives $r_i+q_i h$. Direction $q_i$ and observation $u_i$ remain fixed. Ordinary multiplication expands the squared difference:

```math
\begin{aligned}
(r_i+q_i h)^2-r_i^2&=2r_iq_i h+q_i^2h^2,\\
\frac{L(f+h,c)-L(f,c)}{h}
&=\frac1N\sum_{i=1}^N(2r_iq_i+q_i^2h).
\end{aligned}
```

As $h$ shrinks, the terms $q_i^2h$ approach zero. The exact slope remains:

```math
\frac{\partial L}{\partial f}=\frac2N\sum_i r_iq_i.
```

The symbol $\partial$ marks a partial derivative: only $f$ changes while the other parameters stay fixed. It is not a new arithmetic operation; it specifies the direction of the change. Substitution at the starting point gives

```math
\begin{aligned}
\sum_i r_iq_i
&=13(-0.2)+9(-0.1)+5\cdot0+1\cdot0.1+(-3)0.2,\\
&=-2.6-0.9+0+0.1-0.6=-4,\\
\frac{\partial L}{\partial f}&=2(-4)/5=-1.6.
\end{aligned}
```

Changing $c$ adds the same $h$ to every residual. The same derivation, with coefficient 1 instead of $q_i$, gives $\partial L/\partial c=2\sum_i r_i/N=2(13+9+5+1-3)/5=10$.

The vector $\nabla L=(-1.6,10)$ is the gradient. Its component order matches the parameters $(f,c)$. For a small change $(\Delta f,\Delta c)$, the error change is approximately $-1.6\Delta f+10\Delta c$. That is the dot product of the gradient and the step. At an absolute-value kink or a visibility change, this smooth reasoning needs a separate check; the current MSE is smooth.

```python
f,c=760.,325.
analytic=gradient(f,c)
numeric=np.array([(loss(f+.01,c)-loss(f-.01,c))/.02,
                  (loss(f,c+.01)-loss(f,c-.01))/.02])
print('analytic:',analytic,'central difference:',numeric)
assert np.allclose(analytic,numeric,atol=1e-8)
eta=.25
updated=np.array([f,c])-eta*analytic
print('updated f,c:',updated,'new loss:',loss(*updated))
```

```text
analytic: [-1.6 10. ] central difference: [-1.6 10. ]
updated f,c: [760.4 322.5] new loss: 37.61319999999979
```

## The minus sign and the cost of an oversized step

A positive slope means that increasing the parameter increases the error. The step therefore points against the gradient:

```math
\begin{aligned}
f_{\mathrm{new}}&=f-\eta\,\partial L/\partial f,\\
c_{\mathrm{new}}&=c-\eta\,\partial L/\partial c.
\end{aligned}
```

$\eta\ge0$ is the chosen learning rate. It multiplies a slope rather than specifying the final displacement. Here both parameters are pixels and the loss is px², so $\eta$ is dimensionless in this formulation. Different normalization or parameters measured in meters change those scales.

With $\eta=0.25$, $f_{\mathrm{new}}=760-0.25(-1.6)=760.4$ and $c_{\mathrm{new}}=325-0.25\cdot10=322.5$. Two minus signs increase the focal length; a positive slope reduces the principal point. The new residuals $10.42,6.46,2.5,-1.46,-5.42$ give MSE $37.6132$ instead of 57. One successful step has not yet found the answer.

Let $e_f=f-800$ and $e_c=c-320$ be the parameter deviations from the answer, both in pixels. One observation then has residual:

```math
\begin{aligned}
r_i&=fq_i+c-(800q_i+320)\\
   &=(f-800)q_i+(c-320)=e_fq_i+e_c.
\end{aligned}
```

Squaring means multiplying the entire sum by itself. Four products appear; the middle two are equal:

```math
\begin{aligned}
r_i^2&=(e_fq_i+e_c)(e_fq_i+e_c)\\
     &=e_f^2q_i^2+e_fq_ie_c+e_ce_fq_i+e_c^2\\
     &=e_f^2q_i^2+2e_fe_cq_i+e_c^2.
\end{aligned}
```

Now these squares are averaged over five directions. The parameters $e_f,e_c$ are shared by all observations; the directions vary. The word $\mathrm{mean}$ denotes a sum divided by its number of values:

```math
\begin{aligned}
\mathrm{mean}(q)&=\frac{-0.2-0.1+0+0.1+0.2}{5}=0,\\
\mathrm{mean}(q^2)&=\frac{0.04+0.01+0+0.01+0.04}{5}=0.02,\\
L&=e_f^2\mathrm{mean}(q^2)+2e_fe_c\mathrm{mean}(q)+e_c^2\\
 &=0.02e_f^2+0+e_c^2\\
 &=0.02(f-800)^2+(c-320)^2.
\end{aligned}
```

The cross term vanished specifically because these directions are symmetric. At $f=760,c=325$, the result is $0.02\cdot(-40)^2+5^2=32+25=57$, matching a direct calculation with the five residuals.

The derivative of a square already gave the rule “twice the deviation.” It is $2e_c$ for the principal point and $2\cdot0.02e_f=0.04e_f$ for the focal length. After the update, the same correct answer is subtracted:

```math
\begin{aligned}
e_{c,\mathrm{new}}&=(c-\eta\,2e_c)-320
                 =e_c-2\eta e_c=(1-2\eta)e_c,\\
e_{f,\mathrm{new}}&=(f-\eta\,0.04e_f)-800
                 =e_f-0.04\eta e_f=(1-0.04\eta)e_f.
\end{aligned}
```

The principal-point error is therefore multiplied by $1-2\eta$. At $\eta=0.25$, that factor is $0.5$; at $\eta=1$, it is $-1$ (oscillation without reduction); at $\eta=1.5$, it is $-2$ (the error changes sign and doubles). For this problem, stable reduction of both components requires $0<\eta<1$. That result belongs to this particular quadratic, not to every calibration problem.

The focal length moves more slowly: its deviation is multiplied by $1-0.04\eta$. The error map is stretched because the observations have different sensitivity to the two parameters. A later fitting method will use the full sensitivity table and explicit parameter scales.

```python
fig,ax=plt.subplots(figsize=(7,4))
for eta in [.25,1.,1.5]:
    parameters=np.array([760.,325.]); losses=[]
    for step in range(9):
        losses.append(loss(*parameters))
        parameters-=eta*gradient(*parameters)
    print('eta:',eta,'losses:',np.array(losses))
    ax.plot(range(9),losses,'o-',label=f'eta={eta:g}')
ax.set(xlabel=text('номер шага','step'),ylabel='MSE, px²',yscale='log')
ax.legend();ax.grid(alpha=.2);fig.tight_layout();display(fig);plt.close(fig)
```

```text
eta: 0.25 losses: [57.       37.6132   32.301572 30.51799  29.625486 28.96464  28.370419
 27.801392 27.24703 ]
eta: 1.0 losses: [57.       54.4912   52.17909  50.048249 48.084467 46.274644 44.606712
 43.069546 41.652894]
eta: 1.5 losses: [     57.           128.2752       424.983967    1622.075833
    6419.506206   25617.235684  102415.22945   409613.456742
 1638411.890377]
```

![Figure 2](../../assets/estimation2/en/figure-02.png)

## A zero gradient cannot supply missing observations

If every mark lies on the optical axis, all $q$ values are zero. The prediction becomes $\hat u=c$, and focal length disappears from it. Every $f$ gives the same error; its derivative is zero. Fitting can recover $c$ perfectly while learning nothing about the focal length. That is a flat direction in the problem, not evidence of a correct answer.

This differs from a minimum with informative observations. A gradient describes a local change in the chosen loss. It does not prove that a camera is unique, the model is correct, or the views are sufficient. Distortion, unknown pose, and poor image coverage introduce further ambiguities.

```python
on_axis=np.zeros(5); measurements=np.full(5,320.)
for f in [400.,800.,1600.]:
    residual=f*on_axis+325.-measurements
    print('f:',f,'loss:',np.mean(residual**2),'gradient f:',2*np.mean(residual*on_axis))

# A changed starting point gives a prediction before the update is executed.
start=np.array([820.,318.])
g=gradient(*start); next_parameters=start-.25*g
print('changed start:',start,'gradient:',g,'next:',next_parameters)
print('loss before/after:',loss(*start),loss(*next_parameters))
```

```text
f: 400.0 loss: 25.0 gradient f: 0.0
f: 800.0 loss: 25.0 gradient f: 0.0
f: 1600.0 loss: 25.0 gradient f: 0.0
changed start: [820. 318.] gradient: [ 0.8 -4. ] next: [819.8 319. ]
loss before/after: 12.0 8.840800000000087
```

## A different starting camera

For $f=820$, $c=318$ with the same directions, the error is $0.02\cdot20^2+(-2)^2=8+4=12$ px². How do both parameters change at $\eta=0.25$? What happens if only the central mark remains?

<details>
<summary>Worked answer</summary>

The expanded function gives slopes $0.04\cdot20=0.8$ for focal length and $2(-2)=-4$ for the principal point. Thus $f_{\mathrm{new}}=820-0.25\cdot0.8=819.8$ and $c_{\mathrm{new}}=318-0.25(-4)=319$. The new error is $0.02\cdot19.8^2+(-1)^2=7.8408+1=8.8408$ px². With only the central mark, focal length has no effect on the prediction. The principal point can be fitted, while the focal value remains unsupported.

</details>

The next step separates a slope into short operations: division by depth, multiplication by focal length, and addition of the principal point. Their connections will give a gradient for a longer camera calculation too.
