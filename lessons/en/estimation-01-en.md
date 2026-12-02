[Jupyter notebook](../../notebooks/en/estimation-01.ipynb)


# M01. How far did the camera miss?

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

Four target corners have already been located in a photograph. A camera calculation also gives four pixels, but they are slightly displaced. An overlay shows short arrows, each joining an observed corner to its prediction. The next problem is turning that picture into numbers that can compare two camera settings.

These observations are synthetic. Integer coordinates keep the entire calculation small enough to follow by hand. A real detector adds uncertainty and sometimes identifies the wrong corner. A small modeling error and a wrong correspondence are different causes of a long arrow.

## Four arrows

Coordinate $u$ increases to the right and $v$ downward; both are measured in pixels. The table contains the **observation**, the **prediction**, and their difference. Index $i$ labels a point, not a coordinate. Mathematical labels start at 1; the same first element has index 0 in Python.

| Point | Observed $(u_i,v_i)$ | Predicted $(\hat u_i,\hat v_i)$ | Prediction minus observation |
|---|---|---|---|
| 1 | $(100,80)$ | $(103,84)$ | $(3,4)$ |
| 2 | $(200,80)$ | $(198,81)$ | $(-2,1)$ |
| 3 | $(100,180)$ | $(100,177)$ | $(0,-3)$ |
| 4 | $(200,180)$ | $(201,182)$ | $(1,2)$ |

The hat marks a prediction. For example, $\hat u_1-u_1=103-100=3$: the prediction is three pixels to the right of the observation. The negative vertical component for point 3 means an upward displacement. Every formula in this sequence uses the same sign: **prediction minus observation**.

```math
\mathbf r_i=
\begin{bmatrix}\hat u_i-u_i\\\hat v_i-v_i\end{bmatrix}
=\begin{bmatrix}r_{u,i}\\r_{v,i}\end{bmatrix}.
```

This is a residual vector, with two components in pixels. In the picture, a common prediction offset changes the arrows together; a mistaken observation changes only one arrow. An added vertical offset on the fourth observation represents measurement error. Its positive sign reduces the prediction residual.

```python
observed = np.array([[100.,80.],[200.,80.],[100.,180.],[200.,180.]])
predicted = np.array([[103.,84.],[198.,81.],[100.,177.],[201.,182.]])

def residual_experiment(dx=0., dy=0., last_observation_dy=0.):
    measurements = observed.copy()
    measurements[-1,1] += last_observation_dy
    estimates = predicted + np.array([dx,dy])
    residual = estimates - measurements
    fig, ax = plt.subplots(figsize=(7,5))
    ax.scatter(*measurements.T, label=text('измерено','observed'), color='#5470c6')
    ax.scatter(*estimates.T, marker='x', label=text('прогноз','predicted'), color='#dd9955')
    ax.quiver(measurements[:,0], measurements[:,1], residual[:,0], residual[:,1],
              angles='xy', scale_units='xy', scale=1, color='#dd9955', width=.006)
    for i, point in enumerate(measurements):
        ax.annotate(str(i+1), point+np.array([-5.,-8.]))
    ax.set(xlim=(60,240), ylim=(225,40), xlabel='u, px', ylabel='v, px')
    ax.set_aspect('equal'); ax.grid(alpha=.2); ax.legend()
    fig.tight_layout()
    print(text('Остатки, px:','Residuals, px:'), residual)
    return fig

fig = residual_experiment()
display(fig); plt.close(fig)
```

```text
Residuals, px: [[ 3.  4.]
 [-2.  1.]
 [ 0. -3.]
 [ 1.  2.]]
```

![Figure 1](../../assets/estimation1/en/figure-01.png)

## One arrow and one distance

The first point is displaced by 3 horizontally and 4 vertically. Its right triangle gives $3^2+4^2=9+16=25$, followed by $\sqrt{25}=5$ pixels. Squared pixels inside the root become pixels again.

```math
d_i=\|\mathbf r_i\|=\sqrt{r_{u,i}^2+r_{v,i}^2}.
```

The double bars mean the vector length introduced in G01. The remaining lengths are $\sqrt5\approx2.236$, $3$, and $\sqrt5\approx2.236$ pixels. These are four distances in the image plane, rather than separate horizontal and vertical errors.

Simply averaging the **signed** components gives $(3-2+0+1)/4=0.5$ horizontally and $(4+1-3+2)/4=1$ vertically. Those values help reveal a common offset, but do not measure the whole mismatch: opposite arrows cancel.

```python
r = predicted - observed
lengths = np.sqrt(np.sum(r*r, axis=1))
print(text('Длины стрелок:','Arrow lengths:'), lengths)
print(text('Средний вектор:','Mean vector:'), np.mean(r, axis=0))
cancel = np.array([[5.,0.],[-5.,0.]])
print(text('Противоположные стрелки:','Opposite arrows:'), cancel.mean(axis=0))
print(text('Но их длины:','But their lengths:'), np.linalg.norm(cancel, axis=1))
```

```text
Arrow lengths: [5.       2.236068 3.       2.236068]
Mean vector: [0.5 1. ]
Opposite arrows: [0. 0.]
But their lengths: [5. 5.]
```

## Sometimes the divisor is four, sometimes eight

The sum of squared components is

```math
\begin{aligned}
S&=3^2+4^2+(-2)^2+1^2+0^2+(-3)^2+1^2+2^2,\\
S&=9+16+4+1+0+9+1+4=44\text{ px}^2.
\end{aligned}
```

Here $S$ stores a sum. Four points contain eight components. The **mean squared error per component**, MSE, is therefore $44/8=5.5$ px². Its square root is $\sqrt{5.5}\approx2.3452$ px.

Calibration software often reports a different quantity: the **root mean squared distance per point**. The sum is unchanged, but the divisor counts points: $\sqrt{44/4}=\sqrt{11}\approx3.3166$ px. This course calls that quantity **point RMS**. It is $\sqrt2$ times the component RMSE for two coordinates. A label saying only “RMS” does not specify enough to compare two programs.

```math
\begin{aligned}
L_{\mathrm{MSE}}&=\frac{1}{2N}\sum_{i=1}^N(r_{u,i}^2+r_{v,i}^2),\\
E_{\mathrm{point}}&=\sqrt{\frac{1}{N}\sum_{i=1}^N d_i^2}.
\end{aligned}
```

$N$ is a positive integer counting the points. The summation sign $\sum$ adds the expression for indices 1 through $N$, inclusive. For $N=4$, it is exactly the eight squares above. An empty set has no defined mean error.

The **mean absolute error per component**, MAE, first removes each sign: $3+4+2+1+0+3+1+2=16$, then $16/8=2$ px. This differs from the average arrow length, which is $(5+\sqrt5+3+\sqrt5)/4\approx3.1180$ px. Absolute component values and vector lengths are different operations.

```python
def error_metrics(measurements, estimates):
    measurements = np.asarray(measurements, dtype=float)
    estimates = np.asarray(estimates, dtype=float)
    if measurements.shape != estimates.shape or measurements.ndim != 2 or measurements.shape[1] != 2 or not len(measurements):
        raise ValueError('two nonempty arrays of matching shape (N, 2) are required')
    if not np.isfinite(measurements).all() or not np.isfinite(estimates).all():
        raise ValueError('coordinates must be finite')
    residual = estimates-measurements
    square_sum = np.sum(residual*residual)
    return {'SSE_px2': float(square_sum),
            'component_MAE_px': float(np.mean(np.abs(residual))),
            'component_MSE_px2': float(np.mean(residual*residual)),
            'component_RMSE_px': float(np.sqrt(np.mean(residual*residual))),
            'point_RMS_px': float(np.sqrt(square_sum/len(residual))),
            'mean_point_distance_px': float(np.mean(np.linalg.norm(residual,axis=1)))}

for name, value in error_metrics(observed,predicted).items(): print(name, value)
assert np.isclose(error_metrics(observed,predicted)['point_RMS_px'], np.sqrt(11))
```

```text
SSE_px2 44.0
component_MAE_px 2.0
component_MSE_px2 5.5
component_RMSE_px 2.345207879911715
point_RMS_px 3.3166247903554
mean_point_distance_px 3.118033988749895
```

## A long arrow can pull the entire fit

The fourth observed $v$ is now mistakenly increased by 40. Its residual changes from $182-180=2$ to $182-220=-38$ px. The square becomes $1444$ instead of $4$ px². A single correspondence error outweighs the other points. Squared error is smooth and convenient for fitting, but gives large residuals substantial influence.

A gentler example is the Huber function. For one residual component $r$ and a positive threshold $\delta$, it follows half the square near zero and grows linearly farther away:

```math
\rho(r)=\begin{cases}
r^2/2,&|r|\le\delta,\\
\delta(|r|-\delta/2),&|r|>\delta.
\end{cases}
```

Here $\delta=3$ px. A residual of 2 gives $2^2/2=2$ px²; a residual of 10 gives $3(10-1.5)=25.5$ px² instead of $10^2/2=50$. Both branches give $4.5$ at the boundary 3, so the value does not jump. The factor one half is explicit: this is a separate criterion, not the previous MSE with a factor silently removed.

A gentler loss does not turn a false correspondence into a correct one. The residual map still matters. Consistent radial arrows may indicate incorrect distortion; a common offset may indicate a wrong principal point; one unusual corner may indicate a measurement problem. Each hypothesis needs another calculation and image, beyond a single RMS value.

```python
bad = observed.copy(); bad[-1,1] += 40
print('baseline:',error_metrics(observed,predicted))
print('one false corner:',error_metrics(bad,predicted))
def huber(residual, delta=3.):
    if delta <= 0: raise ValueError('delta must be positive')
    absolute=np.abs(residual)
    return np.where(absolute<=delta, .5*absolute**2, delta*(absolute-.5*delta))
values=np.linspace(-12,12,241)
fig,ax=plt.subplots(figsize=(7,3.5))
ax.plot(values,.5*values**2,label=r'$r^2/2$')
ax.plot(values,huber(values),label=text('Хьюбер, порог 3 px','Huber, threshold 3 px'))
ax.set(xlabel='r, px',ylabel=text('штраф, px²','penalty, px²'));ax.legend();ax.grid(alpha=.2)
fig.tight_layout();display(fig);plt.close(fig)
```

```text
baseline: {'SSE_px2': 44.0, 'component_MAE_px': 2.0, 'component_MSE_px2': 5.5, 'component_RMSE_px': 2.345207879911715, 'point_RMS_px': 3.3166247903554, 'mean_point_distance_px': 3.118033988749895}
one false corner: {'SSE_px2': 1484.0, 'component_MAE_px': 6.5, 'component_MSE_px2': 185.5, 'component_RMSE_px': 13.619838471876236, 'point_RMS_px': 19.261360284258224, 'mean_point_distance_px': 12.062305898749052}
```

![Figure 2](../../assets/estimation1/en/figure-02.png)

## A good fit is not yet a camera check

With enough parameters, predictions can pass almost exactly through the fitting corners. That does not guarantee correct pixels in another photograph. Images are separated into three groups before fitting:

- **Fit:** these observations change the parameters.
- **Selection:** separate views help choose the distortion model, threshold, and stopping point.
- **Final evaluation:** additional views are inspected after selection. Their score is not used for another round of tuning.

Randomly splitting corners from a single image does not replace splitting views: neighboring corners share a pose and many detector errors. An unknown target pose in a new photograph also has to be estimated. In the R03 calibration experiment, some points in the new image will estimate only its pose. Other points will test predictions with the intrinsics and distortion **frozen**. That additional use of observations will be recorded separately.

A pixel threshold depends on image scale and measurement precision. One pixel after halving an image corresponds to two original pixels. A good score near the image center says little about its edges when no observations cover them.

```python
# Illustrative view IDs, not a claim that these files are supplied here.
split={'fit':['view01','view02','view03'], 'selection':['view04'], 'test':['view05']}
groups=[set(ids) for ids in split.values()]
assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i+1,len(groups)))
print(split)
print('scaled by 1/2:',error_metrics(observed/2,predicted/2))
print('RMS ratio:',error_metrics(observed/2,predicted/2)['point_RMS_px']/error_metrics(observed,predicted)['point_RMS_px'])
```

```text
{'fit': ['view01', 'view02', 'view03'], 'selection': ['view04'], 'test': ['view05']}
scaled by 1/2: {'SSE_px2': 11.0, 'component_MAE_px': 1.0, 'component_MSE_px2': 1.375, 'component_RMSE_px': 1.1726039399558574, 'point_RMS_px': 1.6583123951777, 'mean_point_distance_px': 1.5590169943749475}
RMS ratio: 0.5
```

## A different set of arrows

Three points have residuals $(1,0)$, $(-1,0)$, and $(0,2)$ px. The mean horizontal residual is zero. Does that mean the camera is exact? What are the component MSE and point RMS? Does halving the image change those quantities in the same way?

<details>
<summary>Worked answer</summary>

The zero horizontal mean comes from $1+(-1)+0=0$. Two arrows canceled in the sum without disappearing. The squared sum is $1+1+4=6$ px². Six components give MSE $6/6=1$ px². Three points give point RMS $\sqrt{6/3}=\sqrt2\approx1.4142$ px. Halving coordinates quarters their squares, so MSE becomes $0.25$ px². RMS halves to $0.7071$ px. Resizing the file did not itself correct the camera's error in the scene.

</details>

In the next experiment, residuals will guide changes to unknown parameters. Before that happens, every arrow already has a defined sign, every mean an explicit divisor, and the final check its own observations.
