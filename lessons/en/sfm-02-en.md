[Jupyter notebook](../../notebooks/en/sfm-02.ipynb)


# R05. A Match Must Agree with the Cameras

```python
%matplotlib inline
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "sfm_matching.py").exists())
sys.path.insert(0, str(root))
import sfm_matching as sm
np.set_printoptions(precision=6, suppress=True)
LANG = "en"
def tr(ru, en):
    return ru if LANG == "ru" else en
```

Two identical labels on different parts of an object can produce nearly identical descriptors. The previous calculation selected a pair by appearance. A separate constraint now enters: both observations must be explained by one camera pair and one stationary 3D point.

G05 turned a pixel into a ray. Unknown depth leaves many possible points along that ray. Their projections in the second image form a line. The true correspondence lies on that line when the camera model and observations are exact. This is an **epipolar line**. Real measurements replace an exact zero with a narrow tolerance band.

The derivation uses an ideal perspective model without distortion. A camera with appreciable lens distortion requires corrected coordinates before this check: the corresponding locus in a distorted image need not be straight. The real reconstruction below uses SIMPLE_PINHOLE without distortion coefficients; this is a fitting assumption, not confirmation that the source photographs were previously undistorted. Pixel centres use integer coordinates as in G/R; the conversion to COLMAP's convention accounts separately for half a pixel.

## Two parallel cameras

The first camera is at the world origin. The second is shifted right by $b=0.5$ metres. Their axes are parallel, focal length is $f=800$ pixels, and principal point is $(c_x,c_y)=(319.5,239.5)$ pixels. The baseline $b$ is a positive distance between camera centres. Point $P=(0.2,0.1,4)$ is measured in metres.

Coordinates remain unchanged in the first camera. In the second, subtracting the camera centre gives $X_2=0.2-0.5=-0.3$, $Y_2=0.1$, and $Z_2=4$. Projection gives:

```math
\begin{aligned}
u_1&=800\frac{0.2}{4}+319.5=359.5,&v_1&=800\frac{0.1}{4}+239.5=259.5,\\
u_2&=800\frac{-0.3}{4}+319.5=259.5,&v_2&=800\frac{0.1}{4}+239.5=259.5.
\end{aligned}
```

Both vertical coordinates equal 259.5. A different depth along the same first-camera ray would move the second projection horizontally. Candidate $(259.5,262.5)$ therefore misses the line by 3 pixels. Candidate $(200,259.5)$ lies on the line, but this does not prove that the depth or feature identity is correct. Geometric checking narrows the choice; it does not recognize the object.

```python
K = np.array([[800.,0,319.5],[0,800.,239.5],[0,0,1]])
point = np.array([.2,.1,4.])
def pinhole(point):
    h = K@point
    return h[:2]/h[2]
first = pinhole(point)
second = pinhole(point-np.array([.5,0,0]))
print('first:',first,'second:',second)
depths = np.array([2.,3.,4.,6.,10.])
ray = np.linalg.inv(K)@np.r_[first,1.]
candidates = np.array([pinhole(z*ray-np.array([.5,0,0])) for z in depths])
fig,ax=plt.subplots(figsize=(8,3))
ax.axhline(first[1],color='tab:blue',label=tr('Эпиполярная линия','Epipolar line'))
ax.scatter(candidates[:,0],candidates[:,1],label=tr('Разные глубины одного луча','Different depths on one ray'))
for xy,z in zip(candidates,depths): ax.annotate(f'{z:g} m',xy,xytext=(0,8),textcoords='offset points')
ax.scatter([second[0]],[second[1]+3],color='tab:red',marker='x',s=90,label=tr('Промах +3 px','Mismatch +3 px'))
ax.set(xlabel='u₂ [px]',ylabel='v₂ [px]',ylim=(267,252));ax.legend();ax.grid(alpha=.2)
plt.show()
```

```text
first: [359.5 259.5] second: [259.5 259.5]
```

![Figure 1](../../assets/sfm2/en/figure-01.png)

## From the line to the essential matrix

Parallel cameras need no matrix to express the constraint: $v_2=v_1$. Rotated cameras need notation that preserves the same geometry. First remove pixel scale and use ray coordinates:

```math
x_1=K_1^{-1}\begin{bmatrix}u_1\\v_1\\1\end{bmatrix},\qquad
x_2=K_2^{-1}\begin{bmatrix}u_2\\v_2\\1\end{bmatrix}.
```

$K_1$ and $K_2$ are known intrinsic matrices. Both rays here have a third component of 1: $x_1=(0.05,0.025,1)$ and $x_2=(-0.075,0.025,1)$. For example, the first component is $(359.5-319.5)/800=40/800=0.05$. Ray components are dimensionless; distance along the ray remains unknown.

Rotation $R$ and translation $t$ transform first-camera coordinates into second-camera coordinates: $X_2=RX_1+t$. Translation differs from camera centre: the second parallel camera is centred at $(0.5,0,0)$, but this transformation has $t=(-0.5,0,0)$ metres. Substituting $X_1=Z_1x_1$ and $X_2=Z_2x_2$ gives $Z_2x_2=Z_1Rx_1+t$. Directions $x_2$ and $Rx_1$ and vector $t$ lie in one plane.

The cross product $t\times Rx_1$ is perpendicular to that plane. Its dot product with $x_2$ is therefore zero. For vectors $t=(t_x,t_y,t_z)$ and $a=(a_x,a_y,a_z)$, the operation expands to:

```math
t\times a=\begin{bmatrix}t_ya_z-t_za_y\\t_za_x-t_xa_z\\t_xa_y-t_ya_x\end{bmatrix}
=\underbrace{\begin{bmatrix}0&-t_z&t_y\\t_z&0&-t_x\\-t_y&t_x&0\end{bmatrix}}_{[t]_{\times}}a.
```

$`[t]_{\times}`$ names this particular matrix constructed from the three translation entries; it is not another unknown. With $t=(-0.5,0,0)$ and $a=x_1$, the result is $(0,0.5,-0.0125)$. The zero check is $(-0.075)\cdot0+0.025\cdot0.5+1\cdot(-0.0125)=0$.

Combining the two matrices gives the **essential matrix** $`E=[t]_{\times} R`$. It relates ray directions:

```math
x_2^\mathsf{T}E x_1=0.
```

Transposition makes the second ray a row and the product gives one number. With translation measured in metres, this number has metre units, but the zero equation does not determine the overall scale of $E$: multiplying every entry by 10 changes nothing. Consequently this constraint cannot give the camera baseline in metres. R06 makes that scale ambiguity explicit.

## The fundamental matrix works with pixels

Write homogeneous pixel columns as $p_1=(u_1,v_1,1)$ and $p_2=(u_2,v_2,1)$. Substitute $x_1=K_1^{-1}p_1$ and $x_2=K_2^{-1}p_2$ above. Transposing a product reverses the order: $(AB)^\mathsf{T}=B^\mathsf{T}A^\mathsf{T}$.

```math
\begin{aligned}
0&=(K_2^{-1}p_2)^\mathsf{T}E(K_1^{-1}p_1)\\
&=p_2^\mathsf{T}(K_2^{-1})^\mathsf{T}EK_1^{-1}p_1\\
&=p_2^\mathsf{T}Fp_1,\\
F&=K_2^{-\mathsf{T}}EK_1^{-1}.
\end{aligned}
```

$K_2^{-\mathsf{T}}$ means inverse followed by transpose. The result $F$ is the **fundamental matrix**. It combines relative pose with lens parameters. Pixel correspondences can estimate it without known $K$, but recovering metric camera geometry still requires calibration. Multiplication by any nonzero scalar preserves all lines. Its entries do not share one simple physical unit: a homogeneous pixel column mixes pixel coordinates with an appended unit entry.

For the parallel cameras, choosing a convenient overall scale gives:

```math
F=\begin{bmatrix}0&0&0\\0&0&1\\0&-1&0\end{bmatrix},\qquad
Fp_1=\begin{bmatrix}0\\1\\-v_1\end{bmatrix}.
```

The three entries $l_2=Fp_1=(a,b,c)$ describe the line $au_2+bv_2+c=0$. Here it reduces to $v_2-v_1=0$. A general camera pair gives tilted lines. The Euclidean distance from a point to a line is

```math
d_2=\frac{|au_2+bv_2+c|}{\sqrt{a^2+b^2}}.
```

The numerator measures equation error; the denominator removes arbitrary coefficient scale. Line $(0,2,-519)$ and observation $(259.5,262.5)$ give $|0+525-519|/2=3$ pixels. Without the denominator, doubling the same line would double the alleged error despite an unchanged picture. When $a=b=0$, the distance is undefined: this is not an ordinary image line.

```python
F_parallel = sm.fundamental_from_pose(K,K,np.eye(3),[-.5,0,0])
line = F_parallel@np.r_[first,1.]
bad = second+[0,3]
print('E:',sm.skew([-.5,0,0]))
print('F:',F_parallel)
print('line:',line)
print('line distance [px]:',sm.point_line_distance(line,bad))
print('distance after rescaling F:',sm.point_line_distance(37*line,bad))
```

```text
E: [[ 0.  -0.   0. ]
 [ 0.   0.   0.5]
 [-0.  -0.5  0. ]]
F: [[ 0.        0.        0.      ]
 [ 0.        0.        0.000625]
 [ 0.       -0.000625  0.      ]]
line: [ 0.        0.000625 -0.162188]
line distance [px]: 2.9999999999999805
distance after rescaling F: 2.9999999999999987
```

## When both observations are noisy

Point-to-line distance treats the first observation as exact. Usually both are noisy. Define one scalar constraint $r=p_2^\mathsf{T}Fp_1$ and four coordinate corrections $\delta=(\delta u_1,\delta v_1,\delta u_2,\delta v_2)$. For small corrections, M03 gives $r_{\mathrm{new}}\approx r+g\cdot\delta$, where $g$ contains four derivatives:

```math
g=\big((F^\mathsf{T}p_2)_1,\ (F^\mathsf{T}p_2)_2,\ (Fp_1)_1,\ (Fp_1)_2\big).
```

Subscript 1 means the first column entry; subscript 2 means the second. Third entries are absent because the appended homogeneous ones do not move. Cancelling the linearized error requires $g\cdot\delta=-r$. The shortest correction is parallel to $g$: any perpendicular addition increases length without changing the dot product. Write $\delta=ag$. Then $a\|g\|^2=-r$, so $a=-r/\|g\|^2$, and the squared correction length is $r^2/\|g\|^2$.

This is the **Sampson error**. The lesson uses its square root so the threshold is in pixels:

```math
d_S=\sqrt{\frac{(p_2^\mathsf{T}Fp_1)^2}{(Fp_1)_1^2+(Fp_1)_2^2+(F^\mathsf{T}p_2)_1^2+(F^\mathsf{T}p_2)_2^2}}.
```

For a horizontal epipolar line, $r=v_2-v_1=3$ and $g=(0,-1,0,1)$. Thus $\|g\|^2=2$, $d_S^2=9/2=4.5$ square pixels, and $d_S=\sqrt{4.5}\approx2.121$ pixels. The vertical corrections are $+1.5$ and $-1.5$ pixels: the observations meet halfway. This is not simply half of 3 pixels. The entire four-component correction has length $\sqrt{1.5^2+1.5^2}$.

This is a local approximation to joint geometric error, not an exact optimization of a 3D point. It can be unreliable for a badly incorrect pair or a degenerate configuration. R08 will use actual reprojection through points and cameras. A threshold for $d_S$, a threshold for $d_S^2$, and a one-sided line-distance threshold are different conventions.

```python
print('Sampson distance [px]:',sm.sampson_distance(F_parallel,[first],[bad])[0])
g=np.array([0.,-1.,0.,1.]);r=3.
delta=-r*g/(g@g)
print('delta [px]:',delta,'norm [px]:',np.linalg.norm(delta),'remaining linear error:',r+g@delta)
```

```text
Sampson distance [px]: 2.1213203435596597
delta [px]: [-0.   1.5 -0.  -1.5] norm [px]: 2.1213203435596424 remaining linear error: 0.0
```

## Estimating F before the cameras are known

So far, a known pose produced $F$. Reconstruction reverses the problem: correspondences are known but cameras are not. Each pair supplies one equation. Expanding its nine matrix entries gives:

```math
u_2u_1f_{11}+u_2v_1f_{12}+u_2f_{13}
+v_2u_1f_{21}+v_2v_1f_{22}+v_2f_{23}
+u_1f_{31}+v_1f_{32}+f_{33}=0.
```

The coordinate products are known. They form a row of matrix $A$; the entries of $F$, read row by row, form column $f$. Pair $(u_1,v_1)=(2,3)$ and $(u_2,v_2)=(4,5)$ contributes $[8,12,4,10,15,5,2,3,1]$. For instance, 8 is $4\cdot2$ and 10 is $5\cdot2$. Together the pairs give $Af\approx0$.

The zero vector formally solves the equation but describes no lines. Fixing $\|f\|=1$ excludes it. In M04, SVD identified directions that a matrix distinguishes strongly or weakly. Here the right singular vector with smallest singular value minimizes $\|Af\|$ subject to $\|f\|=1$.

The nine entries have an arbitrary common scale, leaving eight independent linear unknowns. The **eight-point method** uses at least eight pairs. Eight is not a universal minimum for epipolar geometry: a seven-point method for $F$ and a five-point method for calibrated $E$ use additional nonlinear constraints. The present method keeps each operation accessible through M04.

### Why coordinates are shifted and rescaled before SVD

Rows of $A$ mix unit entries, coordinates around 1000, and products around a million. That is poor numerical scaling. For each image separately, compute mean position $\bar p$ and mean distance $\bar d$ from it. Subtracting the mean centres the points. Scale $s=\sqrt2/\bar d$ makes their mean distance $\sqrt2$.

Points $(0,0)$, $(2,0)$, $(0,2)$, and $(2,2)$ have mean $(1,1)$. Each is $\sqrt2$ away, so $s=1$ and normalized points become $(\pm1,\pm1)$. Enlarging the original square by 100 and translating it by $(300,200)$ gives centre $(400,300)$ and mean distance $100\sqrt2$. Scale $s=0.01$ recovers the same normalized points.

```math
T=\begin{bmatrix}s&0&-s\bar u\\0&s&-s\bar v\\0&0&1\end{bmatrix},\qquad p'=Tp.
```

This is **numerical conditioning**, not intrinsic-camera normalization by $K^{-1}$. It depends on the current match distribution. The normalized coordinates form $A$ and produce an initial matrix $F'$. Noise usually gives this matrix rank 3. A true epipolar matrix has rank 2: the direction towards the other camera centre maps to zero.

SVD gives $F'=U\mathrm{diag}(s_1,s_2,s_3)V^\mathsf{T}$ with $s_1\ge s_2\ge s_3\ge0$. Replace the last value by zero and retain the others. For example, $(1.2,0.8,0.03)$ becomes $(1.2,0.8,0)$; the sum of squared matrix-entry changes is $0.03^2=0.0009$. This is the closest rank-at-most-2 matrix in squared entry distance, not a guarantee of minimum pixel error.

Finally restore pixel coordinates. Expanding $(T_2p_2)^\mathsf{T}F'(T_1p_1)=0$ gives $F=T_2^\mathsf{T}F'T_1$. The code also divides by the norm of all nine entries. This common scaling leaves the lines unchanged.

```python
square=np.array([[0,0],[2,0],[0,2],[2,2]],float)
print('normal square:',sm.normalize_image_points(square))
print('scaled and shifted:',sm.normalize_image_points(square*100+[300,200])[0])
clean=sm.synthetic_pair(count=24,noise_px=0,outlier_fraction=0)
fit, diagnostics=sm.eight_point(clean['xy1'][:8],clean['xy2'][:8])
print('first normalized A row:',diagnostics['design'][0])
print('A singular values:',diagnostics['singular_values'])
print('F singular values before rank-2:',diagnostics['F_singular_values'])
print('estimated F:',fit)
print(tr('Промах на 16 неиспользованных парах [px]:','Error on 16 unused pairs [px]:'),
      sm.sampson_distance(fit,clean['xy1'][8:],clean['xy2'][8:]).max())
```

```text
normal square: (array([[-1., -1.],
       [ 1., -1.],
       [-1.,  1.],
       [ 1.,  1.]]), array([[ 1.,  0., -1.],
       [ 0.,  1., -1.],
       [ 0.,  0.,  1.]]))
scaled and shifted: [[-1. -1.]
 [ 1. -1.]
 [-1.  1.]
 [ 1.  1.]]
first normalized A row: [ 2.029051 -0.421667 -1.458232 -0.427326  0.088805  0.307109 -1.391446
  0.289163  1.      ]
A singular values: [6.239054 5.292017 2.806848 2.135532 0.615224 0.486692 0.099912 0.007276]
F singular values before rank-2: [0.731844 0.681472 0.      ]
estimated F: [[ 0.        0.000002 -0.004748]
 [ 0.000007  0.       -0.08615 ]
 [ 0.002263  0.083422  0.99277 ]]
Error on 16 unused pairs [px]: 3.2470910082949428e-12
```

## False pairs distort a shared fit

A pair joining different physical features is not a small localization error. A squared-error fit still tries to explain it, so one distant observation can rotate all epipolar lines. Before global refinement, the task is to identify a consistent group.

RANSAC repeats a simple experiment. Draw eight distinct pairs at random, estimate a hypothesis $F$, then test **all** pairs with threshold $d_S\le\tau$. The number passing is its support. Larger support wins; this code breaks ties using the median error of accepted pairs. The matrix is then refitted to the consistent group. Sampling eight pairs does not discard the remaining observations.

How many attempts are needed? Let the true-match fraction be $w=0.8$ and the sample size $s=8$. Under an independent-selection approximation, an all-correct sample has probability $w^s=0.8^8=0.16777216$. One failure has probability $1-w^s=0.83222784$. For $N$ independent attempts, all attempts fail with probability $(1-w^s)^N$. At least one succeeds with probability $1-(1-w^s)^N$.

Requiring a success probability of at least $p=0.99$ gives $(1-w^s)^N\le1-p$. A natural logarithm turns the exponent into a multiplier:

```math
N\ge\frac{\ln(1-p)}{\ln(1-w^s)}.
```

Both logarithms are negative. Dividing by the negative denominator reverses the inequality. The positive result is rounded **up**. The model requires 26 attempts at 80% true matches and 1177 at 50%. A logarithm is the inverse of the exponential: $\ln(e^a)=a$. Here it simply extracts the unknown attempt count from an exponent.

This is an estimate rather than a guarantee. A sample contains no repeated pair: with $M$ correct pairs among $L$ candidates, the exact all-correct probability is $(M/L)((M-1)/(L-1))\ldots((M-7)/(L-7))$. For a large set, $w^8$ approximates it. Also, eight correct observations may lie on a plane or be poorly distributed. The 3000-attempt cap limits runtime; reaching it does not make a weak hypothesis reliable.

```python
for w in [.9,.8,.7,.5]:
    print('inlier fraction:',w,'all-inlier sample probability:',w**8,'trials:',sm.ransac_iterations(w))

def epipolar_experiment(noise_px=.2,outlier_fraction=.25,threshold_px=1.):
    scene=sm.synthetic_pair(count=60,noise_px=noise_px,outlier_fraction=outlier_fraction)
    p,q=scene['xy1'],scene['xy2']
    plain,_=sm.eight_point(p,q)
    robust,accepted,info=sm.ransac_fundamental(p,q,threshold_px=threshold_px,seed=7)
    plain_error=sm.sampson_distance(plain,p,q)
    robust_error=info['distances_px']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,values,title in zip(axes,[plain_error,robust_error],
                             [tr('Все пары одним подбором','One fit to every pair'),tr('Согласованная группа','Consensus fit')]):
        ax.scatter(np.arange(len(p))[~scene['outliers']],values[~scene['outliers']],label=tr('Верные по устройству опыта','True by construction'))
        ax.scatter(np.arange(len(p))[scene['outliers']],values[scene['outliers']],marker='x',label=tr('Подменённые','Corrupted'))
        ax.axhline(threshold_px,color='tab:red',linestyle='--')
        ax.set(xlabel=tr('Номер пары','Pair index'),ylabel='Sampson [px]',title=title,yscale='symlog',ylim=(0,max(100,float(values.max()))))
        ax.legend();ax.grid(alpha=.2)
    plt.tight_layout();plt.show()
    # Known labels measure the experiment afterwards; they never enter fitting.
    print('accepted:',int(accepted.sum()),'correct retained:',int(np.sum(accepted&~scene['outliers'])),
          'false retained:',int(np.sum(accepted&scene['outliers'])))
    print('trials:',info['trials'],'degenerate samples:',info['degenerate_samples'],
          'adaptive target reached:',info['adaptive_target_reached'])
    heldout=sm.synthetic_pair(seed=33,count=30,noise_px=0,outlier_fraction=0)
    print(tr('Медианный промах на новых точках [px]:','Median error on new points [px]:'),
          np.median(sm.sampson_distance(robust,heldout['xy1'],heldout['xy2'])))
    return scene,robust,accepted,info
scene,F_estimate,inliers,run_info=epipolar_experiment()
```

```text
inlier fraction: 0.9 all-inlier sample probability: 0.4304672100000001 trials: 9
inlier fraction: 0.8 all-inlier sample probability: 0.1677721600000001 trials: 26
inlier fraction: 0.7 all-inlier sample probability: 0.05764800999999997 trials: 78
inlier fraction: 0.5 all-inlier sample probability: 0.00390625 trials: 1177
```

![Figure 2](../../assets/sfm2/en/figure-02.png)

```text
accepted: 45 correct retained: 45 false retained: 0
trials: 147 degenerate samples: 0 adaptive target reached: True
Median error on new points [px]: 0.06708049188970976
```

Blue and orange labels exist only because the scene is synthetic: one quarter of its correspondences were deliberately replaced. RANSAC receives none of these labels. It sees two coordinate tables. Testing 30 new points separately checks whether the estimated geometry extends beyond the pairs used to build it.

A larger threshold accepts more pairs, including potentially false ones. An overly small threshold rejects correct noisy measurements. More outliers require more attempts; more noise reduces model precision. These three controls affect different failure causes, so comparisons retain the same scene seed.

## Many consistent pairs do not guarantee depth

R03 related views of a flat target by a homography. If all features lie on one plane, their pixels can satisfy $p_2\sim Hp_1$. Many epipolar matrices then fit the same data: for an appropriate epipole $e_2$, matrix $`F=[e_2]_{\times} H`$ gives zero because a vector is perpendicular to its own cross product. These observations do not uniquely constrain the general reconstruction.

The exact planar experiment gives design matrix $A$ rank below 8, and the code reports degeneracy. Noise can make its rank formally full. A rank check alone therefore cannot detect every planar scene. Homography comparison, parallax, and depth checks in R06 remain necessary. Pure rotation about one centre also produces a homography and provides no depth baseline. Nearly coincident centres give weak parallax: convincing epipolar lines can coexist with extremely uncertain depth.

A large moving surface introduces another danger. RANSAC can select its coherent motion instead of the stationary background. Maximum support means that one model explained more pairs, not that it found the intended static scene. Region annotations and a third image help identify which surface the model actually linked.

```python
rng=np.random.default_rng(2)
plane_first=rng.uniform(-1,1,(20,2))
H=np.array([[1.,.2,3.],[.1,.9,4.],[.03,.05,1.]])
homogeneous_second=sm.homogeneous(plane_first)@H.T
plane_second=homogeneous_second[:,:2]/homogeneous_second[:,2,None]
try:
    sm.eight_point(plane_first,plane_second)
except ValueError as error:
    print(tr('Плоский опыт:','Planar experiment:'),str(error))
for scale in [1.,.5]:
    distance=sm.sampson_distance(F_parallel,[first],[bad])[0]*scale
    print('resize scale:',scale,'equivalent threshold for this mismatch [px]:',distance)
```

```text
Planar experiment: Degenerate matches: the design matrix has rank below eight
resize scale: 1.0 equivalent threshold for this mismatch [px]: 2.1213203435596597
resize scale: 0.5 equivalent threshold for this mismatch [px]: 1.0606601717798299
```

## Real correspondence errors in pixels

The pair from R04 also includes a fundamental matrix estimated by COLMAP. Its entries and observations use integer pixel centres. The same `sampson_distance` therefore applies without an extra coordinate offset inside the formula.

In the saved visualization subset, retained pairs have a median error of about 0.237 pixels; rejected pairs have a median of 22.077 pixels. The largest error is about 352.015 pixels. This measures positional consistency rather than descriptor distance. Similar texture can provide an attractive candidate in a geometrically impossible location.

COLMAP's mask need not match a threshold in the educational experiment: the full algorithm has its own settings and model checks. The saved mask here only colours the measured errors. This matrix was fitted to the pair, so a small residual checks consistency, not independent camera accuracy. Separate points and new views will be needed later.

```python
import json
real=json.loads((root/'data/sfm-example/matches.json').read_text(encoding='utf-8'))
rp=np.array([m['xy_a'] for m in real['matches']])
rq=np.array([m['xy_b'] for m in real['matches']])
rm=np.array([m['verified'] for m in real['matches']])
re=sm.sampson_distance(real['F'],rp,rq)
fig,ax=plt.subplots(figsize=(9,3.8))
for mask,color,label in [(rm,'tab:green',tr('Приняты COLMAP','Retained by COLMAP')),
                         (~rm,'tab:red',tr('Отвергнуты COLMAP','Rejected by COLMAP'))]:
    ax.scatter(np.flatnonzero(mask),re[mask],color=color,label=label)
ax.set(xlabel=tr('Индекс сохранённой пары','Stored pair index'),ylabel='Sampson [px]',yscale='log')
ax.grid(alpha=.2);ax.legend();plt.show()
print('median retained [px]:',np.median(re[rm]))
print('median rejected [px]:',np.median(re[~rm]))
worst=int(np.argmax(re));row=real['matches'][worst]
print('largest error:',re[worst],'feature ids:',row['feature_a'],row['feature_b'])
f=np.asarray(real['F']);pa=np.r_[rp[worst],1.];pb=np.r_[rq[worst],1.]
line2=f@pa;line1=f.T@pb;residual=pb@line2
denominator=np.sum(line2[:2]**2)+np.sum(line1[:2]**2)
print('r:',residual,'denominator:',denominator,'sqrt(r²/denominator):',np.sqrt(residual**2/denominator))
```

![Figure 3](../../assets/sfm2/en/figure-03.png)

```text
median retained [px]: 0.23695415421916652
median rejected [px]: 22.077302683108183
largest error: 352.0149319906098 feature ids: 1129 1617
r: 0.7334259928325928 denominator: 4.341006366289308e-06 sqrt(r²/denominator): 352.01493199060985
```

## Checking a changed example

Both images are reduced by half. In pixel-centre coordinates, $u'=0.5(u+0.5)-0.5=0.5u-0.25$, and similarly for $v$. What happens to the previous 3-pixel vertical error? What happens to a $d_S=1$ pixel threshold if it must retain the same image-space tolerance?

<details>
<summary>Worked answer</summary>

The common offset cancels when subtracting coordinates. The discrepancy becomes $0.5\cdot3=1.5$ pixels in the smaller image. Its Sampson distance is $1.5/\sqrt2\approx1.061$ pixels. Keeping the original tolerance also halves the threshold: 1 becomes 0.5 pixels. Leaving it at 1 makes the test twice as permissive relative to the source image.

The matrix changes too. If $p'_i=A_i p_i$, substituting $p_i=A_i^{-1}p'_i$ gives $F'=A_2^{-\mathsf{T}}FA_1^{-1}$. This is the opposite transformation direction from restoring an eight-point estimate: there the matrix was estimated in normalized coordinates and is mapped back to source coordinates. Substitution into the same constraint keeps the inverse matrices in the correct places.

</details>

The image pair now carries an estimated $F$, coordinates and identifiers of retained observations, a rejected-pair mask, threshold units and value, attempt count, and normalization transforms. Reasons for doubt remain explicit: a plane, weak parallax, major motion, or low support. A bare count of successful matches hides what was actually tested. In R06, calibration converts $F$ to $E$, and depths help select a physically admissible second-camera pose.

[OpenCV's documentation](https://docs.opencv.org/4.13.0/da/de9/tutorial_py_epipolar_geometry.html) also illustrates the connection between rays and epipolar lines. The numbers, synthetic scenes, and diagnostic experiments here are computed by the course code.
