[Jupyter notebook](../../notebooks/en/sfm-01.ipynb)


# R04. The Same Detail in Two Photographs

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

The camera moves and a corner of the mug's printed pattern moves to another pixel. The surface itself stays put. Linking the two images of that corner will eventually provide two rays towards one 3D point. For now, though, the only observations are two tables of image intensities.

One dark pixel carries little identity. Thousands of pixels in the image are dark. A neighbourhood is more distinctive: it records where the image becomes lighter, darker, or crosses an edge. A numerical description of that neighbourhood is a **descriptor**. It proposes a correspondence; it does not prove that the same surface was found.

## Comparing two small patterns

A 2 × 2 patch is enough for the first calculation. Intensities range from 0 to 255 here. These are processed image values, not photon counts. Reading row by row gives the top-left, top-right, bottom-left, and bottom-right entries.

```math
P=\begin{bmatrix}10&20\\40&30\end{bmatrix},\qquad
Q=\begin{bmatrix}12&21\\39&31\end{bmatrix},\qquad
B=\begin{bmatrix}12&20\\38&33\end{bmatrix}.
```

$P$ is the original patch; $Q$ and $B$ are two candidates in the other frame. Order matters: rearranging entries changes the pattern. Subtracting corresponding entries for $Q$ gives $[2,1,-1,1]$. Squaring removes the sign of each discrepancy, and adding the four squares gives:

```math
\begin{aligned}
D_Q^2&=(12-10)^2+(21-20)^2+(39-40)^2+(31-30)^2\\
&=4+1+1+1=7,\\
D_B^2&=2^2+0^2+(-2)^2+3^2=17.
\end{aligned}
```

This is SSD, the sum of squared differences, measured in squared intensity units. Taking the square root returns intensity units: $D_Q=\sqrt{7}\approx2.646$ and $D_B=\sqrt{17}\approx4.123$. Candidate $Q$ is closer. In the general expression, $p_i$ and $q_i$ are descriptor entries, $i$ runs through their indices, and $m$ is the number of entries:

```math
D(P,Q)=\sqrt{\sum_{i=1}^{m}(q_i-p_i)^2}.
```

Here $m=4$. An 8 × 8 patch would contribute 64 terms. The sum becomes longer; the operation stays the same.

```python
P = np.array([10., 20., 40., 30.])
Q = np.array([12., 21., 39., 31.])
B = np.array([12., 20., 38., 33.])
for name, patch in [('Q', Q), ('B', B)]:
    difference = patch-P
    print(name, 'difference:', difference, 'squares:', difference**2,
          'SSD:', difference@difference, 'D:', np.linalg.norm(difference))
fig, axes = plt.subplots(1, 3, figsize=(8, 3))
for ax, patch, name in zip(axes, [P, Q, B], ['P', 'Q', 'B']):
    ax.imshow(patch.reshape(2, 2), cmap='gray', vmin=0, vmax=50)
    for index, value in enumerate(patch):
        ax.text(index%2, index//2, str(int(value)), ha='center', va='center', color='tab:red')
    ax.set(title=name, xticks=[], yticks=[])
plt.show()
```

```text
Q difference: [ 2.  1. -1.  1.] squares: [4. 1. 1. 1.] SSD: 7.0 D: 2.6457513110645907
B difference: [ 2.  0. -2.  3.] squares: [4. 0. 4. 9.] SSD: 17.0 D: 4.123105625617661
```

![Figure 1](../../assets/sfm1/en/figure-01.png)

## Nearest does not yet mean reliable

A striped fabric gives each stripe many almost identical neighbours. A nearest-neighbour search still picks a winner even when first and second place are practically tied. The comparison therefore uses **two** distances: $D_1$ to the best candidate and $D_2$ to the runner-up. Their ratio $r=D_1/D_2$ is dimensionless and lies between 0 and 1 when $D_2>0$.

For these patches, $r=\sqrt{7}/\sqrt{17}\approx0.642$. A threshold $\tau=0.8$ accepts the pair because $0.642<0.8$. If the second-best distance were 2.7, the ratio would become $2.646/2.7\approx0.980$: the two candidates are too similar, so the match is rejected. A smaller threshold is stricter. The number 0.8 is an experimental setting, not a probability of correctness.

The ratio of squared distances would be $7/17\approx0.412$. Comparing it with the same threshold 0.8 would change the test. The equivalent SSD threshold is $\tau^2=0.64$. Two identical candidates can both have zero distance. The expression $0/0$ is undefined; the code rejects this ambiguous case.

A reverse search adds another check. Suppose feature A selects feature B. If B prefers a different feature A₂ when searching backwards, A↔B is not mutual. Requiring mutual nearest neighbours removes some many-to-one matches. It does not distinguish two mutually similar but physically different windows.

```python
matches = sm.match_descriptors(P[None, :], np.stack([Q, B]), ratio=.8)
print('D:', matches['distances'])
print('ratio:', matches['ratios'], 'accepted:', matches['accepted'])
ambiguous = sm.match_descriptors(P[None, :], np.stack([P, P]), ratio=.8)
print(tr('Два одинаковых кандидата:', 'Two identical candidates:'), ambiguous['accepted'])
many = sm.match_descriptors([[0., 0.], [.1, 0.]], [[0., 0.], [10., 10.]])
print(tr('Взаимные пары:', 'Mutual pairs:'), many['pairs'])
```

```text
D: [[2.645751 4.123106]]
ratio: [0.641689] accepted: [ True]
Two identical candidates: [False]
Mutual pairs: [[0 0]]
```

## Why a corner makes a useful feature

A white wall hardly changes under a small shift. Across a straight edge, a shift is visible; along the edge, it is nearly invisible. A corner changes in both directions. This distinction can be measured without knowing what the object is called.

Let $I(u,v)$ be intensity at horizontal coordinate $u$ and downward vertical coordinate $v$. A central difference estimates the horizontal gradient: $g_x=[I(u+1,v)-I(u-1,v)]/2$. Neighbouring values 10 and 14 give $g_x=(14-10)/2=2$ intensity units per pixel. Similarly, $g_y=[I(u,v+1)-I(u,v-1)]/2$. The denominator is 2 because these neighbours are two pixels apart.

For a small shift $h=(h_x,h_y)$, the intensity change is approximately $g_xh_x+g_yh_y$. With $g_x=2$, $g_y=3$, and a shift of $(0.1,0.2)$ pixels, the change is $2\cdot0.1+3\cdot0.2=0.8$ intensity units. This is the linear approximation from M03; a large shift requires comparing the image again.

Squaring the change is ordinary multiplication:

```math
(g_xh_x+g_yh_y)^2=g_x^2h_x^2+2g_xg_yh_xh_y+g_y^2h_y^2.
```

Summing over the neighbourhood collects the coefficients into a matrix $S$:

```math
S=\begin{bmatrix}\sum g_x^2&\sum g_xg_y\\\sum g_xg_y&\sum g_y^2\end{bmatrix},\qquad
\Delta\mathrm{SSD}\approx h^\mathsf{T}Sh.
```

Transposition turns the shift column into a row. The product is one number: the approximate sum of squared changes. Three gradient observations $(2,0)$, $(0,3)$, and $(2,3)$ give $S_{11}=4+0+4=8$, $S_{12}=0+0+6=6$, and $S_{22}=0+9+9=18$:

```math
S=\begin{bmatrix}8&6\\6&18\end{bmatrix}.
```

A shift $(1,0)$ gives 8; a shift $(0,1)$ gives 18. Testing only the coordinate axes is insufficient: a diagonal edge changes along both axes but stays unchanged along itself. The matrix's **eigenvalues** measure change along its own perpendicular directions. Both are positive here: about 5.190 and 20.810. An ideal straight edge has a zero eigenvalue.

For a symmetric 2 × 2 matrix, these values need no hidden solver. The unknown is a nonzero direction $q=(q_x,q_y)$ that the matrix stretches while preserving its line: $Sq=\lambda q$. The number $\lambda$ is the stretch factor. Moving the right-hand side to the left gives $(S-\lambda I)q=0$, where the identity matrix $I$ leaves a vector unchanged. Subtracting $\lambda I$ changes only the diagonal entries.

```math
\begin{bmatrix}8-\lambda&6\\6&18-\lambda\end{bmatrix}
\begin{bmatrix}q_x\\q_y\end{bmatrix}
=\begin{bmatrix}0\\0\end{bmatrix}.
```

These two equations must allow at least one vector other than $(0,0)$. If the matrix is invertible, multiplying by its inverse leaves only the zero solution. The required matrix is therefore singular: its determinant is zero. For a 2 × 2 matrix, the determinant is the product along the main diagonal minus the product along the other diagonal. The condition becomes $(8-\lambda)(18-\lambda)-6\cdot6=0$.

Expanding the brackets gives $(8-\lambda)(18-\lambda)=144-8\lambda-18\lambda+\lambda^2$. Subtracting 36 leaves $\lambda^2-26\lambda+108=0$. The number 26 is the trace $T$, the sum of the original matrix's diagonal: $8+18=26$. The number 108 is its determinant $D=8\cdot18-6\cdot6=144-36=108$.

Completing the square solves this equation. In $(\lambda-13)^2$, twice 13 produces the required term $-26\lambda$, but also introduces $13^2=169$. Adding 169 to both sides gives:

```math
\begin{aligned}
\lambda^2-26\lambda+108&=0,\\
\lambda^2-26\lambda&=-108,\\
\lambda^2-26\lambda+169&=-108+169=61,\\
(\lambda-13)^2&=61,\\
\lambda-13&=\pm\sqrt{61},\\
\lambda&=13\pm\sqrt{61}.
\end{aligned}
```

Both signs matter: a positive number and its negative have the same square. Since $\sqrt{61}\approx7.810$, the values are $13-7.810\approx5.190$ and $13+7.810\approx20.810$.

The equations also recover the directions. The first row gives $(8-\lambda)q_x+6q_y=0$, hence $q_y=(\lambda-8)q_x/6$. Setting $q_x=1$ gives $q_y\approx-0.468$ for the smaller value and $q_y\approx2.135$ for the larger one. These define two shift lines; changing vector length leaves its line unchanged. Dividing each vector by its length makes $\|q\|=1$. Then $q^\mathsf{T}Sq=q^\mathsf{T}(\lambda q)=\lambda(q^\mathsf{T}q)=\lambda$. A small displacement $\varepsilon$ along this direction gives $h=\varepsilon q$ and an SSD change of approximately $\varepsilon^2\lambda$. The smaller eigenvalue now has a direct image meaning: it describes the least visible direction of a small shift.

The Harris score is $H=D-kT^2$. With $k=0.04$, it becomes $H=108-0.04\cdot676=80.96$. An edge with matrix $\mathrm{diag}(25,0)$ gives $0-0.04\cdot625=-25$. A constant patch gives 0. A threshold depends on intensity scale and window size: doubling all gradients multiplies $S$ by four and $H$ by sixteen. This small calculation explains feature distinctiveness. The later real reconstruction uses SIFT rather than this small Harris calculation.

```python
S = sm.structure_tensor([2, 0, 2], [0, 3, 3])
print('S:', S, 'eigenvalues:', np.linalg.eigvalsh(S))
print('trace:', np.trace(S), 'det:', np.linalg.det(S), 'Harris:', np.linalg.det(S)-.04*np.trace(S)**2)
u, v = np.meshgrid(np.arange(17), np.arange(17))
patches = [np.zeros((17, 17)), (u>=8).astype(float), ((u>=8)&(v>=8)).astype(float)]
fig, axes = plt.subplots(2, 3, figsize=(10, 6))
angles = np.linspace(0, 2*np.pi, 181)
shifts = np.column_stack([np.cos(angles), np.sin(angles)])
for j, (patch, name) in enumerate(zip(patches, [tr('Ровный', 'Flat'), tr('Граница', 'Edge'), tr('Угол', 'Corner')])):
    gx, gy = sm.image_gradients(patch)
    tensor = sm.structure_tensor(gx[4:13,4:13], gy[4:13,4:13])
    response = np.einsum('ni,ij,nj->n', shifts, tensor, shifts)
    axes[0,j].imshow(patch, cmap='gray', vmin=0, vmax=1)
    axes[0,j].set(title=name, xticks=[], yticks=[])
    axes[1,j].plot(np.rad2deg(angles), response)
    axes[1,j].set(xlabel=tr('Направление сдвига [°]', 'Shift direction [°]'), ylabel='hᵀSh', ylim=(-.2,6))
    axes[1,j].grid(alpha=.2)
plt.tight_layout(); plt.show()
```

```text
S: [[ 8.  6.]
 [ 6. 18.]] eigenvalues: [ 5.18975 20.81025]
trace: 26.0 det: 108.00000000000003 Harris: 80.96000000000004
```

![Figure 2](../../assets/sfm1/en/figure-02.png)

## The light changed; the pattern stayed

Auto-exposure might double the intensities and add 17: $Q_i=2P_i+17$. The patch becomes $[37,57,97,77]$, while the ordering of bright and dark locations remains. Raw SSD becomes large. To compare the pattern, subtract its mean and divide by the length of the resulting vector.

For $P$, the mean is $\bar p=(10+20+40+30)/4=25$. The centred vector is $[-15,-5,15,5]$. Its squared length is $225+25+225+25=500$, so its length is $\sqrt{500}\approx22.361$. Division gives $[-0.671,-0.224,0.671,0.224]$. These numbers are dimensionless.

```math
\widetilde p_i=\frac{p_i-\bar p}{\sqrt{\sum_j(p_j-\bar p)^2}}.
```

The second patch has mean $\bar q=2\cdot25+17=67$, leaving $[-30,-10,30,10]$ after subtraction. Its length also doubles, so the normalized entries agree. This property holds for a positive intensity multiplier and a constant offset while values remain unclipped. A negative multiplier reverses the pattern; saturation destroys differences. A constant patch has a zero denominator and carries no contrast to normalize.

Blur is different. It mixes neighbouring intensities and removes detail. Normalization cannot restore what disappeared. Rotation also moves intensities between descriptor entries. A normalized flat patch is therefore a transparent experiment, but a limited general-purpose descriptor.

```python
def patch_experiment(gain=2., offset=17., blur=.0, repeated=False, threshold=.8):
    transformed = np.clip(gain*P+offset, 0, 255)
    # A tiny controlled blur mixes each value with one neighbouring entry.
    # It is not a physical camera blur kernel.
    target = (1-blur)*transformed+blur*np.roll(transformed, 1)
    alternative = target.copy() if repeated else B.copy()
    raw = sm.match_descriptors(P[None,:], np.stack([target, alternative]), threshold)
    normalized = sm.match_descriptors(sm.normalize_descriptors(P[None,:]),
                                      sm.normalize_descriptors(np.stack([target, alternative])), threshold)
    fig, axes = plt.subplots(1, 3, figsize=(8, 3))
    for ax, patch, title in zip(axes, [P,target,alternative], ['P',tr('Изменённая деталь','Changed feature'),tr('Сосед','Neighbour')]):
        ax.imshow(patch.reshape(2,2), cmap='gray',vmin=0,vmax=110)
        ax.set(title=title,xticks=[],yticks=[])
    plt.show()
    print('raw distances:', raw['distances'], 'ratio:', raw['ratios'])
    print('normalized distances:', normalized['distances'], 'ratio:', normalized['ratios'])
    print(tr('Нормированная пара принята:', 'Normalized match accepted:'), normalized['accepted'])
    return raw, normalized
patch_experiment()
```

![Figure 3](../../assets/sfm1/en/figure-03.png)

```text
raw distances: [[86.925255  4.123106]] ratio: [0.047433]
normalized distances: [[0.       0.159223]] ratio: [0.]
Normalized match accepted: [ True]
```

```text
({'pairs': array([[0, 1]]),
  'distances': array([[86.925255,  4.123106]]),
  'best': array([1]),
  'second': array([0]),
  'ratios': array([0.047433]),
  'mutual': array([ True]),
  'accepted': array([ True])},
 {'pairs': array([[0, 0]]),
  'distances': array([[0.      , 0.159223]]),
  'best': array([0]),
  'second': array([1]),
  'ratios': array([0.]),
  'mutual': array([ True]),
  'accepted': array([ True])})
```

In this experiment, gain multiplies intensity and offset adds a constant. The blur parameter controls a small educational mixing of neighbouring entries. The repeated flag creates two identical candidates, making ambiguity explicit. An unchanged pattern passes after normalization; two identical candidates are rejected even when both distances are zero.

## What SIFT adds

The complete COLMAP run needs features at different image sizes and orientations. SIFT finds local extrema in differences between images blurred at neighbouring scales. Candidate location and scale are refined; weak responses and responses stretched along an edge are rejected. Neighbourhood gradients define a reference orientation. The descriptor is built relative to this orientation and feature scale: 4 × 4 regions with 8 direction bins each, giving 128 entries. These are not 128 individual pixel values. [SIFT described by its author](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)

Each gradient votes with its magnitude. For $(g_x,g_y)=(3,4)$, the magnitude is $\sqrt{9+16}=5$ and the angle is $\arctan(4/3)\approx53.13°$. Its fraction between the 45° and 90° bins is $(53.13-45)/45\approx0.181$. A simple linear split gives the 45° bin $5(1-0.181)\approx4.097$ and the 90° bin $5\cdot0.181\approx0.903$. The votes still sum to 5. SIFT also accounts for position within a region and a smooth spatial weight.

Normalizing the vote vector reduces sensitivity to overall contrast. Clipping unusually large entries and normalizing again reduces the influence of individual strong edges. This is more robust than a list of intensities, but reflections, strong viewpoint changes, surface motion, and blur remain problems. Matching descriptors enter R05 as **candidates**, not established 3D points.

## The same candidates in real photographs

The external NVIDIA sequence shows a sculpture from different viewpoints. R09 reconstructs its cameras again from images without loading the supplied camera poses. This example uses `DSC_4034.jpg` and `DSC_4067.jpg`, both 1000 × 665 pixels. It is a new reconstruction, separate from the earlier 117-point scene with known cameras. [Source, licence, and processing](../../data/sfm-example/README.md)

COLMAP stored 829 descriptor-match candidates for this pair; geometric verification retained 820. A small visualization file contains 180 candidates, including 176 retained and 4 rejected pairs. This subset supports inspection rather than estimating the whole pair's error rate.

Green connections represent retained pairs; red connections represent rejected pairs. These verdicts come from COLMAP's geometric verification, whose principle is developed in R05. They are not manual ground-truth labels. The table below preserves feature indices in each image and SIFT descriptor distance. These descriptors are quantized by COLMAP, so their absolute distances cannot be compared with the 2 × 2 patch example. The file does not contain the runner-up and its distance, so the ratio test cannot be reconstructed from a single stored distance.

```python
import json
from PIL import Image
from matplotlib.patches import ConnectionPatch
match_data=json.loads((root/'data/sfm-example/matches.json').read_text(encoding='utf-8'))
real_pairs=match_data['matches']
verified=np.array([m['verified'] for m in real_pairs])
selected=np.r_[np.flatnonzero(~verified),np.flatnonzero(verified)[::9][:18]]
photos=[np.asarray(Image.open(root/'data/sfm-example/images'/entry['name'])) for entry in match_data['images']]
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for ax,photo,entry in zip(axes,photos,match_data['images']):
    ax.imshow(photo);ax.set(title=entry['name'],xticks=[],yticks=[])
for index in selected:
    row=real_pairs[int(index)];color='tab:green' if row['verified'] else 'tab:red'
    connection=ConnectionPatch(row['xy_a'],row['xy_b'],'data','data',axesA=axes[0],axesB=axes[1],
                               color=color,linewidth=.7,alpha=.65)
    fig.add_artist(connection)
    axes[0].plot(*row['xy_a'],'.',color=color);axes[1].plot(*row['xy_b'],'.',color=color)
plt.show()
print('all candidates:',match_data['candidate_count'],'verified:',match_data['verified_count'])
print('display subset:',len(real_pairs),'verified:',int(verified.sum()))
for index in selected[:8]:
    row=real_pairs[int(index)]
    print('feature ids:',row['feature_a'],'->',row['feature_b'],
          'descriptor distance:',round(row['descriptor_l2'],3),'geometric verification:',row['verified'])
```

![Figure 4](../../assets/sfm1/en/figure-04.png)

```text
all candidates: 829 verified: 820
display subset: 180 verified: 176
feature ids: 1129 -> 1617 descriptor distance: 91.755 geometric verification: False
feature ids: 2002 -> 2062 descriptor distance: 145.121 geometric verification: False
feature ids: 2751 -> 2060 descriptor distance: 100.901 geometric verification: False
feature ids: 4198 -> 4210 descriptor distance: 182.132 geometric verification: False
feature ids: 19 -> 230 descriptor distance: 162.099 geometric verification: True
feature ids: 243 -> 429 descriptor distance: 113.362 geometric verification: True
feature ids: 757 -> 2079 descriptor distance: 109.777 geometric verification: True
feature ids: 1060 -> 2219 descriptor distance: 154.583 geometric verification: True
```

## Finding the reason for poor matches

| Observation | Possible cause | A check that distinguishes the cause |
|---|---|---|
| Few features in both frames | Plain surface or strong blur | A magnified patch reveals either missing texture or elongated boundaries; C03/C04 treat these as different changes |
| Many features, but first and second distances are similar | Repeating pattern | Candidate locations lie on neighbouring copies; a stricter ratio removes pairs but creates no information |
| Normalization helps greatly | Overall brightness change | Ranking improves without rearranging features; saturated regions remain poor |
| Mutual checking removes many pairs | Several source features select one target | Feature identifiers reveal the repeated target; changing a threshold cannot create a missing correspondence |
| Attractive matches lie on highlights | The reflection is matched rather than a stationary surface | In a third view, the highlight shifts relative to the object's pattern; geometry then tests this with measurements |

One sharp frame with substantial overlap is more useful than a second sharp frame of an unrelated region. Nonoverlapping views have no correct correspondence to find, however many features the detector returns.

## Two small changes to the experiment

1. The runner-up distance is 3.0 and the best distance is 2.4. What happens under the strict test $r<0.8$?
2. Intensities become $3P+5$, then values above 80 are clipped to 80. Does the normalized descriptor stay unchanged?

<details>
<summary>Worked answer</summary>

The first ratio is $r=2.4/3.0=0.8$. Equality fails a strict threshold. Changing one comparison sign changes this boundary case, so the code and explanation use the same convention.

The second patch is $[35,65,125,95]$ before clipping and $[35,65,80,80]$ afterwards. The last two entries become equal even though the original values were 40 and 30. Normalization removes an overall multiplier and offset; it cannot recover the lost difference. This checks the method's limit on new numbers.

</details>

The next step receives feature identifiers, pixel coordinates, distances, and filtering reasons. A picture of connecting lines is insufficient: reconstructing rays and measuring later errors requires the numerical observations.
