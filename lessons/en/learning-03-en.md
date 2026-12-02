[Jupyter notebook](../../notebooks/en/learning-03.ipynb)


# L03. Adam remembers where a gradient came from

L01 used only the current derivative. L02 introduced Adam. Its update can now be opened without a renderer: one parameter, a sequence of gradients and two memory values. The same operations then return to scene centers, scales and colors.

A gradient can change sign between nearby cameras, making movement oscillate. One parameter can also receive consistently larger derivatives than another, making a shared numerical step awkward. Adam smooths direction and divides it by an estimate of recent gradient scale. This does not guarantee lower loss after every step; memory can continue a movement after the gradient changes sign.

The experiment fits one parameter $\theta$ using loss $(\theta-1)^2/2$. It starts at $\theta=0$ and aims at 1. The table shows the next step **before application**; buttons perform actual updates. A checkpoint can be saved and reopened. A separate button zeros only the two moments while retaining the parameter and counter. Changing β restarts the experiment because bias corrections assume constant memory coefficients.

```python
%matplotlib inline
LANG = 'en'
from pathlib import Path
import sys, math, json, copy, tempfile
import numpy as np
import matplotlib.pyplot as plt
root = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "static_learning_math.py").is_file())
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
import static_learning_math as lm
from camera_math import linear_to_srgb
from render_foundations import flat_scene_image, flat_scene_dumps, flat_scene_loads
t = lambda ru, en: ru if LANG == "ru" else en
import torch
import static_training as st
from render_scene import render_image
```

```python
checkpoint = lm.adam_checkpoint(dict(parameter=0., m=0., v=0., step=0))
completed, trace = lm.continue_adam(checkpoint, 60)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
axes[0].plot([0]+[r["step"] for r in trace], [0]+[r["parameter"] for r in trace])
axes[0].axhline(1, color="#d77a49", linestyle="--")
axes[0].set_xlabel(t("шаг", "step")); axes[0].set_ylabel(t("параметр", "parameter"))
axes[1].plot([r["step"] for r in trace], [r["m_hat"] for r in trace], label=t("исправленное среднее", "corrected mean"))
axes[1].plot([r["step"] for r in trace], [r["gradient"] for r in trace], label=t("текущий градиент", "current gradient"))
axes[1].set_xlabel(t("шаг", "step")); axes[1].legend()
plt.tight_layout(); plt.show()
print("first step:", trace[0])
```

![Figure 1](../../assets/learning3/en/figure-01.png)

```text
first step: {'parameter': 0.09999999900000002, 'm': -0.09999999999999998, 'v': 0.0010000000000000009, 'step': 1, 'gradient': -1.0, 'rate': 0.1, 'm_correction': 0.09999999999999998, 'v_correction': 0.0010000000000000009, 'm_hat': -1.0, 'v_hat': 1.0, 'denominator': 1.00000001, 'update': -0.09999999900000002}
```

## One gradient, two averages

Let the current derivative be $g_t=\partial L/\partial\theta$, where $t$ counts updates from 1. The first moment $m_t$ is a smoothed gradient mean. The second, $v_t$, is a smoothed mean of **squared** gradients, not variance around their mean. Both start at zero: $m_0=v_0=0$.

```math
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
\end{aligned}
```

$\beta_1,\beta_2$ lie between 0 inclusive and 1 exclusive. Zero uses only the current value. Near-one values change the old average slowly. The weights in each sum add to 1, but the initial zeros still contribute to the history.

For readable arithmetic, use $\beta_1=0.9$, $\beta_2=0.99$ and gradient $g_1=0.2$. Then:

```math
\begin{aligned}
m_1&=0.9\cdot0+0.1\cdot0.2=0.02,\\
v_1&=0.99\cdot0+0.01\cdot0.2^2=0.0004.
\end{aligned}
```

Only 10% of the gradient entered the first average, and 1% of its square entered the second. This comes from the zero initialization, not from the loss surface. Our shared trainer normally uses 0.9 and 0.999; 0.99 here keeps the arithmetic short.

## Why divide by one minus a power of β?

With a constant gradient $g$, the first averages are:

```math
\begin{aligned}
m_1&=(1-\beta)g,\\
m_2&=\beta(1-\beta)g+(1-\beta)g=(1-\beta^2)g,\\
m_3&=\beta(1-\beta^2)g+(1-\beta)g=(1-\beta^3)g.
\end{aligned}
```

Expanding the last line gives $\beta-\beta^3+1-\beta=1-\beta^3$. After $t$ steps, the factor is $1-\beta^t$. Dividing by it removes the influence of the initial zero. Each moment uses its own coefficient:

```math
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
```

A hat denotes a corrected value, not a new independent memory. At the first example step, $\widehat m_1=0.02/0.1=0.2$ and $\widehat v_1=0.0004/0.01=0.04$. The original gradient and its square are recovered.

With changing gradients, these are weighted historical averages, not predictions of the next camera. The formula corrects the particular bias caused by zero initialization; it does not remove image noise or repair bad geometry.

## A step from numerator and denominator

The Adam update now uses only known parts:

```math
\theta_t=\theta_{t-1}-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}.
```

$\eta_t\ge0$ is the learning rate; $\varepsilon>0$ is a small denominator offset. The square root restores the squared gradient's original units. The ratio roughly normalizes direction by recent derivative scale. $\varepsilon$ is **outside the square root**; moving it inside changes the algorithm.

With $\theta_0=1$, $\eta_1=0.1$ and $\varepsilon=10^{-8}$, the first step gives:

```math
\begin{aligned}
\sqrt{\widehat v_1}+\varepsilon&=\sqrt{0.04}+10^{-8}=0.20000001,\\
\Delta\theta_1&=-0.1\frac{0.2}{0.20000001}\approx-0.099999995,\\
\theta_1&\approx0.900000005.
\end{aligned}
```

For the first nonzero gradient and small $\varepsilon$, the step magnitude is close to $\eta$, with its sign determined by the gradient. But at $g=10^{-10}$ the offset matters: $g/(|g|+10^{-8})\approx0.009901$. A tiny derivative does not automatically become a full 0.1 step.

If $\theta$ has world units, the moment ratio is dimensionless and $\eta$ has the same units as $\theta$. A log scale or logit uses a dimensionless rate. Numerical rates can look alike in code while their movements mean different things.

## The gradient changes sign before the memory does

The next gradient is $g_2=-0.1$. Its direction opposes the first, but the moments contain both values:

```math
\begin{aligned}
m_2&=0.9\cdot0.02+0.1(-0.1)=0.008,\\
v_2&=0.99\cdot0.0004+0.01\cdot(-0.1)^2=0.000496,\\
1-\beta_1^2&=1-0.81=0.19,\\
1-\beta_2^2&=1-0.9801=0.0199,\\
\widehat m_2&=0.008/0.19\approx0.0421053,\\
\widehat v_2&=0.000496/0.0199\approx0.0249246.
\end{aligned}
```

The corrected direction is still positive. Its root scale is about 0.15787534. At rate 0.1, the parameter decreases again, now by about 0.02666994, reaching $\theta_2\approx0.87333006$. An ordinary step using only $g_2$ would increase it. This is memory, not a sign error.

In the quadratic experiment, the derivative is $\theta-1$ because factor $1/2$ cancels the square's factor of two. Adam can cross the minimum, continue for a while, then return. The parameter plot and the current gradient in the table show that transition directly.

```python
state = dict(parameter=1., m=0., v=0., step=0)
parameter = torch.tensor(1., dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.Adam([parameter], lr=.1, betas=(.9,.99), eps=1e-8)
for gradient in (.2, -.1):
    state = lm.adam_step(state, gradient, rate=.1, beta1=.9, beta2=.99)
    parameter.grad = torch.tensor(gradient, dtype=torch.float64)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    print(state)
    print("PyTorch parameter:", parameter.item())
    assert np.isclose(parameter.item(), state["parameter"], rtol=0, atol=1e-14)
```

```text
{'parameter': 0.9000000049999998, 'm': 0.019999999999999997, 'v': 0.00040000000000000045, 'step': 1, 'gradient': 0.2, 'rate': 0.1, 'm_correction': 0.09999999999999998, 'v_correction': 0.010000000000000009, 'm_hat': 0.2, 'v_hat': 0.04000000000000001, 'denominator': 0.20000001, 'update': 0.09999999500000027}
PyTorch parameter: 0.9000000049999998
{'parameter': 0.8733300637815156, 'm': 0.008, 'v': 0.0004960000000000006, 'step': 2, 'gradient': -0.1, 'rate': 0.1, 'm_correction': 0.18999999999999995, 'v_correction': 0.01990000000000003, 'm_hat': 0.04210526315789475, 'v_hat': 0.02492462311557788, 'denominator': 0.1578753504290166, 'update': 0.026669941218484254}
PyTorch parameter: 0.8733300637815156
```

## A scene does not have just one learning rate

Every parameter value has its own $m$ and $v$. With 100 splats, centers alone have 300 parameters and 300 entries in each moment. Quaternions store four raw components per splat, scales store three logarithms, and opacity one logit. A shared algorithm does not make these groups use the same units.

The teaching trainer assigns separate base rates: centers 0.003, log scales 0.01, quaternions 0.005, RGB and opacity logits 0.03. SH coefficients later receive a separate rate. Values are saved with run settings. A scene ten times larger with identical images makes a 0.003 center step ten times smaller in relative terms; copying rates without checking scale changes the experiment.

A rate can decay over time. The scalar experiment uses $\eta_t=\eta_0\gamma^{t-1}$, with $0<\gamma\le1$. For $\eta_0=0.1$, $\gamma=0.95$, the first rates are 0.1, 0.095 and 0.09025. The counter belongs to the global run, not to the most recent file opening.

The shared trainer uses a bounded geometric schedule. Let $k$ count completed steps, $T>0$ be decay duration and $f>0$ the final factor. Then:

```math
\eta(k)=\eta_0 f^{\min(k/T,1)}.
```

At $f=0.25$, $T=100$, the start is $\eta_0$, the midpoint is $\eta_0\sqrt{0.25}=0.5\eta_0$, and the endpoint and later steps use $0.25\eta_0$. With $f=1$, the rate is constant. Saved settings identify the actual schedule; different counters must not silently restart its decay.

```python
base, final_factor, duration = .003, .25, 100
for completed_steps in (0, 50, 100, 150):
    rate = base * final_factor ** min(completed_steps/duration, 1)
    print("completed steps / center rate:", completed_steps, rate)
```

```text
completed steps / center rate: 0 0.003
completed steps / center rate: 50 0.0015
completed steps / center rate: 100 0.00075
completed steps / center rate: 150 0.00075
```

## A viewing scene and a resumable checkpoint

Two runs can reach the same $\theta$ with different $m,v$. Their next updates differ even under the same new gradient. A file containing only Gaussians is therefore insufficient for exact continuation.

The shared trainer's checkpoint stores raw parameters, global step, Adam moments and counters, groups and schedule, active SH degree, splat identifiers and accumulated density statistics. The last fields matter in L05. Cameras and target images remain inputs; their order and contents must match. The combined L07 runner also checks the dataset description.

This trainer cycles through cameras and splits splats deterministically; its update has no random selection. No random-generator state is needed for this particular continuation. Adding random cameras or random child offsets would make their generator state part of the checkpoint too.

For the scalar example, 30 steps produce parameter about 1.10342705. Twelve steps, a JSON save and another 18 produce **exactly the same** value and moments. Zeroing only $m,v$ before continuing instead gives about 0.99007359. Both are close to the target, but follow different paths; similar results do not prove correct state restoration.

```python
start = lm.adam_checkpoint(dict(parameter=0.,m=0.,v=0.,step=0))
full, _ = lm.continue_adam(start, 30)
partial, _ = lm.continue_adam(start, 12)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)/"scalar-adam-checkpoint.json"
    path.write_text(json.dumps(partial, allow_nan=False), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    resumed, _ = lm.continue_adam(loaded, 18)
assert resumed == full
broken = copy.deepcopy(partial)
broken["state"]["m"] = broken["state"]["v"] = 0.
wrong, _ = lm.continue_adam(broken, 18)
print("continuous:", full["state"])
print("resumed:   ", resumed["state"])
print("lost moments:", wrong["state"])
```

```text
continuous: {'parameter': 1.1034270460753284, 'm': 0.0063265143000183904, 'v': 0.004391983094120474, 'step': 30}
resumed:    {'parameter': 1.1034270460753284, 'm': 0.0063265143000183904, 'v': 0.004391983094120474, 'step': 30}
lost moments: {'parameter': 0.9900735922283129, 'm': 0.019095481090760293, 'v': 7.819846090379737e-05, 'step': 30}
```

## The same check on the full 3D scene

One number now becomes shared geometry under two cameras. Below, one run takes 12 uninterrupted steps. Another saves after step five and continues for seven more. A one-view batch makes the odd stopping point also exercise camera-order restoration.

The comparison covers every raw parameter, both moment arrays and Adam counters, not just final images. Exact equality is expected on one machine with the same dtype and operation order. Different GPUs, library versions or summation orders can lose bitwise equality; numerical tolerances and a separate quality check are then appropriate. That does not justify losing optimizer state inside one environment.

```python
frames = []
for i, cx in enumerate((0.,.8)):
    reference = lm.parameter_scene(camera_x=cx)
    frames.append(dict(id=str(i), camera=reference["camera"],
                       image_size_px=reference["image_size_px"],
                       target_linear=render_image(reference)["linear"]))
scene = lm.parameter_scene(dict(center_x=.35,depth=4.6,log_scale=math.log(.45)))
groups = ("centers","log_scales","quaternions","opacity_logits","color_logits")
def new_trainer():
    return st.StaticTrainer(st.GaussianModel.from_scene(scene),
        st.TrainingConfig(train_groups=groups, batch_size=1,
                          schedule_steps=12, final_rate_factor=.25))
continuous, interrupted = new_trainer(), new_trainer()
for _ in range(12): continuous.step(frames)
for _ in range(5): interrupted.step(frames)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)/"static-checkpoint.json"
    path.write_text(json.dumps(interrupted.checkpoint(), allow_nan=False), encoding="utf-8")
    resumed = st.StaticTrainer.from_checkpoint(json.loads(path.read_text(encoding="utf-8")))
    for _ in range(7): resumed.step(frames)
for (name,a),(_,b) in zip(continuous.model.named_parameters(),resumed.model.named_parameters()):
    assert torch.equal(a,b), name
left,right=continuous.checkpoint(),resumed.checkpoint()
assert left["optimizer"] == right["optimizer"]
assert left["step"] == right["step"] == 12
print("all raw parameters and Adam states match exactly")
print("final rates:", right["current_rates"])
```

```text
all raw parameters and Adam states match exactly
final rates: {'centers': 0.0008418465362320297, 'log_scales': 0.0028061551207734328, 'quaternions': 0.0014030775603867164, 'opacity_logits': 0.008418465362320297, 'color_logits': 0.008418465362320297}
```

## An update failure differs from a model failure

Without clearing gradients before a new backward pass, PyTorch adds them to earlier gradients. That is useful for deliberate accumulation across cameras, but wrong when every step should start from a new mean loss. The trainer calls `zero_grad` once before a batch and divides each view's contribution by batch size before `backward`.

A zero current gradient need not imply a zero Adam step: old $m$ can remain nonzero. A frozen parameter supplies no new gradient to the optimizer, which differs from a numerical zero gradient. Checking active groups matters when mechanisms are enabled sequentially in L07.

Adam does not invent missing observations, change splat count or repair a wrong derivative sign. Rendering and L02 gradient checks come first, then rate settings, then interpretation of model quality. The formula is ordinary Adam without weight decay or AMSGrad; other variants are not silently enabled. Sources: the [Adam paper](https://arxiv.org/abs/1412.6980) and [PyTorch Adam implementation](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).

In a changed example, $\beta_1=\beta_2=0$, gradient −0.4, rate 0.05 and $\varepsilon=10^{-8}$. What is the update? What happens when the next gradient is zero after a nonzero history?

<details><summary>Calculation</summary>

With zero β values, memory does not contribute: $m=-0.4$, $v=0.16$, and both corrections equal 1. The parameter change is positive:

<div align="center">

$`\displaystyle \Delta\theta=-0.05\frac{-0.4}{0.4+10^{-8}}\approx0.049999999.`$

</div>

A subsequent zero gradient makes both averages and the update zero. With nonzero $\beta_1$, the old $m$ would retain factor $\beta_1$ and could continue movement. “A zero gradient always stops Adam” therefore depends on stored state, not just the latest number.

</details>

```python
state = dict(parameter=2.,m=.3,v=.2,step=8)
row = lm.adam_step(state,-.4,rate=.05,beta1=0,beta2=0)
print("parameter change:", row["parameter"]-state["parameter"])
still = lm.adam_step(row,0,rate=.05,beta1=0,beta2=0)
assert still["parameter"] == row["parameter"]
```

```text
parameter change: 0.04999999875000016
```
