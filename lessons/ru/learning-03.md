[Jupyter-ноутбук](../../notebooks/ru/learning-03.ipynb)


# L03. Adam помнит, откуда пришёл градиент

В L01 шаг использовал только текущую производную. В L02 появился Adam. Теперь его обновление можно разобрать без рендера: один параметр, последовательность градиентов и два числа памяти. Потом те же операции возвращаются к центрам, размерам и цветам сцены.

Если градиент меняет знак между соседними камерами, движение может колебаться. Если один параметр регулярно получает большие производные, а другой маленькие, одинаковый шаг для них неудобен. Adam сглаживает направление и делит его на оценку масштаба недавних градиентов. Это не гарантия уменьшения ошибки на каждом шаге; память иногда продолжает движение после смены знака.

Интерактив обучает один параметр $\theta$ по ошибке $(\theta-1)^2/2$. Старт $\theta=0$, нужное значение 1. Таблица показывает следующий шаг **до применения**, кнопки добавляют действительные обновления. Checkpoint можно сохранить и открыть; отдельная кнопка обнуляет только два средних, сохраняя параметр и счётчик. Изменение β начинает новый опыт, поскольку поправки смещения предполагают постоянные коэффициенты памяти.

```python
%matplotlib inline
LANG = 'ru'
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

![Рисунок 1](../../assets/learning3/ru/figure-01.png)

```text
first step: {'parameter': 0.09999999900000002, 'm': -0.09999999999999998, 'v': 0.0010000000000000009, 'step': 1, 'gradient': -1.0, 'rate': 0.1, 'm_correction': 0.09999999999999998, 'v_correction': 0.0010000000000000009, 'm_hat': -1.0, 'v_hat': 1.0, 'denominator': 1.00000001, 'update': -0.09999999900000002}
```

## Один градиент, два средних

Обозначим текущую производную $g_t=\partial L/\partial\theta$; индекс $t$ — номер обновления, начиная с 1. Первый момент $m_t$ — сглаженное среднее градиентов. Второй $v_t$ — сглаженное среднее их **квадратов**, не дисперсия вокруг среднего. Начало $m_0=v_0=0$:

```math
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
\end{aligned}
```

Параметры $\beta_1,\beta_2$ лежат от 0 включительно до 1 не включительно. При нуле используется только текущее число. При значении, близком к единице, старое среднее меняется медленно. Коэффициенты каждой суммы дают 1, но исходные нули пока тоже участвуют в истории.

Для прозрачной арифметики возьмём $\beta_1=0.9$, $\beta_2=0.99$, градиент $g_1=0.2$. Тогда:

```math
\begin{aligned}
m_1&=0.9\cdot0+0.1\cdot0.2=0.02,\\
v_1&=0.99\cdot0+0.01\cdot0.2^2=0.0004.
\end{aligned}
```

В первом среднем сохранилось только 10% градиента, во втором 1% его квадрата. Это не свойство поверхности ошибки: это следствие нулевого начала. Типичные значения в нашем общем тренере — 0.9 и 0.999; 0.99 здесь выбрано, чтобы разложение чисел оставалось коротким.

## Зачем делить на 1 минус степень β

Если все градиенты равны одному числу $g$, первые средние выглядят так:

```math
\begin{aligned}
m_1&=(1-\beta)g,\\
m_2&=\beta(1-\beta)g+(1-\beta)g=(1-\beta^2)g,\\
m_3&=\beta(1-\beta^2)g+(1-\beta)g=(1-\beta^3)g.
\end{aligned}
```

Внутри раскрываются скобки: $\beta-\beta^3+1-\beta=1-\beta^3$. После $t$ шагов множитель равен $1-\beta^t$. Деление на него убирает влияние начального нуля. Для первого и второго момента используются свои коэффициенты:

```math
\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
```

Шляпка обозначает исправленное значение, а не новую независимую память. В примере первого шага $\widehat m_1=0.02/0.1=0.2$, $\widehat v_1=0.0004/0.01=0.04$. Изначальный градиент и его квадрат восстановлены.

Для меняющихся градиентов это уже взвешенные средние истории, не предсказание следующей камеры. Формула исправляет конкретное смещение из-за нулевого начала; она не убирает шум снимков и не исправляет неверную геометрию.

## Шаг из числителя и знаменателя

Обновление Adam теперь собирается из уже известных частей:

```math
\theta_t=\theta_{t-1}-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\varepsilon}.
```

$\eta_t\ge0$ — размер шага, $\varepsilon>0$ — маленькая добавка к знаменателю. Корень возвращает квадрату градиента его исходные единицы. Отношение примерно нормирует направление по масштабу производных. $\varepsilon$ стоит **после корня**; перенос внутрь корня задаёт другой алгоритм.

Пусть $\theta_0=1$, $\eta_1=0.1$, $\varepsilon=10^{-8}$. У первого шага:

```math
\begin{aligned}
\sqrt{\widehat v_1}+\varepsilon&=\sqrt{0.04}+10^{-8}=0.20000001,\\
\Delta\theta_1&=-0.1\frac{0.2}{0.20000001}\approx-0.099999995,\\
\theta_1&\approx0.900000005.
\end{aligned}
```

Для первого ненулевого градиента и малого $\varepsilon$ величина шага близка к $\eta$, а знак задаёт градиент. Однако при $g=10^{-10}$ добавка уже существенна: $g/(|g|+10^{-8})\approx0.009901$. Очень маленький градиент не превращается автоматически в полный шаг 0.1.

Если $\theta$ имеет единицы мира, отношение моментов безразмерно, а $\eta$ имеет те же единицы, что $\theta$. У логарифма масштаба и логита шаг безразмерный. В коде численные величины могут выглядеть одинаково, но смысл их движения различается.

## Градиент сменил знак, память ещё нет

Следующий градиент равен $g_2=-0.1$. Текущее направление уже противоположно первому, но средние учитывают оба числа:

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

Исправленное направление всё ещё положительно. Его корневой масштаб примерно 0.15787534. При прежнем шаге 0.1 параметр снова уменьшается, теперь примерно на 0.02666994, до $\theta_2\approx0.87333006$. Обычный шаг по текущему $g_2$ увеличил бы параметр. Это не ошибка знака: так работает память.

В опыте с квадратом ошибки производная равна $\theta-1$, потому что множитель $1/2$ сокращает двойку от квадрата. Adam может перейти через минимум, некоторое время продолжить движение и затем вернуться. График параметра и текущий градиент в таблице показывают этот переход непосредственно.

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

## У сцены не одна величина шага

Каждое число параметров имеет собственные $m$ и $v$. Для 100 пятен только у центров уже 300 параметров и столько же элементов в каждом среднем. Кватернионы хранят четыре сырые компоненты на пятно, размеры — три логарифма, прозрачность — один логит. Общий алгоритм не делает единицы этих групп одинаковыми.

В учебном тренере базовые шаги заданы отдельно: центры 0.003, логарифмы размеров 0.01, кватернионы 0.005, логиты RGB и непрозрачности 0.03. Коэффициенты SH позднее получают свой шаг. Значения сохраняются в настройках запуска. Если сцена в десять раз крупнее при тех же картинках, численное движение центра 0.003 означает относительно в десять раз меньше; копирование настроек без проверки масштаба меняет опыт.

Можно уменьшать шаг со временем. В скалярном интерактиве действует $\eta_t=\eta_0\gamma^{t-1}$, где $0<\gamma\le1$. При $\eta_0=0.1$, $\gamma=0.95$ первые значения — 0.1, 0.095, 0.09025. Счётчик относится к глобальному обучению, а не к новому открытию файла.

В общем тренере используется ограниченное геометрическое расписание. Пусть $k$ — число уже сделанных шагов, $T>0$ — длительность спада, $f>0$ — итоговый множитель. Тогда:

```math
\eta(k)=\eta_0 f^{\min(k/T,1)}.
```

При $f=0.25$, $T=100$ начало равно $\eta_0$, середина — $\eta_0\sqrt{0.25}=0.5\eta_0$, конец и последующие шаги — $0.25\eta_0$. При $f=1$ шаг постоянный. Текст настроек фиксирует, какое именно расписание использовалось; два разных счётчика не должны незаметно перезапускать спад.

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

## Сцена для просмотра и checkpoint для продолжения

Два обучения могут прийти к одинаковому $\theta$, но разным $m,v$. Следующий шаг будет разным даже при одинаковом новом градиенте. Поэтому файл только с гауссианами недостаточен для точного продолжения.

Checkpoint общего тренера сохраняет сырые параметры, номер шага, моменты Adam и его счётчики, группы и расписание, активную степень SH, идентификаторы пятен и накопленную статистику плотности. Последние поля пригодятся в L05. Камеры и целевые изображения остаются входными данными; их порядок и содержимое должны совпасть. Общий запуск L07 дополнительно проверяет описание набора данных.

В текущем тренере порядок камер циклический, разделение пятен детерминировано, случайного выбора в шаге нет. Поэтому состояние генератора случайных чисел для этого конкретного продолжения не требуется. Если добавить случайные камеры или случайные смещения новых пятен, их генератор тоже станет частью checkpoint.

Пример скалярного опыта: после 30 шагов параметр равен примерно 1.10342705. Разделение на 12 шагов, запись JSON и ещё 18 даёт **то же самое** число и те же средние. Если перед продолжением обнулить только $m,v$, получится около 0.99007359. Оба числа близки к цели, но это разные траектории; близость результата не доказывает корректное восстановление состояния.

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

## Та же проверка на полной 3D-сцене

Теперь вместо одного числа есть общая геометрия двух камер. В примере ниже одно обучение делает 12 шагов подряд. Второе сохраняется после пятого шага и продолжает ещё семь. Используется batch из одного вида, поэтому нечётная точка остановки дополнительно проверяет восстановление порядка камер.

Сравниваются не только финальные картинки, но и каждый сырой параметр, оба массива моментов и счётчики Adam. Точное равенство ожидается на одной машине, с тем же типом чисел и порядком операций. Между GPU, версиями библиотек или другими порядками суммирования побитовое совпадение может исчезнуть; тогда нужны численные допуски и отдельная проверка качества. Это не повод терять состояния оптимизатора внутри одного окружения.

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

## Ошибка обновления и ошибка модели — разные вещи

Если градиенты не очищать перед новым обратным проходом, PyTorch складывает их с предыдущими. Это полезно при намеренном накоплении нескольких камер, но неверно, когда каждый шаг должен начинаться с новой средней ошибки. В тренере `zero_grad` вызывается один раз перед batch, а вклад каждого вида делится на размер batch до `backward`.

Нулевой текущий градиент тоже не всегда означает нулевой шаг Adam: старое $m$ может оставаться ненулевым. Замороженный параметр не передаёт новый градиент оптимизатору; это другое состояние, чем нулевое число градиента. Проверка активности групп важна при последовательном подключении механизмов в L07.

Adam не создаёт отсутствующих наблюдений, не меняет число пятен и не исправляет неправильный знак производной. Сначала проверяются рендер и градиенты из L02, затем настройки шага, и только после этого интерпретируется качество модели. Формула соответствует обычному Adam без weight decay и AMSGrad; другие варианты не включены скрытно. Источники: [статья Adam](https://arxiv.org/abs/1412.6980) и [реализация Adam в PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).

В новом примере $\beta_1=\beta_2=0$, градиент −0.4, шаг 0.05 и $\varepsilon=10^{-8}$. Чему равен шаг? Что будет при нулевом градиенте после предыдущей ненулевой истории?

<details><summary>Расчёт</summary>

При нулевых β память не участвует: $m=-0.4$, $v=0.16$, обе поправки равны 1. Изменение параметра положительно:

<div align="center">

$`\displaystyle \Delta\theta=-0.05\frac{-0.4}{0.4+10^{-8}}\approx0.049999999.`$

</div>

При следующем нулевом градиенте оба средних становятся нулевыми и шаг тоже равен нулю. Для ненулевого $\beta_1$ прежнее $m$ осталось бы с множителем $\beta_1$ и могло бы продолжить движение. Поэтому утверждение «нулевой градиент всегда останавливает Adam» зависит от состояния, а не только от последнего числа.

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
