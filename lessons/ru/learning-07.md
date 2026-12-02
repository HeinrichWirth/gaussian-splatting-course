[Jupyter-ноутбук](../../notebooks/ru/learning-07.ipynb)


# L07. Фотографии проходят через один тренер

В S06 параметры сцены уже превращались в изображение. Теперь путь замыкается: изображение сравнивается с фотографией, ошибка проходит назад, а Adam меняет те же параметры, из которых только что получился кадр. Здесь нет отдельного «обучаемого пятна», которое рисует другой код. Проекция, форма, перекрытие и направленный цвет остаются частями одного расчёта.

Опыт продолжает проект A: 21 фотография скульптуры из открытой серии NVIDIA, камеры и облако из R09. Это внешняя съёмка, а не снятая автором кружка. Блики, обработка экспозиции, движущаяся вода и неизвестный физический масштаб остаются свойствами этих данных. Обучение не делает их идеальной неподвижной матовой сценой.

```python
from pathlib import Path
import sys, json, copy
import numpy as np
import matplotlib.pyplot as plt
import torch
ROOT = Path.cwd().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from scripts.train_static import load_config, load_data
from static_training import GaussianModel, StaticTrainer, TrainingConfig, render
from render_scene import render_image
from camera_math import linear_to_srgb
torch.set_num_threads(2)
folder = ROOT / 'data/static-training-example'
options = load_config(folder/'config.json')
data = load_data(options)
study = json.loads((folder/'study.json').read_text(encoding='utf-8'))
assert study['data_fingerprint'] == data.fingerprint
print({split: len(data.split(split)) for split in ['train','validation','test']})
print(data.frames[0]['image_size_px'], len(data.initial_scene['splats']))
```

```text
{'train': 17, 'validation': 3, 'test': 1}
[80, 53] 192
```

```python
view = data.split('train')[0]
full = next(case for case in study['cases'] if case['id'] == 'mixed')
trained = json.loads((folder/full['scene_path']).read_text())
initial = copy.deepcopy(data.initial_scene)
for scene in [initial, trained]:
    scene['camera'] = view['camera']; scene['image_size_px'] = view['image_size_px']
before = render_image(initial)['linear']
after = render_image(trained)['linear']
fig, axes = plt.subplots(1,3,figsize=(12,4))
for ax,image,title in zip(axes,[view['target_linear'],before,after],['Фотография','Начальная модель','L1 + SSIM, 600 шагов']):
    ax.imshow(linear_to_srgb(np.clip(image,0,1)));ax.set_title(title);ax.axis('off')
plt.tight_layout();plt.show()
```

![Рисунок 1](../../assets/learning7/ru/figure-01.png)

## Что именно попадает в обучение

Из 20 восстановленных камер 17 дают RGB для изменения параметров. Три кадра — DSC_4052, DSC_4073 и DSC_4091 — отложены от этой ошибки. Их детали участвовали в SfM, поэтому это проверка нового RGB при уже уточнённой геометрии, а не полностью независимая проверка всего пути от фотографий.

DSC_4040 не участвовал в построении облака. Его положение отдельно найдено по соответствиям с готовыми точками, как разобрано в R09. Полный RGB этого кадра не участвует в начальных цветах, градиентах, выборе пятен или расписании. Его ошибка появляется только после завершения объявленных 600 шагов. Она всё равно зависит от точности найденной позы.

Цвет точки COLMAP нельзя безоговорочно считать обучающим: он мог усредняться по всем восстановленным видам. Здесь он вообще не используется. Начальный линейный RGB получается из обучающих фотографий в местах наблюдения данной точки. Один вид даёт один голос, даже если у него несколько ориентаций дескриптора. Точка без обучающего наблюдения не входит в начальную сцену.

Загрузчик сверяет байты фотографий с R09. Одинаковое имя файла не означает одинаковую фотографию. В отпечаток опыта также входят уменьшение, разбиение, выбранные точки и настройки инициализации.

## Из 1000 × 665 получается 80 × 53

Это небольшой CPU-опыт, в котором полный проход остаётся видимым. Ширина уменьшается в $80/1000=0.08$ раза. Высота округляется: $665\cdot0.08=53.2$, поэтому получается 53. По вертикали действительный множитель уже $53/665\approx0.079699$.

Фокус в пикселях умножается на соответствующий множитель. Центр пикселя переносится с половинным сдвигом из G04:

```math
\begin{aligned}
f'_x&=636.19154997\cdot0.08\approx50.895324,\\
c'_x&=(499.5+0.5)\cdot0.08-0.5=39.5,\\
c'_y&=(332+0.5)\frac{53}{665}-0.5=26.
\end{aligned}
```

Сначала sRGB декодируется в линейный свет, затем значения усредняются при уменьшении. Смешивание чисел до декодирования означало бы другую фотографию. Положения камер и центры точек не меняются. Начальная ширина вычисляется по трём ближайшим различным точкам полного облака, как в L02. Для обучения выбираются 192 точки; соседство для оценки масштаба всё ещё берётся из всех 1353.

Один кадр содержит $80\cdot53\cdot3=12720$ чисел. Для MSE квадрат ошибки каждого канала делится на 12720, а не на число пятен. В численном расчёте ниже виден вклад одного реального пикселя. Вся ошибка складывается из таких вкладов.

```python
frame = data.frames[0]
print('K:', frame['camera']['intrinsics'])
print('MSE denominator:', np.prod(frame['target_linear'].shape))
p = before[26,40]; target = view['target_linear'][26,40]
residual = p-target
print('pixel [40,26], prediction:', p)
print('target:', target)
print('residual:', residual)
print('squared channels:', residual**2)
print('this pixel contribution to whole-frame MSE:', np.sum(residual**2)/12720)
```

```text
K: [np.float64(50.89532399742971), np.float64(50.7039881929281), np.float64(39.5), np.float64(26.0)]
MSE denominator: 12720
pixel [40,26], prediction: [0.46270892 0.46836215 0.43896786]
target: [0.03597238 0.03549959 0.0328405 ]
residual: [0.42673654 0.43286256 0.40612736]
squared channels: [0.18210407 0.18737    0.16493943]
this pixel contribution to whole-frame MSE: 4.201364002909257e-05
```

## Один шаг без скрытого перехода

Общий тренер проходит кадры в фиксированном порядке. Один шаг здесь использует один полный обучающий кадр. При 600 шагах каждый из 17 видов встречается 35 раз, а первые пять — ещё по одному разу: $600=17\cdot35+5$. Все варианты получают одинаковый порядок.

Для каждого кадра вычисляются физические параметры: положительные размеры из экспоненты, непрозрачность из sigmoid, поворот из нормированного кватерниона. Потом идут перенос в камеру, проекция ковариации, цвет SH и композиция слоёв. В смешанном варианте цель равна $0.8L_1+0.2(1-\mathrm{SSIM})$. MSE записывается отдельно как общий измеритель для всех вариантов; она не обязана совпадать с целью оптимизатора.

Обратный проход даёт производную по каждому сырому параметру. Для первой большой производной координаты $y$ в исходной сцене получается примерно $g=0.00854150$. Положительный знак означает: небольшое увеличение этой координаты увеличивает текущую ошибку. Начальная координата около 3.1347506 дана в произвольных единицах мира, не в метрах.

При нулевой памяти Adam, $\beta_1=0.9$, $\beta_2=0.999$ и шаге координат 0.003:

```math
\begin{aligned}
m_1&=0.1g\approx0.00085415,\\
v_1&=0.001g^2\approx7.29572\cdot10^{-8},\\
\widehat m_1&=m_1/0.1\approx0.00854150,\\
\widehat v_1&=v_1/0.001\approx0.0000729572,\\
\Delta y&=0.003\frac{\widehat m_1}{\sqrt{\widehat v_1}+10^{-8}}\approx0.003,\\
y_1&\approx3.1347506-0.003=3.1317506.
\end{aligned}
```

Код выводит полные числа и сравнивает расчёт с настоящим обновлением. Здесь показан первый шаг одной координаты, а не обещание, что Adam всегда движется на 0.003. Дальше память, знак градиента и расписание меняют величину шага.

У исходного круглого пятна вращение почти ничего не меняет. Поэтому его первый градиент поворота близок к нулю. После появления разных размеров по осям поворот начинает влиять на изображение. Нулевая производная в таком месте не означает, что кватернион забыли подключить.

```python
case = options['cases'][-1]
config = TrainingConfig(**{**options['training'],**case['training']})
model = GaussianModel.from_scene(data.initial_scene,sh_degree=case['sh_degree'],dtype=torch.float32)
trainer = StaticTrainer(model,config)
old = model.centers.detach().clone()
record = trainer.step(data.frames)
gradient = model.centers.grad
row,axis = np.unravel_index(int(gradient.abs().argmax()),gradient.shape)
g = float(gradient[row,axis]); state = trainer.optimizer.state[model.centers]
m = float(state['exp_avg'][row,axis]); v = float(state['exp_avg_sq'][row,axis])
mhat = m/(1-config.beta1); vhat = v/(1-config.beta2)
delta = config.rates['centers']*mhat/(np.sqrt(vhat)+config.adam_epsilon)
print('point ID, component:', model.ids[row], axis)
print('old, g, m, v:', float(old[row,axis]),g,m,v)
print('mhat, vhat, Adam displacement:',mhat,vhat,delta)
print('predicted / actual new coordinate:',float(old[row,axis])-delta,float(model.centers.detach()[row,axis]))
assert abs(float(old[row,axis])-delta-float(model.centers.detach()[row,axis]))<5e-7
print('loss, MSE:',record['loss'],record['mse'])
print('gradient norms:',record['gradient_norms'])
```

```text
point ID, component: 1139 1
old, g, m, v: 3.1347506046295166 0.008541498333215714 0.0008541498682461679 7.295719228750386e-08
mhat, vhat, Adam displacement: 0.00854149868246168 7.295719228750379e-05 0.0029999966410141784
predicted / actual new coordinate: 3.1317506079885025 3.1317505836486816
loss, MSE: 0.5311174392700195 0.2354922890663147
gradient norms: {'centers': 0.02385743148624897, 'log_scales': 0.07946378737688065, 'quaternions': 7.064983265081537e-09, 'opacity_logits': 0.04598739743232727, 'color_logits': 0.0, 'sh_coefficients': 0.05346565321087837}
```

## Девять запусков, одна исходная сцена

Каждая строка начинается заново, а не продолжает обучение предыдущей. Сначала изменяется только постоянный цвет. Затем добавляются центры, три размера, поворот и непрозрачность. Следующий вариант разрешает SH степени 2, затем изменение количества пятен. Две последние строки заменяют MSE на L1 и смесь L1 с SSIM.

Постоянный цвет во всех первых строках хранится через SH степени 0. Поэтому переход к степени 2 добавляет направления, не меняя одновременно sigmoid на другую запись цвета. Первоначальные изображения совпадают. Разрешённые высшие коэффициенты начинаются с нулей.

Равны данные, начальная сцена, число обновлений, порядок кадров, скорости общих групп и расписание. Время не выравнивается: более сложный шаг может стоить дороже. Сравнение отвечает на вопрос о результате при одинаковом числе обновлений, а не при одинаковых секундах.

После подключения размеров ошибка меняется особенно сильно: пятна получают возможность закрыть пробелы между редкими точками. Поворот и прозрачность уточняют уже появившееся покрытие. Но изменение состава не улучшает всё сразу: в этой серии MSE обучения уменьшается, а MSE проверочных видов возрастает. Новые элементы могут приспосабливаться к ограниченным наблюдениям. Таблица и графики сохраняют это ухудшение.

```python
for case in study['cases']:
    print(case['id'],case['final_splats'],{split:round(values['mse'],6) for split,values in case['metrics'].items()})
fig,axes=plt.subplots(1,2,figsize=(12,4))
for case in study['cases']:
    for ax,split in zip(axes,['train','validation']):
        ax.plot([h['step'] for h in case['history']],[h['metrics'][split]['mse'] for h in case['history']],label=case['id'])
for ax,split in zip(axes,['train','validation']):
    ax.set(xlabel='Шаг',ylabel='Linear RGB MSE',title=split);ax.set_yscale('log');ax.grid(alpha=.25)
axes[1].legend(fontsize=8,ncol=2);plt.tight_layout();plt.show()
```

```text
color 192 {'train': 0.139391, 'validation': 0.092006, 'test': 0.233667}
position 192 {'train': 0.07641, 'validation': 0.073668, 'test': 0.174325}
shape 192 {'train': 0.012834, 'validation': 0.01901, 'test': 0.010045}
rotation 192 {'train': 0.011105, 'validation': 0.018234, 'test': 0.009999}
opacity 192 {'train': 0.00998, 'validation': 0.017991, 'test': 0.009365}
direction 192 {'train': 0.008347, 'validation': 0.017834, 'test': 0.008237}
density 206 {'train': 0.007585, 'validation': 0.024488, 'test': 0.01039}
l1 256 {'train': 0.006851, 'validation': 0.024287, 'test': 0.012851}
mixed 256 {'train': 0.006103, 'validation': 0.016829, 'test': 0.007654}
```

![Рисунок 2](../../assets/learning7/ru/figure-02.png)

## Что действительно сработало при изменении состава

Условие удаления проверяется, даже если в конкретном запуске под него не попало ни одного пятна. В журнале такой случай остаётся нулём, а не выдуманным «успешным удалением». Экранные градиенты здесь измеряются для усреднённой ошибки кадра; другой размер изображения или другая функция ошибки меняют их масштаб.

Поэтому рядом сохранён ещё один контролируемый опыт. Одна обученная сцена копируется пять раз: без вмешательства, с одним клонированием, одним разделением, удалением пятна с наименьшей непрозрачностью и сбросом непрозрачности до 0.1. Сразу измеряется скачок ошибки. Затем каждый вариант получает одинаковые 50 дополнительных шагов, при отключённых автоматических изменениях состава.

Для клонирования и разделения используются только накопленные обучающие градиенты и размер. Проверочная и тестовая ошибка не выбирают элемент. Нулевая строка нужна, чтобы отличать эффект вмешательства от эффекта ещё 50 шагов. Новые строки получают нулевые моменты Adam, а сохранённые строки продолжают со своей памятью. Один счётчик шага группы остаётся общим — это выбранное правило, разобранное в L05.

```python
for case in study['cases']:
    if not case['events']: continue
    counts = {name:sum(len(event.get(name,[])) for event in case['events']) for name in ['cloned','split','pruned']}
    print(case['id'],counts,'final:',case['final_splats'])
interventions=json.loads((folder/'interventions/interventions.json').read_text())
for case in interventions['cases']:
    print(case['kind'],{stage:round(case[stage]['validation']['mse'],7) for stage in ['before','immediate','repaired']})
```

```text
density {'cloned': 0, 'split': 14, 'pruned': 0} final: 206
l1 {'cloned': 13, 'split': 51, 'pruned': 0} final: 256
mixed {'cloned': 34, 'split': 30, 'pruned': 0} final: 256
none {'before': 0.0168294, 'immediate': 0.0168294, 'repaired': 0.016696}
clone {'before': 0.0168294, 'immediate': 0.0168817, 'repaired': 0.0166902}
split {'before': 0.0168294, 'immediate': 0.0168297, 'repaired': 0.0167048}
prune {'before': 0.0168294, 'immediate': 0.0164919, 'repaired': 0.0163706}
reset {'before': 0.0168294, 'immediate': 0.1690272, 'repaired': 0.0147434}
```

### Что получилось после вмешательства

После ещё 50 шагов без вмешательства проверочная MSE равна 0.0166960. Клонирование даёт 0.0166902, разделение — 0.0167048: здесь изменение очень маленькое. Удаление одного слабого пятна даёт 0.0163706. Это выигрыш конкретного удаления в конкретной сцене, а не обещание улучшать картинку каждым удалением.

Сброс непрозрачности до 0.1 сразу поднимает проверочную MSE с 0.0168294 до 0.1690272: сцена становится слишком прозрачной. После 50 шагов она падает до 0.0147434, ниже варианта без вмешательства. Однако обучающая и окончательная ошибки остаются выше: 0.0106003 и 0.0086984 против 0.0059767 и 0.0075683. Эти 50 шагов ещё не вернули две оценки к уровню контрольного запуска. Отсюда не следует, что следующие шаги обязательно исправят разницу. Вывод зависит и от того, какие кадры оцениваются; один удачный столбец не описывает всё поведение модели.

## Изображение, состояние обучения и отчёт — разные файлы

`scene.json` хранит физическую сцену `gs-course-render-v1`: центры, размеры, нормированные повороты, непрозрачность, SH, фон и камеру. Она открывается рендерером S06. Но по ней нельзя восстановить следующий шаг Adam: в ней нет его двух средних.

`checkpoint.json` хранит сырые параметры, моменты, счётчики, текущие скорости, статистику плотности и порядок продолжения. Оболочка запуска добавляет настройки и отпечатки данных и кода. Изменённая фотография или другой алгоритм не выдаются за продолжение прежнего опыта.

Отчёт хранит разбиение, метрики по каждому кадру, историю, события и ссылки на промежуточные сцены с SHA256. При продолжении в другой папке эти сцены переносятся вместе с проверкой контрольных сумм. Даже продолжение уже законченного запуска сохраняет согласованный checkpoint.

Ниже состояние действительно проходит через JSON. Обе копии получают следующие три шага; сравниваются все сырые параметры и память Adam. Затем экспортированная сцена рисуется независимым CPU-рендерером из S06. Небольшая разница допустима из-за float32 в обучении и float64 в эталоне.

```python
# JSON preserves the raw variables and optimizer, not only the displayed scene.
checkpoint = json.loads(json.dumps(trainer.checkpoint(),allow_nan=False))
resumed = StaticTrainer.from_checkpoint(checkpoint)
for _ in range(3):
    trainer.step(data.frames);resumed.step(data.frames)
for name,parameter in trainer.model.named_parameters():
    torch.testing.assert_close(parameter,dict(resumed.model.named_parameters())[name],rtol=0,atol=0)
assert trainer.checkpoint()['optimizer']==resumed.checkpoint()['optimizer']
print('Identical next updates:',trainer.step_index,resumed.step_index)
exported=resumed.scene(camera=view['camera'],image_size_px=view['image_size_px'])
reference=render_image(exported)['linear']
with torch.no_grad(): current=render(resumed.model,view['camera'],view['image_size_px']).image.numpy()
print('Export/reference maximum error:',float(np.max(np.abs(reference-current))))
assert np.max(np.abs(reference-current))<2e-5
```

```text
Identical next updates: 4 4
```

```text
Export/reference maximum error: 6.858273819965177e-07
```

## Что этот результат ещё не обещает

80 × 53 и несколько сотен пятен позволяют разобрать обучение, но не сохранить все детали исходной фотографии. Камеры фиксированы. Ошибка их оценки, остаточная дисторсия, блики и изменения воды не исчезают от добавления SH. Проекция остаётся локальной, порядок слоёв задан глубинами центров, а отрезание цвета SH создаёт области с нулевым градиентом.

Скорость измерена для конкретного CPU и небольшого разрешения. Расширение до больших снимков требует отдельного разбора памяти и GPU-реализации; это следующий проект T01. Уже сейчас тренер принимает другую совместимую сцену R09 и её фотографии. Настройки, команды воспроизведения и ожидаемые файлы собраны в [README](../../README_ru.md#обучение-статической-сцены).

### Другая единица длины

Все мировые координаты, положения камер, размеры пятен и ближняя плоскость умножены на 10. Фокус и размеры изображения остались прежними. Изменится ли изображение? Какие настройки обучения больше нельзя переносить бездумно?

<details><summary>Разбор</summary>

В проекции отношение $x/z$ остаётся прежним: $10x/(10z)=x/z$. Ковариация мира растёт в 100 раз, а каждый коэффициент якобиана уменьшается в 10 раз. Поэтому $J\Sigma J^T$ сохраняется. Направления SH и порядок глубин тоже сохраняются, если ближняя плоскость масштабирована вместе со сценой.

Но порог крупного пятна 0.3 теперь соответствует 3, а шаг по мировым координатам имеет новые единицы. Для SGD производная по новой координате становится $g/10$, поэтому для геометрически того же движения скорость нужна в 100 раз больше. В Adam отношение среднего к корню среднего квадрата почти сокращает масштаб градиента; при пренебрежимо малом epsilon скорость координат нужна примерно в 10 раз больше. При существенном epsilon это уже не точная инвариантность. Скорости log-размеров, цветов и поворотов устроены иначе: эти переменные не получили множитель длины.

Следующий расчёт проверяет инвариантность самого изображения, не выдавая её за автоматическую инвариантность обучения.

</details>

```python
scaled=copy.deepcopy(trained)
scaled['camera']['center']=(np.asarray(scaled['camera']['center'])*10).tolist()
scaled['camera']['near']*=10
for point in scaled['splats']:
    point['center']=(np.asarray(point['center'])*10).tolist()
    point['scales']=(np.asarray(point['scales'])*10).tolist()
image=render_image(scaled)['linear']
print('Changing world length unit, maximum RGB error:',np.max(np.abs(image-after)))
np.testing.assert_allclose(image,after,atol=1e-10,rtol=1e-10)
```

```text
Changing world length unit, maximum RGB error: 2.4424906541753444e-15
```
