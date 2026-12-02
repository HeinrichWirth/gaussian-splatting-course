[Jupyter-ноутбук](../../notebooks/ru/sfm-06.ipynb)


# Фотографии проходят через COLMAP

[Камеры и облако уточняются вместе](sfm-05.md) · [Программа курса](../../CURRICULUM_ru.md)

На отдельных точках уже видно, как совпадение превращается в ограничение, два луча дают глубину, а общий подбор меняет камеры вместе с облаком. Теперь вместо маленькой искусственной сцены лежит папка фотографий. Положения камер в неё не вложены.

В серии 21 снимок скульптуры с разных сторон. Двадцать участвуют в восстановлении; `DSC_4040.jpg` отложен заранее. Это открытые фотографии NVIDIA из `PhysicalAI-NuRec-PPISP`, а не собственная съёмка автора. Исходники, лицензия CC BY 4.0, контрольные суммы и история уменьшения находятся в [описании данных](../../data/sfm-example/README.md).

У этой серии есть важная граница: это обработанные JPEG, которые поставщик сопровождает моделью камеры PINHOLE. Точная процедура выпрямления не документирована, поэтому эти файлы не выдаются за сырые измерения сенсора. Здесь по ним заново определяются положения камер, общий фокус и точки. Численные значения исходной калибровки Nikon и готовое облако в вычисление не поступают. Для другой съёмки выбор модели проверяется отдельно.

```python
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'sfm_data.py').exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sfm_data import read_json

DATA = ROOT / 'data' / 'sfm-example'
scene = read_json(DATA / 'scene.json')
report = read_json(DATA / 'report.json')
manifest = read_json(DATA / 'manifest.json')
views = {v['id']: v for v in scene['views']}
cameras = {c['id']: c for c in scene['cameras']}
print(scene['format'])
print('registered / reconstruction:', report['registered_images'], '/', report['reconstruction_images'])
print('points:', len(scene['points']))
print('held out:', [item['name'] for item in report['evaluation']])
```

```text
gs-course-sfm-v1
registered / reconstruction: 20 / 20
points: 1353
held out: ['DSC_4040.jpg']
```

## Что видно в готовом восстановлении

В облаке хранятся не просто цветные координаты. У каждой точки есть список наблюдений: номер фотографии, номер детали и измеренный пиксель. По этой связи можно вернуться от подозрительного места в 3D к исходным снимкам.

В опыте зелёная точка отмечает измерение, оранжевый квадрат — заново вычисленную проекцию. Поле минимального числа разных кадров оставляет точки, которые видны на нескольких фотографиях. Порог ошибки скрывает неточные точки только в просмотре: файл сцены остаётся прежним. Поворот обзора также не меняет восстановленные камеры.

В результате COLMAP есть 5337 наблюдений деталей, но 5312 различных пар «точка — ракурс»: у 21 точки встречаются несколько близких детекций на одном изображении. Это 25 повторных пар, а не 25 новых направлений съёмки. Поэтому фильтр покрытия считает разные номера кадров. Гистограмма ниже показывает число наблюдений и сохраняет это отличие; конкретная причина каждой близкой детекции без анализа её окрестности не установлена.

```python
from mpl_toolkits.mplot3d import Axes3D
points = np.array([p['xyz'] for p in scene['points']])
colors = np.array([p['rgb'] for p in scene['points']]) / 255
centers = np.array([-np.array(v['world_to_camera']['R']).T @ np.array(v['world_to_camera']['t'])
                    for v in scene['views']])
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(*points.T, c=colors, s=4, alpha=.65)
ax.scatter(*centers.T, c='#425cd6', marker='^', s=35)
ax.set(xlabel='x [scene unit]', ylabel='y [scene unit]', zlabel='z [scene unit]')
ax.view_init(elev=25, azim=35)
plt.show()
```

![Рисунок 1](../../assets/sfm6/ru/figure-01.png)

## Как фотографии становятся этой сценой

Полный проход реализован в `scripts/reconstruct_sfm.py` через PyCOLMAP 4.2.1, то есть Python-интерфейс COLMAP. Установка и команда запуска собраны [в README](../../README_ru.md#восстановление-фотографического-проекта). Здесь разберём результат каждого перехода.

| Переход | Что вычисляется | Что остаётся для проверки |
|---|---|---|
| Фотографии → детали | SIFT находит характерные места и описывает окрестности | Число деталей по каждому изображению, имена и хеши файлов |
| Детали → кандидаты | Сравниваются описания между всеми парами обучающих кадров | Число кандидатов; доля похожих описаний сама по себе не доказывает совпадение |
| Кандидаты → проверенные пары | Геометрическая проверка отбрасывает несогласованные соответствия | Число поддерживающих меток и граф связей фотографий |
| Пары → начальная сцена | Выбирается пара с достаточным параллаксом, восстанавливается относительная поза и точки | Две камеры, глубины, угол лучей и исходные треки |
| Начальная сцена → остальные камеры | Из уже найденных 3D-точек и новых 2D-меток решается PnP, добавляются наблюдения и точки | Зарегистрированные и пропущенные кадры, связность результата |
| Сцена → уточнение | Bundle adjustment согласует камеры, общий фокус и точки | Ошибки до и после уточнения, положительные глубины |
| Уточнение → передача дальше | Сохраняются модель, изображения без дисторсии, треки и отчёт | Проверяемая репроекция после чтения файла |

Название SfM означает Structure from Motion: структура сцены и движение камеры оцениваются вместе. Это движение между неподвижными снимками; объект в опыте считается неподвижным. Блики на скульптуре могут менять вид при движении камеры и создавать ложные соответствия. Геометрическая проверка сокращает их число, но не делает поверхность матовой.

```python
features = report['matching']['features']
pairs = report['matching']['pairs']
print('feature counts:', features[:4])
print('image-pair records:', len(pairs))
print('connected components:', report['matching']['components'])
print('unregistered images:', report['unregistered'])
print('warnings:', report['warnings'])
print('bundle adjustment:', report['mapping'])
```

```text
feature counts: [{'name': 'DSC_4031.jpg', 'count': 4042}, {'name': 'DSC_4043.jpg', 'count': 3651}, {'name': 'DSC_4037.jpg', 'count': 4022}, {'name': 'DSC_4034.jpg', 'count': 4296}]
image-pair records: 105
connected components: [['DSC_4031.jpg', 'DSC_4034.jpg', 'DSC_4037.jpg', 'DSC_4043.jpg', 'DSC_4046.jpg', 'DSC_4049.jpg', 'DSC_4052.jpg', 'DSC_4055.jpg', 'DSC_4058.jpg', 'DSC_4061.jpg', 'DSC_4064.jpg', 'DSC_4067.jpg', 'DSC_4070.jpg', 'DSC_4073.jpg', 'DSC_4076.jpg', 'DSC_4079.jpg', 'DSC_4085.jpg', 'DSC_4088.jpg', 'DSC_4091.jpg', 'DSC_4094.jpg']]
unregistered images: []
warnings: []
bundle adjustment: {'seconds': 1.0065525000100024, 'components': 1, 'selected_component': 0, 'bundle_before': {'count': 5337, 'rms_px': 0.728579838084674, 'median_px': 0.3319122519406765, 'p90_px': 1.1678615606086553}, 'bundle_after': {'count': 5337, 'rms_px': 0.7332277297710746, 'median_px': 0.31641282707055385, 'p90_px': 1.1142267136128334}, 'bundle_loss': 'Soft L1; scale in pixels'}
```

## Фокус тоже неизвестен

Для этой серии выбрана модель `SIMPLE_PINHOLE`. В ней один фокус $f$ используется по горизонтали и вертикали, главная точка стоит в центре изображения, дисторсия равна нулю. Этот выбор согласуется с PINHOLE-моделью, сопровождающей обработанные снимки источника; численные параметры оттуда не копируются. Это проверяемое ограничение примера, а не универсальная модель любого объектива.

Размер изображения — 1000 × 665 пикселей. Начальное приближение берёт 1.2 от большей стороны: $f_0=1.2\cdot1000=1200$ px. Число 1.2 — эвристика для старта, а не измерение Nikon. Дальше фокус уточняется по согласованности наблюдений. Его окончательное значение выводится ниже из реально сохранённой модели.

Для исходных, невыпрямленных фотографий `SIMPLE_RADIAL` добавляет один радиальный коэффициент. `OPENCV` хранит два фокуса, главную точку, два радиальных и два тангенциальных коэффициента. Добавление неизвестных не гарантирует точность: слабые ракурсы могут позволить дисторсии компенсировать ошибочную форму. Совместимая калибровка из R03 уменьшает такую свободу; другой размер кадра или кроп требуют пересчёта внутренних параметров.

```python
for camera in scene['cameras']:
    K = np.array(camera['K'])
    print('model:', camera['model'], 'size:', camera['image_size_px'])
    print('K =\n', K)
    print('initial focal / fitted focal:', 1.2 * max(camera['image_size_px']), K[0, 0])
    print('distortion:', camera['distortion'])
```

```text
model: SIMPLE_PINHOLE size: [1000, 665]
K =
 [[636.19154997   0.         499.5       ]
 [  0.         636.19154997 332.        ]
 [  0.           0.           1.        ]]
initial focal / fitted focal: 1200.0 636.1915499678714
distortion: {'model': 'Brown rational on normalized x/z,y/z', 'k1': 0.0, 'k2': 0.0, 'p1': 0.0, 'p2': 0.0, 'k3': 0.0, 'k4': 0.0, 'k5': 0.0, 'k6': 0.0}
```

## Одна точка проходит обратно в фотографию

Проверка файла начинается с одного трека. Положение $X_w$ задано тремя координатами в общей системе сцены. Матрица $R$ и перенос $t$ переводят его в координаты выбранной камеры:

```math
X_c=R X_w+t.
```

У $R$ нет единиц, а у $X_w$, $X_c$ и $t$ одни и те же условные единицы сцены. В каждой строке матрицы выполняются три умножения, сумма и прибавление соответствующего переноса. Код печатает все три произведения отдельно. Положительное $z_c$ означает, что точка находится перед камерой.

Далее $x_c/z_c$ и $y_c/z_c$ — безразмерные направления. Фокус в пикселях превращает их в пиксельные смещения; главная точка задаёт начало этих смещений:

```math
\begin{aligned}
u&=f_x(x_c/z_c)+c_x,\\
v&=f_y(y_c/z_c)+c_y.
\end{aligned}
```

COLMAP отсчитывает координаты от угла изображения: центр первого пикселя имеет координаты (0.5, 0.5). В курсе этот центр равен (0, 0). Поэтому при экспорте из измерений **и** главной точки вычитается 0.5. Если изменить только одну сторону сравнения, появится систематический промах.

```python
point = scene['points'][0]
observation = point['observations'][0]
view = views[observation['view_id']]
camera = cameras[view['camera_id']]
assert camera['model'] == 'SIMPLE_PINHOLE'
R = np.array(view['world_to_camera']['R'])
t = np.array(view['world_to_camera']['t'])
X = np.array(point['xyz'])
K = np.array(camera['K'])
for i, axis in enumerate('xyz'):
    products = R[i] * X
    print(axis, 'products:', products, 'sum:', products.sum(), '+ translation:', t[i])
q = R @ X + t
direction = q[:2] / q[2]
offset = np.array([K[0, 0], K[1, 1]]) * direction
pixel = offset + K[:2, 2]
residual = pixel - observation['xy']
print('camera point:', q)
print('direction:', direction, 'pixel offset:', offset)
print('principal point:', K[:2, 2], 'predicted:', pixel)
print('measured:', observation['xy'], 'residual:', residual, 'length:', np.linalg.norm(residual))
np.testing.assert_allclose(pixel, observation['reprojection_xy'], atol=1e-8)
```

```text
x products: [-2.42922359e+00 -3.40082916e-04  1.40069895e-01] sum: -2.2894937830318107 + translation: 3.057220562768791
y products: [-0.05787757  0.02144788 -0.46459815] sum: -0.5010278447572991 + translation: -0.7128413944616406
z products: [0.11399843 0.00364227 2.7489088 ] sum: 2.866549504322572 + translation: 2.719809876097723
camera point: [ 0.76772678 -1.21386924  5.58635938]
direction: [ 0.13742882 -0.21729165] pixel offset: [  87.43105423 -138.23911069]
principal point: [499.5 332. ] predicted: [586.93105423 193.76088931]
measured: [586.6022338867188, 193.43923950195312] residual: [0.32882035 0.32164981] length: 0.4599798011149122
```

```python
photograph = Image.open(DATA / 'images' / view['name'])
measurements, predictions = [], []
for p in scene['points']:
    for obs in p['observations']:
        if obs['view_id'] == view['id']:
            measurements.append(obs['xy'])
            predictions.append(obs['reprojection_xy'])
measurements, predictions = np.array(measurements), np.array(predictions)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax in axes:
    ax.imshow(photograph)
    ax.scatter(*measurements.T, c='#20c69b', s=8, label='measured')
    ax.scatter(*predictions.T, edgecolors='#d77a49', facecolors='none', marker='s', s=24, label='projected')
    ax.set(xlabel='u [px]', ylabel='v [px]')
axes[0].set_title(view['name'])
u, v = observation['xy']
axes[1].set(xlim=(u-25, u+25), ylim=(v+25, v-25), title='50 × 50 px')
axes[1].legend()
fig.tight_layout()
plt.show()
```

![Рисунок 2](../../assets/sfm6/ru/figure-02.png)

## Что означает ошибка в отчёте

Остаток одной метки — два числа: $r_u=u-\hat u$ и $r_v=v-\hat v$, где $\hat u,\hat v$ — измерение. Длина промаха равна $\sqrt{r_u^2+r_v^2}$. Например, 0.3 px по горизонтали и 0.4 px по вертикали дают $\sqrt{0.09+0.16}=0.5$ px.

RMS всех наблюдений сначала складывает **квадраты длин**, делит на число наблюдений $N$, затем извлекает корень. Два промаха длиной 0.5 и 1 px дают $\sqrt{(0.25+1)/2}\approx0.7906$ px. Усреднение длин дало бы 0.75 px — это другая величина. Средняя ошибка точки в COLMAP, RMS всех наблюдений и максимальный промах не взаимозаменяемы.

Следующий расчёт обходит каждый трек и проверяет экспорт. Он также намеренно добавляет 0.5 к обеим координатам прогноза. Это ровно ошибка согласования начала пикселей, а не новое обучение сцены.

```python
residuals = []
depths = []
for point in scene['points']:
    for obs in point['observations']:
        view = views[obs['view_id']]
        camera = cameras[view['camera_id']]
        assert camera['model'] == 'SIMPLE_PINHOLE'
        pose = view['world_to_camera']
        q = np.array(pose['R']) @ point['xyz'] + pose['t']
        K = np.array(camera['K'])
        prediction = np.array([K[0, 0], K[1, 1]]) * q[:2] / q[2] + K[:2, 2]
        np.testing.assert_allclose(prediction, obs['reprojection_xy'], atol=1e-8)
        residuals.append(prediction - obs['xy'])
        depths.append(q[2])
residuals = np.array(residuals)
lengths = np.linalg.norm(residuals, axis=1)
print('observations:', len(lengths))
print('RMS px:', np.sqrt(np.mean(lengths ** 2)))
print('median / p90 px:', np.quantile(lengths, [.5, .9]))
print('nonpositive depths:', np.count_nonzero(np.array(depths) <= 0))
print('RMS with a +0.5 px origin error:', np.sqrt(np.mean(np.sum((residuals + .5)**2, axis=1))))
np.testing.assert_allclose(np.sqrt(np.mean(lengths**2)), scene['reprojection']['rms_px'], atol=1e-8)
```

```text
observations: 5337
RMS px: 0.7332277297710753
median / p90 px: [0.31641283 1.11422671]
nonpositive depths: 0
RMS with a +0.5 px origin error: 1.019695686024888
```

## Уточнение может уменьшить медиану и увеличить RMS

В сохранённом проходе RMS после дополнительного bundle adjustment изменился с 0.7286 до 0.7332 px. При этом медиана уменьшилась с 0.3319 до 0.3164 px, а 90-й процентиль — с 1.1679 до 1.1142 px. Программа не минимизировала ровно тот RMS, который мы печатаем для сравнения: в этом шаге используется Soft L1, плавная устойчивая ошибка.

У неё есть длина промаха $d\geq0$ в пикселях и масштаб $c>0$ в пикселях. Здесь $c=2$ px. Стоимость одного двумерного наблюдения:

```math
L(d)=c^2\left(\sqrt{1+(d/c)^2}-1\right).
```

Сначала деление на $c$ убирает единицы. Затем возведение в квадрат, прибавление единицы и корень дают безразмерное число. Вычитание единицы обеспечивает $L(0)=0$; умножение на $c^2$ возвращает квадрат пикселя.

При $d=1$ px последовательность такова: $d/c=0.5$, квадрат $0.25$, сумма $1.25$, корень $1.118034$, вычитание даёт $0.118034$, итог $4\cdot0.118034=0.472136$ px². Обычная половина квадрата дала бы $1^2/2=0.5$ px². При $d=10$ px Soft L1 даёт $4(\sqrt{26}-1)=16.3961$ px² вместо 50 px². Большой промах остаётся дорогим, но уже не доминирует настолько сильно.

Наклон этой стоимости равен $d/\sqrt{1+(d/c)^2}$. Он получается правилом цепочки: производная корня $b=\sqrt a$ равна $1/(2b)$, поскольку из $b^2=a$ следует $2b\,db/da=1$. Множители $c^2$, $1/(2\sqrt{1+(d/c)^2})$ и $2d/c^2$ сокращаются до указанного наклона. При $d=10$, $c=2$ он равен $10/\sqrt{26}\approx1.9612$, тогда как у половины квадрата наклон равен 10. Уточнение получает меньший толчок от выброса. Это объясняет разные направления изменения медианы и RMS; само по себе оно ещё не доказывает точность формы.

```python
c = 2.
for d in (0., 1., 10.):
    relative = d / c
    square = relative**2
    root = np.sqrt(1 + square)
    cost = c**2 * (root - 1)
    slope = d / root
    print('d:', d, 'd/c:', relative, 'square:', square, 'root:', root,
          'Soft L1:', cost, 'half square:', .5*d*d, 'slope:', slope)
```

```text
d: 0.0 d/c: 0.0 square: 0.0 root: 1.0 Soft L1: 0.0 half square: 0.0 slope: 0.0
d: 1.0 d/c: 0.5 square: 0.25 root: 1.118033988749895 Soft L1: 0.4721359549995796 half square: 0.5 slope: 0.8944271909999159
d: 10.0 d/c: 5.0 square: 25.0 root: 5.0990195135927845 Soft L1: 16.396078054371138 half square: 50.0 slope: 1.9611613513818404
```

## Отдельный снимок не должен тайно улучшать облако

Кадр `DSC_4040.jpg` не участвовал в поиске обучающей геометрии. Чтобы сравнить прогноз с его измерениями, всё равно требуется положение этой камеры. Оно находится отдельной задачей PnP по уже неподвижному облаку.

Соответствия этого кадра заранее делятся детерминированным хешем имени снимка и округлённых координат пикселя. Несколько описаний одной позиции объединяются до разделения. Примерно три четверти позиций используются для оценки позы, остальные — для проверки. Поза, внутренние параметры и точки не уточняются по проверочной четверти. В ней учитываются все оставленные кандидаты, включая ошибочные сопоставления: большой промах нельзя незаметно убрать и объявить оценку точной.

В текущем результате 213 деталей определяют позу, 54 других оценивают её. У 51 из 54 промах не превышает 4 px; медиана равна 0.3559 px. Но три плохие ассоциации поднимают RMS до 91.5045 px, а крупнейший промах составляет 575.54 px. Поэтому рядом нужны и распределение, и доля согласованных наблюдений, и сами изображения. Одна медиана скрыла бы проблему, один RMS скрыл бы тот факт, что большая часть новых деталей согласована.

Это проверка новых измерений при отдельно найденной позе, а не независимое измерение истинной траектории камеры. Ошибка позы может зависеть от ошибок облака. Для физической точности понадобились бы внешние метки или другая измерительная система. Цвет этого снимка позднее останется проверочным при обучении гауссиан.

```python
for evaluation in report['evaluation']:
    print('image:', evaluation['name'], 'status:', evaluation['status'])
    print('pose observations / scored observations:', evaluation.get('pose_fit_count'), evaluation.get('score_count'))
    print('split:', evaluation.get('split_rule'))
    print('score:', evaluation.get('score'))
training_names = {view['name'] for view in scene['views']}
assert 'DSC_4040.jpg' not in training_names
assert all(obs['view_id'] in views for point in scene['points'] for obs in point['observations'])
```

```text
image: DSC_4040.jpg status: evaluated
pose observations / scored observations: 213 54
split: One descriptor association per rounded integer pixel location; SHA256(name:x:y) first 32 bits modulo 4; zero is scoring
score: {'count': 54, 'rms_px': 91.50448793745615, 'median_px': 0.3559171592967075, 'p90_px': 1.3685054774370309, 'within_threshold_fraction': 0.9444444444444444, 'threshold_px': 4.0, 'positive_depth_fraction': 1.0}
```

## Почему короткая серия ломается

При уменьшении набора важнее расстояние между ракурсами, чем само число файлов. В контрольном проходе остаются восемь широко разнесённых снимков той же сцены. Изображения резкие, но общих устойчивых деталей между соседними ракурсами уже не хватает для полного восстановления. Этот опыт воспроизводится настройками `config-sparse.json`; его результат сохранён отдельно.

В диагностике есть несколько разных ситуаций:

| Наблюдение | Что проверяется следующим |
|---|---|
| На одном кадре почти нет деталей | Размер изображения, смаз, пустая поверхность; отдельный счётчик SIFT |
| Деталей много, а проверенных пар мало | Повторяющаяся текстура, блики, слишком большой поворот, разные состояния сцены |
| Граф пар распадается на части | Между группами нет надёжного мостика; дополнительные соседние ракурсы полезнее повторного запуска с теми же данными |
| Граф связан, но камеры не регистрируются | Параллакс, начальная пара, поддержка PnP и выбранная модель камеры; одной связности недостаточно |
| Ошибка мала, но восстановлена половина кадров | Это частичная модель. Средний промах описывает только включённые наблюдения |
| После экспорта все точки смещены примерно одинаково | Начало пикселей, кроп, размер кадра, главная точка и направление преобразования позы |

Бесконтрольное увеличение порога геометрической ошибки может добавить камеры вместе с ложными соответствиями. Тогда отчёт выглядит полнее, а форма становится хуже. Доля зарегистрированных кадров, распределение ошибок, длины треков и новые измерения проверяются вместе.

```python
diagnostic = read_json(DATA / 'report-sparse.json')
for key in ('status', 'registered_images', 'reconstruction_images', 'points', 'reprojection', 'unregistered', 'warnings'):
    print(key, ':', diagnostic[key])
track_lengths = np.array([len(p['observations']) for p in scene['points']])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].hist(track_lengths, bins=np.arange(1.5, track_lengths.max() + 1.5), color='#425cd6')
axes[0].set(xlabel='observations per point', ylabel='points')
axes[1].hist(lengths, bins=35, color='#d77a49')
axes[1].set(xlabel='reprojection error [px]', ylabel='observations')
fig.tight_layout()
plt.show()
```

```text
status : partial
registered_images : 4
reconstruction_images : 8
points : 173
reprojection : {'count': 519, 'rms_px': 0.6731031068275042, 'median_px': 0.22959336558503093, 'p90_px': 1.180720691916341}
unregistered : ['DSC_4034.jpg', 'DSC_4037.jpg', 'DSC_4061.jpg', 'DSC_4076.jpg']
warnings : ['Some photographs are unregistered; inspect their feature counts and verified connections']
```

![Рисунок 3](../../assets/sfm6/ru/figure-03.png)

## Что уходит в следующий этап

`scene.json` версии `gs-course-sfm-v1` связывает камеры, точки, цвет и треки. Внутренние параметры относятся к записанному размеру фотографий. Оси камеры направлены вправо, вниз и вперёд; $R,t$ переводят мир в камеру. Центр камеры в мире равен $C=-R^Tt$, а не просто $-t$.

`sparse/0/` сохраняет модель COLMAP. В `undistorted/` лежат выпрямленные изображения с соответствующими камерами. Для невыпрямленных входов эта камера может отличаться от исходной размером кадра и главной точкой: обучению передаётся согласованная пара «изображение + параметры», а не случайная смесь двух этапов.

Физический размер скульптуры из монокулярных фотографий не найден. Растяжение всей сцены и переносов камер в одно число оставляет проекции прежними. Масштабная метка с известной длиной дала бы коэффициент перевода условных единиц в метры. Такой метки в наборе нет, поэтому единицы остаются условными.

Передача в обучение гауссиан пока содержит геометрию, а не готовую поверхность. Точки лежат там, где нашлись устойчивые детали; гладкие участки и часть бликов могут отсутствовать. Следующий этап будет строить изображение из объёмных пятен и объяснять, почему наличие облака ещё не означает качественный новый ракурс.

## Ещё одна проверка масштаба

Сцена увеличивается в три раза. Меняются ли пиксели, если вместе с координатами точек умножить на три переносы всех камер? Что получится, если изменить только точки?

<details>
<summary>Разбор</summary>

При общем масштабе камера получает $X'_c=R(3X_w)+3t=3X_c$. В отношении $x'_c/z'_c$ тройка сокращается. Фокус и главная точка не меняются, поэтому сохраняются все пиксели. Если умножить только точки, получится $R(3X_w)+t$, и общий множитель вынести нельзя: камера уже стоит в другом месте относительно объекта. Маленький код проверяет оба случая на настоящем треке.

</details>

```python
point = scene['points'][0]
obs = point['observations'][0]
view = views[obs['view_id']]
camera = cameras[view['camera_id']]
R = np.array(view['world_to_camera']['R'])
t = np.array(view['world_to_camera']['t'])
X = np.array(point['xyz'])
K = np.array(camera['K'])
def pixel_from_camera(q):
    return np.array([K[0, 0], K[1, 1]]) * q[:2] / q[2] + K[:2, 2]
baseline = pixel_from_camera(R @ X + t)
joint_scale = pixel_from_camera(R @ (3 * X) + 3 * t)
points_only = pixel_from_camera(R @ (3 * X) + t)
print('joint scaling difference [px]:', np.linalg.norm(joint_scale - baseline))
print('points-only scaling difference [px]:', np.linalg.norm(points_only - baseline))
np.testing.assert_allclose(joint_scale, baseline, atol=1e-9)
```

```text
joint scaling difference [px]: 2.842170943040401e-14
points-only scaling difference [px]: 301.9475101390662
```

Подробности используемой реализации: [руководство COLMAP](https://colmap.github.io/tutorial.html), [формат камер и треков](https://colmap.github.io/format.html), [PyCOLMAP](https://github.com/colmap/pycolmap).
