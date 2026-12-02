[Jupyter-ноутбук](../../notebooks/ru/learning-06.ipynb)


# L06. Какие вычисления можно не делать

[Программа курса](../../CURRICULUM_ru.md) · [English](../en/learning-06-en.md)

В S06 каждый пиксель получил вклад каждого видимого пятна. Такой код удобно разбирать, но большое облако быстро делает его дорогим. Большинство дальних хвостов почти ничего не добавляет, а за плотным передним слоем многие элементы уже не видны.

Ускорение начинается с конкретного вопроса: какие пары «пятно–пиксель» можно пропустить и что при этом изменится? Одна и та же сцена ниже проходит полный расчёт и расчёт с управляемыми отсечениями. Отдельно сравниваются цвет, производная и число операций. Маленькая ошибка картинки ещё не доказывает правильный градиент.

```python
from pathlib import Path
import sys, copy, math, json, time
import numpy as np
import matplotlib.pyplot as plt
import torch
ROOT = Path.cwd() if (Path.cwd() / 'static_training.py').exists() else Path.cwd().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from static_training_examples import *
from static_training import GaussianModel, StaticTrainer, TrainingConfig, render, gradient_check, sh_basis
from static_losses import image_loss, ssim_statistics
from render_scene import manual_scene
from render_appearance import real_sh_basis
torch.set_num_threads(1)
np.set_printoptions(precision=8, suppress=True)
```

## Плитка сначала меняет организацию работы

Опыт использует кадр 32 × 24 и 24 экранных эллипса. Полный перебор — $32\cdot24\cdot24=18432$ проверки квадратичного расстояния. Часть пятен перекрывается в центре, остальные разнесены по кадру. Эталон имеет бесконечные хвосты, без раннего выхода.

Плитка — небольшой прямоугольник пикселей с общим списком кандидатов. Сторона 8 px даёт 4 столбца и 3 строки плиток, всего 12. Одно пятно может попасть в несколько списков; число ссылок «пятно–плитка» не равно числу пятен. Если хвосты не ограничены, каждый Gaussian касается всех плиток: одна перегруппировка ещё не экономит вычисления.

Кнопка измерения запускает реальные повторные расчёты здесь, в браузере. Это время JavaScript на CPU. Оно не является временем CUDA и не переносится на другую машину.

```python
splats=raster_scene();shifted=copy.deepcopy(splats);shifted[0]['x']+=.7
target=raster_image(shifted)['image']
exact=raster_image(splats,target=target)
fast=raster_image(splats,target=target,cutoff=.001,stop=.001)
print('Full / approximate q evaluations:',exact['evaluations'],fast['evaluations'])
print('Splat-tile references:',fast['tile_references'])
print('Maximum linear RGB error:',np.max(abs(fast['image']-exact['image'])))
print('dMSE/dx0:',exact['center_gradient'],fast['center_gradient'])
fig,axes=plt.subplots(1,3,figsize=(11,3.4))
for ax,image,title in zip(axes,[exact['image'],fast['image'],np.clip(abs(fast['image']-exact['image'])*30,0,1)],['Полный','С отсечением','Модуль ошибки ×30']):
    ax.imshow(image);ax.set(title=title,xlabel='u, px',ylabel='v, px')
plt.tight_layout();plt.show()
```

```text
Full / approximate q evaluations: 18432 11374
Splat-tile references: 180
Maximum linear RGB error: 0.003574335581914889
dMSE/dx0: -0.0001295804830832511 -0.00012968080808438577
```

![Рисунок 1](../../assets/learning6/ru/figure-01.png)

## Из уровня веса получается граница

У экранного следа $G(p)=\exp(-q/2)$, где $q=(p-\mu)^T\Sigma^{-1}(p-\mu)$ — безразмерное расстояние с учётом формы. Сохраним только $G\geq\varepsilon$, где $0<\varepsilon<1$. Логарифм из S01 раскрывает границу:

```math
\exp(-q/2)\geq\varepsilon
\quad\Longleftrightarrow\quad
q\leq-2\ln\varepsilon.
```

При $\varepsilon=0.001$ правая часть 13.8155106, а относительный радиус $r=\sqrt{13.8155106}=3.7169222$. Для осевого следа с ширинами 3.2 и 2.6 px полуширины прямоугольника равны 11.894151 и 9.6640 px. Это граница **выбранного уровня**, не настоящий конец Gaussian.

Для произвольной повёрнутой ковариации безопасный круг использует наибольшее собственное значение $\lambda_{\max}$: радиус $r\sqrt{\lambda_{\max}}$. Собственное значение имеет размерность px², корень — px. Прямоугольник вокруг круга может включать лишние кандидаты, но не теряет выбранный эллипс. Точнее осевые границы имеют полуширины $r\sqrt{\Sigma_{xx}}$ и $r\sqrt{\Sigma_{yy}}$; даже повёрнутый эллипс обладает такими максимальными координатными отклонениями.

Список плитки строится пересечением прямоугольников. Внутри плитки дополнительно проверяется настоящее $q$, поэтому углы прямоугольника не становятся частью следа. Отрицательная координата границы обычна; её обрезка к кадру не меняет центр пятна.

В Python-тренере параметр `support_sigma` задаёт относительный радиус напрямую. Радиус 3 соответствует весу $\exp(-9/2)\approx0.011109$, а не 0.001. Нулевое отсечение хвоста в браузере и `support_sigma=None` в Python означают полный след. Одинаковые названия «три сигмы» не заменяют численное сравнение настроек.

## Порядок и остановка

В каждой плитке кандидаты идут по глубине центров от ближнего к дальнему. При равной глубине сохраняется порядок файла. Этот порядок совпадает с S06, но он всё ещё приближает объёмные перекрытия: два больших пересекающихся эллипсоида не имеют одного физического порядка для всех лучей.

Перед очередным слоем остаётся доля видимости $T$. После его локальной opacity $\alpha$ она становится $T(1-\alpha)$. При $T<\tau$ можно закончить проход и считать оставшийся цвет фоном. Почему это разумно? Все цвета в 0–1, поэтому любой ещё не вычисленный фоновой суффикс отличается от выбранного фона не больше чем на 1 в канале. В итоговом цвете разница умножается на $T$: абсолютная ошибка канала не больше $T<\tau$ **для одного лишь раннего выхода при том же префиксе**.

Это не общий предел ошибки кадра с обрезанными хвостами: эти ошибки уже изменили префикс. И это не предел ошибки производной. Производная узкого Gaussian может быть большой там, где его вес уже мал. В одномерном срезе $|\partial G/\partial\mu|=G|x-\mu|/s^2$; уменьшение $s$ повышает чувствительность.

В опыте при $\varepsilon=\tau=0.001$ полные 18432 проверки превращаются в 11374. Максимальный промах линейного RGB примерно 0.00357434, больше 0.001 из-за совокупного отсечения хвостов. Эти числа относятся к данной сцене 32 × 24 с 24 пятнами, а не к универсальному коэффициенту ускорения.

## Обратный проход видит то, что стоит позади

Чтобы найти производную по opacity слоя $i$, отделим уже накопленный префикс $P_i$, видимость перед слоем $T_i$ и цвет **всего суффикса** позади него $B_i$, включая фон:

```math
C=P_i+T_i\bigl[\alpha_i c_i+(1-\alpha_i)B_i\bigr].
```

Префикс и $T_i$ не зависят от данной $\alpha_i$. Поэтому:

```math
\frac{\partial C}{\partial\alpha_i}=T_i(c_i-B_i),
\qquad
\frac{\partial C}{\partial c_i}=T_i\alpha_i.
```

Увеличение opacity одновременно добавляет цвет слоя и закрывает то, что было за ним. Если оставить только первое слагаемое $T_ic_i$, производная окажется неправильной даже при безупречной картинке прямого прохода.

Для красного слоя с $\alpha_1=0.5$, синего с $\alpha_2=0.5$ и белого фона, как в S06, суффикс за красным равен $(0.5,0.5,1)$. Поэтому производная цвета по красной opacity — $(0.5,-0.5,-1)$. За синим остаётся белый фон, а $T_2=0.5$, так что его производная — $(-0.5,-0.5,0)$. Отрицательные значения обозначают потерю закрываемого цвета, а не отрицательную непрозрачность.

Если цель пикселя $(0.7,0.3,0.4)$, а предсказание $(0.75,0.25,0.5)$, остаток равен $(0.05,-0.05,0.1)$. MSE усреднена по трём каналам, поэтому градиент RGB — $(0.0333333,-0.0333333,0.0666667)$. Скалярное произведение с производной красной opacity даёт $-0.0333333$. Возрастание opacity немного уменьшит эту конкретную ошибку.

Суффикс удобно собирать с конца: начать с фона и по очереди вычислять $B\leftarrow\alpha c+(1-\alpha)B$. Видимости $T_i$ можно сохранить прямым проходом. Восстановление через деление на $1-\alpha_i$ плохо обусловлено около непрозрачного слоя; ограничение alpha или хранение дополнительных величин меняет вычислительный договор и должно быть явным.

```python
ledger=backward_layers([[1,0,0],[0,0,1]],[.5,.5],[1,1,1])
target_pixel=np.array([.7,.3,.4]);rgb_gradient=2*(ledger['color']-target_pixel)/3
print('Color:',ledger['color'])
print('dRGB/dalpha:',ledger['alpha_derivatives'])
print('dMSE/dalpha:',ledger['alpha_derivatives']@rgb_gradient)
epsilon=1e-6
def pixel_loss(alpha):
    c=backward_layers([[1,0,0],[0,0,1]],alpha,[1,1,1])['color']
    return np.mean((c-target_pixel)**2)
print('Finite difference red opacity:',(pixel_loss([.5+epsilon,.5])-pixel_loss([.5-epsilon,.5]))/(2*epsilon))
```

```text
Color: [0.75 0.25 0.5 ]
dRGB/dalpha: [[ 0.5 -0.5 -1. ]
 [-0.5 -0.5  0. ]]
dMSE/dalpha: [-0.03333333 -0.        ]
Finite difference red opacity: -0.033333333329665926
```

## От opacity обратно к форме

Локальная opacity — произведение $\alpha=oG$. Поэтому $\partial\alpha/\partial o=G$ и $\partial\alpha/\partial G=o$. Если хранится logit $h$, то из L02 $\partial o/\partial h=o(1-o)$. Эти множители соединяются с найденной производной цвета.

Пусть $d=p-\mu$ и $Q=\Sigma^{-1}$. Для симметричной матрицы $Q$:

```math
q=Q_{xx}d_x^2+2Q_{xy}d_xd_y+Q_{yy}d_y^2,\qquad
\frac{\partial G}{\partial\mu}=GQd.
```

Знак получается из двух минусов: $G=\exp(-q/2)$ даёт множитель $-G/2$, а производная $q$ по центру — $-2Qd$. Для отдельного хранимого элемента $Q_{xy}$ производная веса равна $-Gd_xd_y$; двойка в смешанном члене сокращает деление на 2. Для $Q_{xx}$ получается $-Gd_x^2/2$.

В осевом примере $x-\mu_x=1$ px, $s_x=2$ px, $G=0.5$, $o=0.6$ имеем $\partial\alpha/\partial\mu_x=oG(x-\mu_x)/s_x^2=0.075$ на px. Если $\partial L/\partial\alpha=-0.04$, то $\partial L/\partial\mu_x=-0.003$ ошибки на px. Здесь две ветви. Производная по экранному центру проходит через проекцию: при $W=I$ и $f_x/z=20$ px на единицу мира её вклад по мировому $x$ равен $-0.003\cdot20=-0.06$ ошибки на единицу мира. Масштабы и quaternion из этой ветви не меняются. Отдельная производная по экранной ковариации проходит через $J\Sigma_c J^T$, где $\Sigma_c$ — матрица 3D-ковариации в осях камеры. Эта ветвь обновляет форму и добавляет вклад в мировой центр, поскольку $J$ тоже зависит от центра. Числовой проход от обратной ковариации до логарифма ширины, глубины и нормированного quaternion разобран в [L02](learning-02.md).

Проверка малым возмущением должна использовать **тот же** рендер и loss. Изменение только точности числа или правила отсечения уже меняет проверяемую функцию. Для производной центра ниже цель построена отдельным смещением первого пятна на 0.7 px; эталон не сравнивается с самим собой.

```python
plus=copy.deepcopy(splats);minus=copy.deepcopy(splats)
plus[0]['x']+=1e-5;minus[0]['x']-=1e-5
def loss_for(scene,**options):return np.mean((raster_image(scene,**options)['image']-target)**2)
finite=(loss_for(plus)-loss_for(minus))/2e-5
print('Full center derivative: analytic / numerical',exact['center_gradient'],finite)
assert abs(finite-exact['center_gradient'])<1e-9
same=raster_image(splats,tile_size=4,target=target)
assert np.array_equal(same['image'],exact['image'])
print('Changing tile size without approximations leaves pixels identical.')
```

```text
Full center derivative: analytic / numerical -0.0001295804830832511 -0.0001295804830793543
```

```text
Changing tile size without approximations leaves pixels identical.
```

## Граница решения не дифференцируется

Сортировка, список плитки, отсечение по $q$ и ранний выход — решения «да или нет». Внутри фиксированного набора обычный backward считает производную правильно. На границе переключения функция может иметь излом или скачок; один градиент не описывает переход между двумя порядками.

Для красного и синего слоёв с opacity 0.5 перестановка меняет центральный RGB с $(0.75,0.25,0.5)$ на $(0.5,0.25,0.75)$. Сколь угодно малый переход глубины через равенство способен дать этот конечный скачок. Численная производная через обе стороны равенства будет зависеть от размера возмущения. Это не устраняется уменьшением допуска теста.

Поэтому сначала сравниваются полный и плиточный рендеры без приближений. Затем добавляются граница хвоста и ранний выход по отдельности, проверяются абсолютная ошибка RGB и разность градиентов. У границы отдельно отмечается изменение активного набора. Нулевая производная после отсечения не доказывает, что параметр физически не влияет на кадр.

```python
# The same comparison through the complete differentiable 3D renderer.
scene=manual_scene();scene['image_size_px']=[32,24]
scene['camera']['intrinsics']=[32,32,15.5,11.5]
original=copy.deepcopy(scene['splats'][0]);scene['splats']=[]
for i in range(12):
    row=copy.deepcopy(original);row.update(id=f'layer-{i}',center=[.02*np.sin(i),.02*np.cos(i),4+i*.03],scales=[.5,.4,.2],opacity=.55,color_linear=[.3,.6,.2])
    scene['splats'].append(row)
model=GaussianModel.from_scene(scene)
target_scene=copy.deepcopy(scene);target_scene['splats'][0]['center'][0]+=.1
target_torch=render(GaussianModel.from_scene(target_scene)).image.detach()
frame3d={'target_linear':target_torch}
reference=render(model)
tiled=render(model,backend='tiled',tile_size=8,support_sigma=None,early_threshold=0)
print('Exact tiled max error:',float((reference.image-tiled.image).abs().max().detach()))
assert torch.allclose(reference.image,tiled.image,atol=1e-12,rtol=1e-12)
for backend,settings in [('dense',{}),('tiled',{'tile_size':8,'support_sigma':None,'early_threshold':0})]:
    report=gradient_check(model,frame3d,groups=('centers','log_scales','opacity_logits'),backend=backend,**settings)
    print(backend,report)
    assert max(r['absolute_error'] for r in report)<1e-7
approximate=render(model,backend='tiled',tile_size=8,support_sigma=3.,early_threshold=.001)
print('Approximate 3D max error:',float((reference.image-approximate.image).abs().max().detach()))
print('Dense / tiled work:',reference.work,approximate.work)
for name,settings in [('dense',{}),('tiled',{'backend':'tiled','tile_size':8,'support_sigma':3.,'early_threshold':.001})]:
    with torch.no_grad():
        render(model,**settings)
        started=time.perf_counter()
        for _ in range(5):render(model,**settings)
        elapsed=(time.perf_counter()-started)/5
    print(name,'CPU float64 seconds per forward:',elapsed)
print('One dense N*H*W float64 array:',model.count*32*24*8,'bytes')
```

```text
Exact tiled max error: 2.220446049250313e-16
dense [{'group': 'centers', 'active': True, 'index': [0, 0], 'analytic': -0.00018235631579953924, 'numerical': -0.00018235631581060645, 'absolute_error': 1.1067210516080284e-14}, {'group': 'log_scales', 'active': True, 'index': [1, 0], 'analytic': -2.701538539585029e-05, 'numerical': -2.70153852096789e-05, 'absolute_error': 1.8617138741543714e-13}, {'group': 'opacity_logits', 'active': True, 'index': [1], 'analytic': -3.3485012076504447e-06, 'numerical': -3.348501207299563e-06, 'absolute_error': 3.508817043341994e-16}]
```

```text
tiled [{'group': 'centers', 'active': True, 'index': [0, 0], 'analytic': -0.00018235631579953922, 'numerical': -0.00018235631581069116, 'absolute_error': 1.1151940915860026e-14}, {'group': 'log_scales', 'active': True, 'index': [1, 0], 'analytic': -2.7015385395850265e-05, 'numerical': -2.701538520942479e-05, 'absolute_error': 1.864254735826909e-13}, {'group': 'opacity_logits', 'active': True, 'index': [1], 'analytic': -3.348501207650439e-06, 'numerical': -3.348501207638376e-06, 'absolute_error': 1.2063019718322118e-17}]
Approximate 3D max error: 0.042886250447094154
Dense / tiled work: {'backend': 'dense', 'splats': 12, 'valid_splats': 12, 'pixel_splat_pairs': 9216, 'composited_pairs': 9216, 'tiles': 0, 'selected_tile_splat_pairs': 0} {'backend': 'tiled', 'splats': 12, 'valid_splats': 12, 'pixel_splat_pairs': 9192, 'composited_pairs': 3989, 'tiles': 12, 'selected_tile_splat_pairs': 144}
dense CPU float64 seconds per forward: 0.002193819999229163
```

```text
tiled CPU float64 seconds per forward: 0.030119419994298367
One dense N*H*W float64 array: 73728 bytes
```

## Один вход на CPU и Intel GPU

Для отдельного замера сохранена сцена 64 × 48 с 64 повёрнутыми анизотропными пятнами и SH степени 1. Цель отличается сдвигом мирового x первого пятна на 0.1 единицы. CPU и GPU получают один и тот же JSON и target; хэши обоих входов есть в отчётах. Здесь измеряется не обучение по фотографиям, а численно контролируемый прямой и обратный проход полного рендерера.

Скрипт [benchmark_static_render.py](../../scripts/benchmark_static_render.py) выбирает устройство явно: `cpu`, `cuda` или `xpu`. Отсутствие выбранного GPU даёт ошибку, а не скрытую замену CPU. В сохранённом опыте используется Intel Arc через PyTorch XPU. Это отдельный вычислительный путь от браузерной демонстрации. Видеокарта не нужна для чтения сохранённых результатов ниже.

Оба устройства сравниваются в float32. CPU float64 отдельно служит численным эталоном, чтобы отличие из-за точности не было названо ошибкой устройства. Сверяются RGB и все активные группы градиентов: центры, логарифмы ширин, quaternion, opacity и SH. Постоянный sigmoid RGB здесь неактивен, поскольку цвет задан SH. Общие настройки отсечения и порядок слоёв зафиксированы в каждом отчёте.

Перед отсчётом и после вычисления GPU синхронизируется: без этого таймер мог бы измерить лишь постановку работы в очередь. Есть прогрев, затем отдельные повторы; сохраняются все времена, среднее, медиана, минимум и максимум. Прямой проход отделён от функции ошибки и backward. Рост массива и память GPU показаны отдельно от рабочего набора всего процесса CPU: это разные области учёта.

На графике время в миллисекундах, вертикальная шкала логарифмическая. Значения 1, 10 и 100 ms идут с одинаковым шагом, поскольку каждый раз отличаются в десять раз. Числа относятся к этой машине, реализации и размеру задачи.

```python
report_dir=ROOT/'data'/'static-training-example'
report_names=['benchmark-cpu-dense.json','benchmark-xpu-dense.json',
              'benchmark-cpu-tiled.json','benchmark-xpu-tiled.json']
reports=[json.loads((report_dir/name).read_text(encoding='utf-8'))
         for name in report_names if (report_dir/name).exists()]
assert any(r['device']['type']=='cpu' for r in reports)
assert any(r['device']['type']=='xpu' for r in reports)
assert all(r['status']=='completed' for r in reports)
assert len({r['scene_sha256'] for r in reports})==1
assert len({r['target_scene_sha256'] for r in reports})==1
assert len({r['dtype'] for r in reports})==1
for backend in {r['render_options']['backend'] for r in reports}:
    paired=[r for r in reports if r['render_options']['backend']==backend]
    assert len({json.dumps(r['render_options'],sort_keys=True) for r in paired})==1
for r in reports:
    check=r['against_same_dtype_cpu_backend']
    max_gradient=max((g['max_absolute_error'] for g in check['gradients'].values() if g['active']),default=0)
    print(r['device'],r['render_options']['backend'],r['dtype'],'torch',r['torch_version'],
          'RGB / gradient max error:',check['max_rgb_error'],max_gradient,
          'median total ms:',1000*r['timing']['total']['median_seconds'])
    print('Error against dense CPU float64:',r['against_cpu_float64_dense']['max_rgb_error'])
    print('memory:',r['memory'])
    print('runtime warnings:',r.get('runtime_warnings',[]))
fig,axes=plt.subplots(1,2,figsize=(11,4))
labels=[r['device']['type'].upper()+'\n'+r['render_options']['backend'] for r in reports]
for ax,key,title in zip(axes,['forward','loss_and_backward'],['Прямой проход, ms','Ошибка + backward, ms']):
    values=[1000*r['timing'][key]['median_seconds'] for r in reports]
    ax.bar(labels,values,color=['#425cd6' if r['device']['type']=='cpu' else '#d77a49' for r in reports])
    ax.set(title=title,yscale='log')
    for i,v in enumerate(values):ax.text(i,v,f'{v:.2f}',ha='center',va='bottom')
plt.tight_layout();plt.show()
```

```text
{'type': 'cpu', 'name': 'Intel64 Family 6 Model 197 Stepping 2, GenuineIntel', 'available': True} dense float32 torch 2.15.0+xpu RGB / gradient max error: 0.0 0.0 median total ms: 75.61080000596121
Error against dense CPU float64: 4.536700286550399e-07
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 457318400, 'process_lifetime_peak_working_set_bytes': 467693568, 'private_bytes': 965664768}, 'process_after': {'working_set_bytes': 457129984, 'process_lifetime_peak_working_set_bytes': 467693568, 'private_bytes': 965664768}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.'}
runtime warnings: []
{'type': 'xpu', 'index': 0, 'available': True, 'name': 'Intel(R) Arc(TM) 140T GPU (16GB)'} dense float32 torch 2.15.0+xpu RGB / gradient max error: 3.5762786865234375e-07 6.693881005048752e-10 median total ms: 26.371799991466105
Error against dense CPU float64: 4.897110011947703e-07
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 4149706752, 'process_lifetime_peak_working_set_bytes': 4251250688, 'private_bytes': 4602380288}, 'process_after': {'working_set_bytes': 4149719040, 'process_lifetime_peak_working_set_bytes': 4251250688, 'private_bytes': 4602380288}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.', 'gpu_max_allocated_bytes': 11415552, 'gpu_max_reserved_bytes': 33554432}
runtime warnings: []
{'type': 'cpu', 'name': 'Intel64 Family 6 Model 197 Stepping 2, GenuineIntel', 'available': True} tiled float32 torch 2.15.0+xpu RGB / gradient max error: 0.0 0.0 median total ms: 596.2398999836296
Error against dense CPU float64: 0.011133221049099973
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 453558272, 'process_lifetime_peak_working_set_bytes': 502976512, 'private_bytes': 963960832}, 'process_after': {'working_set_bytes': 459485184, 'process_lifetime_peak_working_set_bytes': 502976512, 'private_bytes': 970891264}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.'}
runtime warnings: []
{'type': 'xpu', 'index': 0, 'available': True, 'name': 'Intel(R) Arc(TM) 140T GPU (16GB)'} tiled float32 torch 2.15.0+xpu RGB / gradient max error: 1.7881393432617188e-07 1.0550138540565968e-10 median total ms: 4713.034200016409
Error against dense CPU float64: 0.011133221049099973
memory: {'parameter_bytes': 15872, 'gradient_bytes': 15104, 'image_bytes': 36864, 'process_before': {'working_set_bytes': 4347293696, 'process_lifetime_peak_working_set_bytes': 4462637056, 'private_bytes': 4789518336}, 'process_after': {'working_set_bytes': 4349624320, 'process_lifetime_peak_working_set_bytes': 4462637056, 'private_bytes': 4793131008}, 'note': 'Process counters include the interpreter, reference checks and caches; GPU allocated peak includes persistent model and target. These are different memory scopes.', 'gpu_max_allocated_bytes': 6327808, 'gpu_max_reserved_bytes': 8388608}
runtime warnings: []
```

![Рисунок 2](../../assets/learning6/ru/figure-02.png)

В этом замере полный проход на Intel Arc 140T занял 26.37 ms против 75.61 ms на CPU. Здесь «полный» включает рендер, функцию ошибки и backward; это медиана пяти повторов после двух прогревов. Плиточный путь дал обратную картину: 4713.03 ms на GPU против 596.24 ms на CPU. Читаемые циклы Python запускают много маленьких операций и проверяют условия между ними. На GPU к полезной арифметике добавляются запуски ядер и синхронизации. Такой результат согласуется с этими накладными расходами, но отдельного профилирования их долей здесь нет. Перенос тензоров на GPU сам по себе не превращает этот код в слитное ядро растеризатора.

При сравнении **одного и того же пути** CPU и GPU почти совпали. У dense максимальная ошибка канала RGB составила $3.58\cdot10^{-7}$, у tiled — $1.79\cdot10^{-7}$. Наибольшее относительное различие градиентов среди активных групп — $1.76\cdot10^{-5}$. А вот переход от dense к tiled при радиусе 3 и пороге видимости 0.001 дал ошибку RGB 0.0111332 и гораздо более заметное изменение производных. Для логарифмов ширин длина разности градиентов равна 0.000106135, а длина эталонного градиента — 0.0000572769:

```math
\frac{\lVert g_{\mathrm{tiled}}-g_{\mathrm{dense}}\rVert_2}{\lVert g_{\mathrm{dense}}\rVert_2}
=\frac{0.000106135}{0.0000572769}\approx1.853.
```

Здесь $g$ собирает производные всех логарифмов ширин, а длина $\lVert v\rVert_2$ означает квадратный корень из суммы квадратов координат. Одинаковые единицы числителя и знаменателя сокращаются. После умножения на 100 получается 185.3%. У центров такое относительное различие равно 94.1%. Эталон здесь — dense CPU float64; для самого dense переход к float32 менял градиенты не более чем примерно на $10^{-5}$ относительно. Поэтому большой разрыв в tiled относится к приближению рендера, а не к сбою GPU. Изменились и веса видимости, и ошибка, от которой начинается backward. Даже довольно близкие картинки могут предложить заметно разные обновления параметров.

Пик выделенной памяти тензоров GPU составил 10.89 MiB у dense и 6.03 MiB у tiled; резерв аллокатора — 32 и 8 MiB. Один MiB равен $1024^2=1048576$ байтам. В пик входят сохраняемые для backward тензоры, модель и target. Пиковый рабочий набор **всего CPU-процесса** был 446.03 и 479.68 MiB; процессы с XPU-библиотеками достигали 4054.31 и 4255.90 MiB. Эти числа включают интерпретатор, загруженные библиотеки, эталонные расчёты и кэши. Они не означают, что одному рендеру требуется несколько гигабайт тензоров, и не сравниваются напрямую с выделенной памятью GPU. Все исходные счётчики сохранены в отчётах.

## Почему GPU требует другой организации

Плотный массив весов $N\times H\times W$ хранит число для каждой пары. Для 24 пятен, 32 × 24 пикселей и float64 это $24\cdot32\cdot24\cdot8=147456$ байт, или 144 KiB. Сам RGB-кадр занимает $32\cdot24\cdot3\cdot8=18432$ байт. При росте $N$ первое число растёт гораздо быстрее. Градиенты и сохранённые промежуточные тензоры добавляют собственную память; одна формула размера массива не является замером пикового расхода процесса.

GPU выполняет много похожих операций параллельно. Плитка позволяет группе потоков повторно использовать список пятен, а каждому потоку вести свой пиксель и оставшуюся видимость. Одно пятно может быть продублировано в списках разных плиток. Ключ сортировки связывает номер плитки и глубину, после чего соседние записи образуют её диапазон. При обратном проходе несколько пикселей могут добавлять вклад в один параметр: конкурентные суммы требуют согласования, например атомарного сложения. Порядок таких сумм может менять младшие разряды float32.

Это объясняет механизм [исходного растеризатора](https://github.com/graphdeco-inria/diff-gaussian-rasterization), но приведённый Python-путь остаётся читаемым PyTorch, а браузерный — JavaScript на CPU. У них есть накладные расходы циклов и создания тензоров. Меньше пар может дать **большее** время на маленькой сцене. Маленький CPU-опыт с 12 слоями выше замеряет только прямой проход. Отдельное сравнение CPU/XPU на 64 пятнах измеряет ещё функцию ошибки и backward. Обновление Adam в эти времена не входит; его состояние занимает отдельную память.

Перед заменой эталона быстрым путём проверяются один входной файл, одинаковые камера и цветовое пространство, настройки хвостов, фильтра и выхода, выбранные пиксели, loss и градиенты всех активных групп. Изменение float64 на float32 сравнивается отдельно. Если ошибка выросла, сначала возвращается бесконечный хвост, затем отключается ранний выход: так выявляется конкретное приближение.

### Другой бюджет

Кадр стал 64 × 48 при тех же 24 пятнах. Во сколько раз вырос плотный массив весов? Можно ли гарантировать, что сокращение числа проверок в четыре раза сократит время в четыре раза? А предел ошибки раннего выхода $\tau=0.002$ применим ли к кадру, где отдельно обрезаны хвосты?

<details>
<summary>Разбор</summary>

Число пикселей выросло в четыре раза, поэтому массив float64 занимает $24\cdot64\cdot48\cdot8=589824$ байта, 576 KiB. Это ещё без RGB, градиентов и промежуточных результатов. Время не обязано уменьшаться пропорционально числу пар: подготовка и сортировка списков, управление потоками и память тоже стоят времени.

Предел 0.002 относится к замене суффикса при одном и том же уже вычисленном префиксе и RGB в 0–1. Хвосты меняют префикс и добавляют другую ошибку; обе причины измеряются отдельно. Тем более этот предел ничего не обещает о градиенте около границы отсечения.

</details>

В [L07](learning-07.md) эти механизмы соединяются в одном обучении: одни входные данные, сохранённые настройки, промежуточные сцены и измеримые причины изменения результата.
