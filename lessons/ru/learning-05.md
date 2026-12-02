[Jupyter-ноутбук](../../notebooks/ru/learning-05.ipynb)


# L05. Почему пятен становится больше и меньше

[Программа курса](../../CURRICULUM_ru.md) · [English](../en/learning-05-en.md)

Широкое пятно перекрывает две яркие детали, но между ними оставляет лишний цвет. Изменение центра лишь переносит эту проблему. Сжатие ширины приближает одну деталь и теряет другую. Здесь ограничение связано с числом элементов, а не только с неудачным шагом оптимизатора.

Клонирование и разделение дают дополнительные степени свободы. Удаление освобождает место. Эти операции дискретны: они не получаются обычным вычитанием градиента из массива прежнего размера. При изменении массива вместе с ним меняется состояние Adam из L03.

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

## Изменение сцены видно до следующего шага

В одномерном срезе белый след на чёрном фоне составлен из трёх пятен: широкого, узкого и почти прозрачного. Цель содержит две близкие детали и ещё одну слева. Каждый след даёт локальную непрозрачность $\alpha_i(x)=o_i\exp(-(x-\mu_i)^2/(2s_i^2))$; итоговая яркость равна $1-\prod_i(1-\alpha_i)$. Здесь $o_i$ — пиковая непрозрачность от 0 до 1, $s_i>0$ — ширина в пикселях.

Чёрная кривая — цель, оранжевая — исходная сцена, синяя — после выбранной операции. Никакого скрытого дообучения между ними нет. Таблица состояния показывает числовой пример моментов; ниже отдельный опыт изменит **настоящий** обучающийся 3D-тренер.

```python
grid=np.linspace(-3,3,121);initial=density_scene();target=density_target(grid)
fig,axes=plt.subplots(1,3,figsize=(12,3.4))
for ax,operation in zip(axes,['clone','split','reset']):
    after=density_change(initial,operation)
    ax.plot(grid,target,color='black',label='Цель')
    ax.plot(grid,density_profile(initial,grid),color='#d77a49',label='До')
    ax.plot(grid,density_profile(after,grid),color='#425cd6',label='После')
    ax.set(title=dict(clone='Клонирование',split='Разделение',reset='Сброс')[operation],xlabel='x, px',ylim=(0,1));ax.legend()
    print(operation,'MSE before / after',np.mean((density_profile(initial,grid)-target)**2),np.mean((density_profile(after,grid)-target)**2))
plt.tight_layout();plt.show()
```

```text
clone MSE before / after 0.03866866149827061 0.10740186963890677
split MSE before / after 0.03866866149827061 0.04818278659290421
reset MSE before / after 0.03866866149827061 0.14707479462155057
```

![Рисунок 1](../../assets/learning5/ru/figure-01.png)

## Сигнал о нехватке формы

Ошибка всего изображения не говорит, какое пятно добавить. Для каждого видимого пятна сохраняется производная ошибки по его **экранному** центру $p_i=(u_i,v_i)$. Эти две координаты измеряются в пикселях. Если $g_i=(\partial L/\partial u_i,\partial L/\partial v_i)$, то его длина:

```math
\lVert g_i\rVert=\sqrt{g_{u,i}^2+g_{v,i}^2}.
```

Например, производные $(0.006,-0.008)$ дают $\sqrt{0.000036+0.000064}=0.01$ единицы ошибки на пиксель. Это чувствительность, а не предписанное смещение на 0.01 px. Направление реального шага проходит ещё через проекцию, группу параметров и Adam.

За три наблюдения длины 0.01, 0.03, 0.02 суммируются в 0.06. Счётчик равен 3, среднее — 0.02. Невидимый вид не добавляет фиктивный ноль и не увеличивает знаменатель. Если наблюдений нет, пятно не становится кандидатом по этому критерию. Норма берётся **до** накопления: векторы $(0.01,0)$ и $(-0.01,0)$ иначе взаимно сократятся, хотя обе камеры требуют изменений.

В текущем тренере длина вычисляется после backward каждой камеры; деление градиента на размер minibatch компенсируется перед накоплением диагностической величины. Сама функция ошибки всё ещё усреднена по пикселям и каналам. Поэтому порог зависит от разрешения, нормировки loss, видимости и данных. Чужое значение порога без этих условий не имеет универсального смысла.

Высокий средний градиент отмечает проблему, но не доказывает нехватку пятен. Неверная поза камеры или блик дают тот же сигнал. Разделение в таком месте может создать «плавающий» цвет вместо исправления причины.

```python
stats=screen_gradient_stats(initial)
print('Gradients on three shifted sample grids:')
print(stats['per_view'])
print('Mean of magnitudes:',stats['mean_magnitude'])
print('Magnitude of the mean:',np.abs(stats['per_view'].mean(axis=0)))
print('Cancellation example:',np.mean(np.abs([.01,-.01])),abs(np.mean([.01,-.01])))
```

```text
Gradients on three shifted sample grids:
[[ 0.00785041  0.02562164 -0.00004289]
 [ 0.00857701  0.02562602 -0.00003445]
 [ 0.00929511  0.02572577 -0.00003199]]
Mean of magnitudes: [0.00857418 0.02565781 0.00003644]
Magnitude of the mean: [0.00857418 0.02565781 0.00003644]
Cancellation example: 0.01 0.0
```

## Клон не сохраняет прежнюю картинку

Узкое пятно можно скопировать с тем же центром, цветом, формой и opacity. Старое пятно остаётся, новое получает собственные параметры. В центре одного пятна $\alpha=0.6$. У двух совпадающих пятен суммарная непрозрачность:

```math
\alpha_{\mathrm{pair}}=0.6+(1-0.6)0.6=0.84.
```

Таким образом, копирование уже изменило изображение. Для сохранения непрозрачности **двух полностью совпадающих** следов потребовалось бы другое значение $a$: $1-(1-a)^2=0.6$, откуда $a=1-\sqrt{0.4}\approx0.3675445$. Но это равенство в центре не сохраняет весь Gaussian-профиль при постоянной пиковой opacity, а после расхождения центров условие тем более исчезает. В тренере используется обычный клон с прежней opacity; возникшая ошибка видна в журнале.

Одинаковые клоны не обязаны сразу разойтись. При полностью симметричных параметрах и состоянии они могут получать одинаковые градиенты. У нас старый элемент сохраняет моменты Adam, а новый получает нулевые: их история отличается. Но это не гарантия полезного разделения. Клон добавляет возможность, последующие кадры и обновления определяют результат.

## Широкое пятно разделяется вдоль своей оси

У широкого элемента копия в том же месте не раскрывает две детали. В учебном тренере выбирается наибольшая **локальная** ширина $s_k$ и соответствующая мировая ось — столбец $R_{:,k}$ матрицы поворота. Два новых центра:

```math
\mu_- =\mu-0.5s_kR_{:,k},\qquad
\mu_+ =\mu+0.5s_kR_{:,k}.
```

При $\mu=(1,2,4)$, $s_k=0.4$ и оси $(0,1,0)$ смещения равны $(0,\pm0.2,0)$. Центры получаются $(1,1.8,4)$ и $(1,2.2,4)$. Все три ширины каждого ребёнка делятся на 1.6; ширина 0.4 становится 0.25. В хранимом логарифме это вычитание $\ln(1.6)$, поскольку $\ln(s/1.6)=\ln s-\ln1.6$.

Родитель удаляется. Поворот, цвет и opacity копируются. Это детерминированный симметричный вариант для воспроизводимого курса; исходная реализация 3DGS использует выборку смещений из Gaussian. Сама идея адаптивного изменения плотности входит в [метод 3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).

В срезе начало $\mu=0$, $s=1.4$ даёт центры −0.7 и 0.7, ширины 0.875. MSE сразу после операции может **вырасти**: новое семейство функций не означает автоматически хорошие новые параметры. Поэтому в сравнении отдельно отмечаются момент мутации и последующее обучение.

Порог между клонированием и разделением сравнивается с наибольшей шириной в единицах мира, не с экранным радиусом. Физический масштаб проекта A неизвестен; порог связан с численным масштабом этой реконструкции. Перенос его на другую нормировку требует пересчёта.

## Удаление, сброс и строки Adam

Пятно с opacity ниже порога удаления почти не влияет на изображение, но занимает память и получает вычисления. Здесь удаление основано на пиковой opacity. Это эвристика: много слабых слоёв могут иметь заметный суммарный вклад, а большой след с небольшой вершиной покрывает много пикселей. Перед удалением полезна разница кадров и оценка новых камер. Нулевой градиент также не доказывает бесполезность: пятно могло быть закрыто или не попасть в текущий minibatch.

Сброс ограничивает opacity сверху, например до 0.01. Непрозрачность 0.6 заменяется на 0.01, но 0.003 остаётся прежней. Хранимый logit становится $\ln(0.01/0.99)\approx-4.59512$. Сцена на время просветляется; ранее скрытые слои снова могут получить градиент. Слишком частый сброс не даёт деталям закрепиться. После него обнуляются моменты **только изменённых строк группы opacity**; другие группы сохраняются.

Пусть исходные строки имеют id A, B, C. После удаления B и разделения A порядок становится C, A−, A+. Для центров, масштабов, quaternion, opacity и цвета применяется **одно и то же** отображение строк. Моменты $m,v$ элемента C копируются из старой строки C. У новых A− и A+ моменты равны нулю, а не истории родителя. Неизменившаяся строка не должна случайно получить скорость удалённого соседа.

Счётчик шага Adam общий для тензора. После появления ребёнка на шаге 20 он остаётся 20. На следующем шаге с новым градиентом $g=0.1$ и нулевыми моментами:

```math
\begin{aligned}
m&=0.9\cdot0+0.1\cdot0.1=0.01,\\
v&=0.999\cdot0+0.001\cdot0.1^2=0.00001,\\
\hat m&=\frac{0.01}{1-0.9^{21}},\qquad
\hat v=\frac{0.00001}{1-0.999^{21}}.
\end{aligned}
```

Это не первый Adam-шаг с поправками степени 1. Новые строки не получают отдельный возраст. Такой договор явно записан в checkpoint и проверен продолжением; молча сбросить общий шаг значило бы изменить обновление у всех выживших элементов.

```python
print('New row update factor at global step 21:',(.01/(1-.9**21))/(np.sqrt(.00001/(1-.999**21))+1e-8))
# A genuine 3D fit creates nonzero optimizer state before mutation.
base=manual_scene()
for s in base['splats']:s['color_linear']=[.8,.15,.2] if s['id']=='red' else [.1,.2,.8]
truth=copy.deepcopy(base)
truth['splats'][0]['center'][0]=-.35;truth['splats'][0]['scales']=[.22,.5,.25]
child=copy.deepcopy(truth['splats'][0]);child['id']='right';child['center'][0]=.45
truth['splats'].append(child)
target3d=render(GaussianModel.from_scene(truth)).image.detach()
frame={'id':'synthetic','split':'train','target_linear':target3d}
trainer=StaticTrainer(GaussianModel.from_scene(base),TrainingConfig(train_groups=('centers','log_scales','opacity_logits','color_logits')))
for _ in range(3):trainer.step([frame])
checkpoint=trainer.checkpoint()
split_trainer=StaticTrainer.from_checkpoint(checkpoint)
event=split_trainer.topology(split=[0])
after=split_trainer.checkpoint()
print('Before IDs / after IDs:',checkpoint['ids'],after['ids'])
print('Before center m:',np.array(checkpoint['optimizer']['centers']['exp_avg']))
print('After center m:',np.array(after['optimizer']['centers']['exp_avg']))
print('Global Adam step:',checkpoint['optimizer']['centers']['step'],after['optimizer']['centers']['step'])
assert np.allclose(after['optimizer']['centers']['exp_avg'][0],checkpoint['optimizer']['centers']['exp_avg'][1])
assert np.count_nonzero(np.array(after['optimizer']['centers']['exp_avg'])[1:])==0
without=StaticTrainer.from_checkpoint(checkpoint); histories={}; images={}
for name,branch in [('Прежнее число',without),('Разделение',split_trainer)]:
    values=[]
    for k in range(31):
        image=render(branch.model).image
        values.append(float(image_loss(image,target3d).detach()))
        if k<30:branch.step([frame])
    histories[name]=values;images[name]=render(branch.model).image.detach().numpy()
    print(name,'MSE before / after 30 updates',values[0],values[-1])
fig,axes=plt.subplots(1,3,figsize=(11,3.3))
axes[0].imshow(target3d.numpy());axes[0].set_title('Цель')
axes[1].imshow(images['Разделение']);axes[1].set_title('Разделение + 30 шагов')
for name,values in histories.items():axes[2].plot(values,label=name)
axes[2].set(xlabel='Шаги после разделения веток',ylabel='MSE');axes[2].legend()
plt.tight_layout();plt.show()
```

```text
New row update factor at global step 21: 0.5119970334938136
```

```text
Before IDs / after IDs: ['red', 'blue'] ['blue', 'red.s1', 'red.s2']
Before center m: [[-0.00028191  0.          0.00003416]
 [-0.00009128  0.          0.00000943]]
After center m: [[-0.00009128  0.          0.00000943]
 [ 0.          0.          0.        ]
 [ 0.          0.          0.        ]]
Global Adam step: 3.0 3.0
```

```text
Прежнее число MSE before / after 30 updates 0.0010696556896979952 0.0009770988373326234
```

```text
Разделение MSE before / after 30 updates 0.0013983054253377033 0.00027347895220479734
```

![Рисунок 2](../../assets/learning5/ru/figure-02.png)

## Когда срабатывает автоматическое правило

В полном запуске L07 после заданного числа шагов тренер сначала отмечает слишком прозрачные строки. Среди оставшихся выбирает наблюдавшиеся элементы, у которых средняя длина экранного градиента выше порога. Наибольшая мировая ширина разделяет кандидатов на клоны и разделения. Есть лимит новых элементов за событие и общий лимит количества. Это не позволяет одному плохому кадру бесконтрольно раздувать модель.

После события накопленные статистики очищаются: новые центры и формы должны получить собственные наблюдения. Предыдущая средняя чувствительность не является новым измерением ребёнка. Число шагов, порядок видов, события, параметры и моменты сохраняются вместе; иначе продолжение меняет не только время, но и алгоритм.

В сравнении выше две ветки получили одинаковые 30 обновлений после общего checkpoint. Число операций у них разное, поскольку число пятен разное. Равенство шагов не означает равенство времени. В реальной серии L07 рядом сохраняются время, количество элементов и ошибки train/validation/test. Рост качества обучения при ухудшении новых видов не считается победой плотности.

### Новая проверка состояния

У трёх элементов A, B, C моменты центра равны $m=(0.02,-0.03,0.04)$ и $v=(0.001,0.002,0.003)$. B удалён, A клонирован. Какими станут четыре массива: id, m, v и шаг Adam, если до операции шаг равен 40? Что будет при удалении почти прозрачного C, если позади него белый фон, а его максимальная opacity равна 0.003?

<details>
<summary>Разбор</summary>

Выжившие строки A, C идут первыми, затем новый A-clone. Массивы: id=(A,C,A-clone), $m=(0.02,0.04,0)$, $v=(0.001,0.003,0)$. Общий шаг остаётся 40. Цвет, центр, логарифмы ширин и прочие массивы используют тот же порядок. Перестановка только геометрии оставила бы «чужой» Adam у правильной картинки.

Для одного удаляемого слоя и RGB в 0–1 абсолютная ошибка каждого канала не больше $T\alpha\leq0.003$. Но несколько удалений накапливаются; у ста таких совпадающих слоёв суммарная opacity $1-0.997^{100}\approx0.2595$, а не 0.003. Проверка должна относиться к целому кадру после всей операции.

</details>

Дальше [L06](learning-06.md) уменьшает цену обработки каждого элемента. Там тоже придётся следить не только за картинкой, но и за обратным проходом.

```python
print('Combined opacity of 100 weak layers:',1-.997**100)
reset=StaticTrainer.from_checkpoint(checkpoint)
old=reset.checkpoint();event=reset.reset_opacity(.1);new=reset.checkpoint()
print('Reset event:',event)
assert old['raw_parameters']['centers']==new['raw_parameters']['centers']
assert old['optimizer']['centers']==new['optimizer']['centers']
print('Only opacity values and changed opacity moments were reset.')
```

```text
Combined opacity of 100 weak layers: 0.2595157404602174
Reset event: {'kind': 'opacity_reset', 'step': 3, 'maximum': 0.1, 'rows': [0, 1], 'moments': 'reset only changed rows'}
Only opacity values and changed opacity moments were reset.
```
