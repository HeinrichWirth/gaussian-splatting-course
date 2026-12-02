[Jupyter-ноутбук](../../notebooks/ru/estimation-01.ipynb)


# M01. Насколько камера промахнулась

```python
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

np.set_printoptions(precision=6, suppress=True)
LANGUAGE = 'ru'
def text(ru, en):
    return ru if LANGUAGE == 'ru' else en

```

Четыре угла мишени уже найдены на снимке. Расчёт камеры тоже дал четыре пикселя, но они немного сдвинуты. На наложении видны короткие стрелки. Каждая соединяет измеренный угол с предсказанным. Теперь нужно превратить эту картинку в числа, по которым можно сравнить две настройки камеры.

Здесь наблюдения искусственные: координаты специально заданы целыми числами, чтобы весь расчёт помещался на бумаге. Настоящий детектор добавит неточность, а иногда перепутает угол. Маленькая ошибка расчёта и ошибочное соответствие — разные причины одной длинной стрелки.

## Четыре стрелки

Координата $u$ растёт вправо, $v$ — вниз, обе измеряются в пикселях. Таблица хранит **измерение**, **прогноз** и их разность. Индекс $i$ — номер точки, а не координата. В математическом тексте номера начинаются с 1; в Python тот же первый элемент имеет индекс 0.

| Точка | Измерено $(u_i,v_i)$ | Предсказано $(\hat u_i,\hat v_i)$ | Прогноз минус измерение |
|---|---|---|---|
| 1 | $(100,80)$ | $(103,84)$ | $(3,4)$ |
| 2 | $(200,80)$ | $(198,81)$ | $(-2,1)$ |
| 3 | $(100,180)$ | $(100,177)$ | $(0,-3)$ |
| 4 | $(200,180)$ | $(201,182)$ | $(1,2)$ |

Крышка над буквой обозначает предсказание. Например, $\hat u_1-u_1=103-100=3$: прогноз находится правее наблюдения на три пикселя. Отрицательное вертикальное отклонение третьей точки означает сдвиг вверх. В этой серии во всех формулах используется один знак: **прогноз минус измерение**.

```math
\mathbf r_i=
\begin{bmatrix}\hat u_i-u_i\\\hat v_i-v_i\end{bmatrix}
=\begin{bmatrix}r_{u,i}\\r_{v,i}\end{bmatrix}.
```

Это вектор остатка. У него два компонента в пикселях. На рисунке общий сдвиг прогноза меняет направление стрелок, а ошибка одного наблюдения меняет только одну стрелку. Для четвёртого наблюдения добавка к $v$ считается ошибкой измерения; её положительный знак уменьшает остаток прогноза.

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
Остатки, px: [[ 3.  4.]
 [-2.  1.]
 [ 0. -3.]
 [ 1.  2.]]
```

![Рисунок 1](../../assets/estimation1/ru/figure-01.png)

## Одна стрелка и одно расстояние

У первой точки горизонтальное отклонение 3, вертикальное 4. Длина стрелки получается из прямоугольного треугольника: $3^2+4^2=9+16=25$, затем $\sqrt{25}=5$ пикселей. Квадратные пиксели под корнем снова становятся пикселями.

```math
d_i=\|\mathbf r_i\|=\sqrt{r_{u,i}^2+r_{v,i}^2}.
```

Двойные черты означают длину вектора, разобранную в G01. Для остальных точек длины равны $\sqrt5\approx2.236$, $3$ и $\sqrt5\approx2.236$ пикселя. Это не четыре независимые ошибки по каждой оси, а четыре расстояния в плоскости.

Если просто усреднить **знаковые** компоненты, получится $(3-2+0+1)/4=0.5$ по горизонтали и $(4+1-3+2)/4=1$ по вертикали. Такие числа помогают заметить общий сдвиг, но не измеряют весь промах: противоположные стрелки взаимно сокращаются.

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
Длины стрелок: [5.       2.236068 3.       2.236068]
Средний вектор: [0.5 1. ]
Противоположные стрелки: [0. 0.]
Но их длины: [5. 5.]
```

## Где деление на четыре, а где на восемь

Сумма квадратов всех компонентов равна

```math
\begin{aligned}
S&=3^2+4^2+(-2)^2+1^2+0^2+(-3)^2+1^2+2^2,\\
S&=9+16+4+1+0+9+1+4=44\text{ px}^2.
\end{aligned}
```

Большая буква $S$ здесь хранит сумму. Четыре точки дают восемь компонентов. Поэтому **средний квадрат на компонент**, MSE, равен $44/8=5.5$ px². Квадратный корень из него — $\sqrt{5.5}\approx2.3452$ px.

В калибровке часто сообщают другое число: **корень из среднего квадрата расстояния на точку**. Сумма та же, но делитель — число точек: $\sqrt{44/4}=\sqrt{11}\approx3.3166$ px. В этом курсе это число называется **point RMS**. Оно в $\sqrt2$ раза больше компонентного RMSE для двух координат. Название «RMS» без определения делителя недостаточно для сравнения двух программ.

```math
\begin{aligned}
L_{\mathrm{MSE}}&=\frac{1}{2N}\sum_{i=1}^N(r_{u,i}^2+r_{v,i}^2),\\
E_{\mathrm{point}}&=\sqrt{\frac{1}{N}\sum_{i=1}^N d_i^2}.
\end{aligned}
```

$N$ — положительное целое число точек. Знак $\sum$ означает сложение выражения для индексов от 1 до $N$ включительно. При $N=4$ это ровно восемь квадратов выше. Пустой набор не даёт определённой средней ошибки.

Для **среднего абсолютного отклонения на компонент**, MAE, каждый знак сначала убирается модулем: $3+4+2+1+0+3+1+2=16$, затем $16/8=2$ px. Это ещё не средняя длина стрелки: последняя равна $(5+\sqrt5+3+\sqrt5)/4\approx3.1180$ px. Модуль и длина вектора — разные операции.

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

## Длинная стрелка может потянуть весь подбор

Теперь у четвёртой точки измеренный $v$ ошибочно увеличен на 40. Вместо остатка $182-180=2$ получается $182-220=-38$ px. Его квадрат — $1444$ вместо $4$ px². Одна ошибка сопоставления перевесила остальные точки. Квадратичная функция гладкая и удобная для подбора, но сильно наказывает большие остатки.

Более мягкий пример — функция Хьюбера. Для одного компонента $r$ и положительного порога $\delta$ она совпадает с половиной квадрата вблизи нуля, а дальше растёт линейно:

```math
\rho(r)=\begin{cases}
r^2/2,&|r|\le\delta,\\
\delta(|r|-\delta/2),&|r|>\delta.
\end{cases}
```

Порог здесь $\delta=3$ px. Для остатка 2 получается $2^2/2=2$ px²; для 10 — $3(10-1.5)=25.5$ px² вместо $10^2/2=50$. При границе 3 обе ветви дают $4.5$, поэтому скачка значения нет. Половина введена явно: это отдельный критерий, а не прежняя MSE с незаметно потерянным множителем.

Мягкая функция не превращает ложное соответствие в верное. Карта остатков остаётся нужна. Согласованные радиальные стрелки могут означать неверную дисторсию; общий сдвиг — ошибку главной точки; один странный угол — проблему измерения. Каждая гипотеза проверяется новым расчётом и изображением, а не одним числом RMS.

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

![Рисунок 2](../../assets/estimation1/ru/figure-02.png)

## Хорошая подгонка ещё не проверка камеры

При достаточном числе параметров можно почти точно провести прогноз через обучающие углы. Это не гарантирует правильных пикселей на другом снимке. До подгонки изображения делятся на три части:

- **Подгонка:** эти измерения меняют параметры.
- **Выбор:** отдельные виды помогают выбрать модель дисторсии, порог и момент остановки.
- **Итоговая оценка:** ещё отдельные виды проверяются после выбора. Их результат не используется для нового подбора настроек.

Случайное деление углов одного снимка не заменяет разделение видов: соседние углы делят одну позу и многие ошибки детектора. Если положение новой мишени неизвестно, его тоже придётся оценивать. В калибровочном опыте R03 часть точек нового снимка задаст только позу, а другие точки проверят её прогноз при **замороженных** внутренних параметрах и дисторсии. Этот дополнительный расход измерений будет указан отдельно.

Порог в пикселях зависит от масштаба изображения и точности измерения. Один пиксель после уменьшения вдвое соответствует двум исходным. Хорошая ошибка внутри центра кадра ещё ничего не говорит о краях, если там нет измерений.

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

## Другой набор стрелок

У трёх точек остатки $(1,0)$, $(-1,0)$ и $(0,2)$ px. Средний горизонтальный остаток нулевой. Означает ли это точную камеру? Какими будут компонентная MSE и point RMS? После уменьшения кадра вдвое эти значения меняются одинаково или по-разному?

<details>
<summary>Разбор</summary>

Нулевой горизонтальный средний остаток получился из $1+(-1)+0=0$. Две стрелки сократились, но не исчезли. Сумма квадратов $1+1+4=6$ px². Компонентов шесть, поэтому MSE равна $6/6=1$ px². Точек три, поэтому point RMS равен $\sqrt{6/3}=\sqrt2\approx1.4142$ px. После уменьшения координат вдвое квадраты уменьшаются вчетверо: MSE станет $0.25$ px². RMS уменьшится вдвое до $0.7071$ px. Ошибка камеры в сцене от изменения размера файла сама по себе не исправилась.

</details>

В следующем опыте остатки будут менять неизвестные параметры. Прежде чем это произойдёт, у стрелки уже есть определённый знак, у среднего — явный делитель, а у итоговой проверки — отдельные наблюдения.
