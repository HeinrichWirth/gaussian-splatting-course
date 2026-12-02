[Jupyter-ноутбук](../../notebooks/ru/estimation-03.ipynb)


# M03. Как ошибка возвращается к камере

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

Пиксель получился не одним действием. Сначала координаты разделились на глубину, затем умножились на фокус, затем к ним прибавилась главная точка. Менять каждое число и заново выполнять весь расчёт можно, но у каждой маленькой операции уже есть свой наклон. Их можно соединить в обратном порядке.

## Одна точка проходит через камеру

Точка уже записана в системе камеры: $X=0.2$, $Y=0.1$, $Z=2$ м. Оси направлены вправо, вниз и вперёд. Положительная глубина обязательна для этого опыта. Поворот и перенос уже разобраны в G03; здесь они закреплены, чтобы не скрыть путь производной внутри большой цепочки.

Фокусы $f_x=f_y=800$ px, главная точка $(c_x,c_y)=(320,240)$ px. Дисторсия нулевая. Измеренный пиксель $(u_o,v_o)=(398,282)$ px. Нижний индекс $o$ означает observation, наблюдение. Прогноз — $(u,v)$.

| Операция | Подстановка | Результат |
|---|---|---|
| Нормированная горизонталь $a=X/Z$ | $0.2/2$ | $0.1$, без единицы |
| Масштаб $b=f_x a$ | $800\cdot0.1$ | $80$ px |
| Пиксель $u=b+c_x$ | $80+320$ | $400$ px |
| Горизонтальный остаток $r_u=u-u_o$ | $400-398$ | $2$ px |
| Нормированная вертикаль $d=Y/Z$ | $0.1/2$ | $0.05$, без единицы |
| Пиксель $v=f_y d+c_y$ | $800\cdot0.05+240$ | $280$ px |
| Вертикальный остаток $r_v=v-v_o$ | $280-282$ | $-2$ px |

Сейчас удобно взять **половину суммы квадратов** двух остатков:

```math
L=\frac12(r_u^2+r_v^2)=\frac12(4+4)=4\text{ px}^2.
```

Это не переименование point RMS и не прежняя MSE по пяти меткам. Множитель выбран явно, чтобы производная половины квадрата была самим остатком. Смена положительного постоянного множителя не меняет место минимума, но меняет численный размер градиента и подходящего шага.

```python
# Parameter order: X, Y, Z in meters; fx, fy, cx, cy in pixels.
theta=np.array([.2,.1,2.,800.,800.,320.,240.])
observation=np.array([398.,282.])
def projection(parameters):
    X,Y,Z,fx,fy,cx,cy=np.asarray(parameters,dtype=float)
    if not np.isfinite(parameters).all() or Z<=0 or fx<=0 or fy<=0:
        raise ValueError('finite parameters, positive depth and positive focal lengths are required')
    return np.array([fx*X/Z+cx,fy*Y/Z+cy])
def point_loss(parameters):
    residual=projection(parameters)-observation
    return .5*float(residual@residual)
def point_jacobian(parameters):
    X,Y,Z,fx,fy,cx,cy=np.asarray(parameters,dtype=float)
    return np.array([[fx/Z,0.,-fx*X/Z**2,X/Z,0.,1.,0.],
                     [0.,fy/Z,-fy*Y/Z**2,0.,Y/Z,0.,1.]])

uv=projection(theta);residual=uv-observation
fig,ax=plt.subplots(figsize=(6,4))
ax.scatter(*observation,label=text('измерено','observed'),color='#5470c6')
ax.scatter(*uv,label=text('прогноз','prediction'),color='#dd9955')
ax.quiver(*observation,*residual,angles='xy',scale_units='xy',scale=1,color='#dd9955',width=.008)
ax.set(xlim=(394,404),ylim=(286,276),xlabel='u, px',ylabel='v, px')
ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend();fig.tight_layout()
display(fig);plt.close(fig)
print('prediction:',uv,'residual:',residual,'loss:',point_loss(theta))
print('Jacobian rows u,v; columns X,Y,Z,fx,fy,cx,cy:\n',point_jacobian(theta))
print('loss gradient:',point_jacobian(theta).T@residual)
```

![Рисунок 1](../../assets/estimation3/ru/figure-01.png)

```text
prediction: [400. 280.] residual: [ 2. -2.] loss: 4.0
Jacobian rows u,v; columns X,Y,Z,fx,fy,cx,cy:
 [[400.     0.   -40.     0.1    0.     1.     0.  ]
 [  0.   400.   -20.     0.     0.05   0.     1.  ]]
loss gradient: [ 800.  -800.   -40.     0.2   -0.1    2.    -2. ]
```

## У деления тоже есть два входа

Если в $a=X/Z$ меняется только $X$, добавка $h$ даёт $a+h/Z$. Поэтому $\partial a/\partial X=1/Z$. При $Z=2$ это $0.5$ на метр: изменение $X$ на $0.001$ м изменит $a$ на $0.0005$.

Изменение знаменателя действует иначе. Разность дробей с общим числителем разворачивается без готового правила производной:

```math
\begin{aligned}
\frac{X/(Z+h)-X/Z}{h}
&=\frac{XZ-X(Z+h)}{hZ(Z+h)},\\
&=\frac{-Xh}{hZ(Z+h)}=-\frac{X}{Z(Z+h)}.
\end{aligned}
```

При $h\to0$ получается $\partial a/\partial Z=-X/Z^2$. Стрелка в записи предела означает приближение к нулю; в вычислении конечной разности $h$ не делается равным нулю. Для нашей точки $-0.2/2^2=-0.05$ на метр. Большая глубина уменьшает положительную нормированную координату.

У умножения $b=f_xa$ частные наклоны равны $\partial b/\partial a=f_x$ и $\partial b/\partial f_x=a$: при изменении одного множителя второй просто масштабирует добавку. У суммы $u=b+c_x$ оба наклона равны 1. Вычитание фиксированного наблюдения тоже имеет наклон 1.

Для половины квадрата маленькое изменение остатка даёт

```math
\frac{(r+h)^2/2-r^2/2}{h}=r+h/2\longrightarrow r.
```

Все операции получили местный наклон. Теперь их нужно соединить.

```python
X,Y,Z,fx,fy,cx,cy=theta
for h in [.1,.01,.001]:
    difference=((X/(Z+h))-(X/Z))/h
    print('h:',h,'depth difference quotient:',difference,'limit:',-X/Z**2)
print('local slopes:',{'da/dX':1/Z,'da/dZ':-X/Z**2,'db/da':fx,'db/dfx':X/Z})
```

```text
h: 0.1 depth difference quotient: -0.04761904761904773 limit: -0.05
h: 0.01 depth difference quotient: -0.04975124378109319 limit: -0.05
h: 0.001 depth difference quotient: -0.049975012493749804 limit: -0.05
local slopes: {'da/dX': np.float64(0.5), 'da/dZ': np.float64(-0.05), 'db/da': np.float64(800.0), 'db/dfx': np.float64(0.1)}
```

## Наклоны по пути перемножаются, по ветвям складываются

Малое изменение $X$ сначала умножается на $1/Z=0.5$, затем на $f_x=800$, затем на 1 у сложения. Поэтому пиксель меняется примерно на $400\Delta X$. Это правило цепочки: последовательные коэффициенты изменения перемножаются.

Обратный проход начинается у ошибки. Обозначение $g_a=\partial L/\partial a$ читается как «чувствительность всей ошибки к промежуточному числу $a$». Горизонтальная ветвь даёт:

| Возврат | Числа | Значение |
|---|---|---|
| От квадрата к остатку | $g_{r_u}=r_u$ | $2$ |
| К пикселю и масштабу | $g_u=g_b=2\cdot1$ | $2$ |
| К нормированной координате | $g_a=g_bf_x=2\cdot800$ | $1600$ |
| К $X$ | $g_X=g_a/Z=1600/2$ | $800$ px²/m |
| К глубине по этой ветви | $g_Z^{(u)}=g_a(-X/Z^2)=1600(-0.05)$ | $-80$ px²/m |
| К фокусу | $g_{f_x}=g_ba=2\cdot0.1$ | $0.2$ px |
| К главной точке | $g_{c_x}=g_u$ | $2$ px |

Вертикальная ветвь начинается с $r_v=-2$. Через $800$ и $1/2$ она даёт $g_Y=-800$. Через $-Y/Z^2=-0.025$ — вклад в глубину $(-2)800(-0.025)=40$. Одна глубина используется **дважды**, поэтому её два вклада складываются: $g_Z=-80+40=-40$ px²/m. Вертикальные параметры получают $g_{f_y}=(-2)0.05=-0.1$ и $g_{c_y}=-2$ px.

Сложение вкладов не означает усреднение: ошибка уже определена выше. Если параметр используется десять раз, обратный проход складывает десять его путей, с теми множителями, которые заданы самой функцией ошибки.

```python
a,b=X/Z,fx*X/Z
d=Y/Z
ru,rv=projection(theta)-observation
ga,gd=ru*fx,rv*fy
manual=np.array([ga/Z,gd/Z,ga*(-X/Z**2)+gd*(-Y/Z**2),
                 ru*a,rv*d,ru,rv])
print('depth contributions:',ga*(-X/Z**2),gd*(-Y/Z**2))
print('manual reverse:',manual)
assert np.allclose(manual,[800,-800,-40,.2,-.1,2,-2])
```

```text
depth contributions: -80.0 40.0
manual reverse: [ 800.  -800.   -40.     0.2   -0.1    2.    -2. ]
```

## Якобиан — таблица, а не ещё одна камера

Соберём чувствительности **пикселя** к каждому входу. Порядок параметров $\boldsymbol\theta=(X,Y,Z,f_x,f_y,c_x,c_y)$. Первые три в метрах, последние четыре в пикселях. Буква $\theta$ («тета») здесь обозначает список параметров, а не угол поворота.

В таблице две строки по выходам $u,v$ и семь столбцов по входам. В строке $u$:

```math
J_u=\begin{bmatrix}f_x/Z&0&-f_xX/Z^2&X/Z&0&1&0\end{bmatrix}.
```

В строке $v$:

```math
J_v=\begin{bmatrix}0&f_y/Z&-f_yY/Z^2&0&Y/Z&0&1\end{bmatrix}.
```

Эта таблица называется якобианом $J$. Элемент $J_{ij}$ равен производной выхода $i$ по входу $j$. Нули означают отсутствие прямой зависимости в этой модели. Три первых столбца имеют единицы px/m, остальные — px/px. Смешанные единицы не исчезают от записи в одной матрице.

При малом шаге $\Delta\boldsymbol\theta$ умножение матрицы на вектор даёт приближение $\Delta\mathbf p\approx J\Delta\boldsymbol\theta$. Например, только $\Delta Z=0.01$ м предсказывает $(\Delta u,\Delta v)\approx(-40,-20)0.01=(-0.4,-0.2)$ px. Точный новый пиксель равен примерно $(399.6020,279.8010)$. Разница с линейным прогнозом мала, но ненулевая: деление на глубину искривляет функцию.

Градиент ошибки собирается из той же таблицы:

```math
\nabla_{\boldsymbol\theta} L=J^\mathsf T\mathbf r.
```

Транспонирование меняет строки и столбцы. Получается произведение матрицы $7\times2$ на вектор $2\times1$, то есть семь чисел. Компонент глубины — знакомое $(-40)\cdot2+(-20)(-2)=-40$. У остатка тот же якобиан, что у прогноза, поскольку наблюдение закреплено.

```python
J=point_jacobian(theta)
delta=np.zeros(7);delta[2]=.01
print('linear pixel change:',J@delta)
print('exact pixel change:',projection(theta+delta)-projection(theta))
step_sizes=np.array([1e-6,1e-6,1e-6,1e-3,1e-3,1e-3,1e-3])
numerical_J=np.zeros((2,7));numerical_gradient=np.zeros(7)
for k,h in enumerate(step_sizes):
    delta=np.zeros(7);delta[k]=h
    numerical_J[:,k]=(projection(theta+delta)-projection(theta-delta))/(2*h)
    numerical_gradient[k]=(point_loss(theta+delta)-point_loss(theta-delta))/(2*h)
print('analytic Jacobian:\n',J)
print('numerical Jacobian:\n',numerical_J)
print('gradient maximum disagreement:',np.max(np.abs(numerical_gradient-manual)))
assert np.allclose(J,numerical_J,atol=1e-6)
assert np.allclose(manual,numerical_gradient,atol=1e-6)
```

```text
linear pixel change: [-0.4 -0.2]
exact pixel change: [-0.39801  -0.199005]
analytic Jacobian:
 [[400.     0.   -40.     0.1    0.     1.     0.  ]
 [  0.   400.   -20.     0.     0.05   0.     1.  ]]
numerical Jacobian:
 [[400.     0.   -40.     0.1    0.     1.     0.  ]
 [  0.   400.   -20.     0.     0.05   0.     1.  ]]
gradient maximum disagreement: 2.633521489769919e-08
```

## Тот же обратный проход в PyTorch

Тензор — массив чисел, у которого PyTorch может записывать историю операций. `requires_grad=True` включает эту запись для изменяемого входа. Прямой расчёт по-прежнему делит, умножает и складывает. `backward()` проходит по записанным связям в обратную сторону и складывает вклады общих входов, как две ветви глубины выше. Это автоматическое дифференцирование, а не перебор маленьких возмущений.

В коде `float64` хранит числа с двойной точностью, чтобы численная сверка не потерялась в округлении. `torch.stack` соединяет два вычисленных пикселя, сохраняя их связи с параметрами. Вызов `.item()` полезен для печати отдельного числа, но перенос такого числа обратно в новый тензор уже не восстанавливает прежнюю связь.

После `backward()` поле `parameters.grad` содержит семь производных. Они **накапливаются**: второй обратный проход без очистки прибавит ещё один набор. `parameters.grad=None` убирает прошлое накопление. Обновление самих параметров относится к алгоритму подбора и обычно выполняется вне записи градиента; автодифференцирование само по себе ничего не оптимизирует.

```python
import torch
parameters=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
target=torch.tensor(observation,dtype=torch.float64)
def torch_projection(p):
    X,Y,Z,fx,fy,cx,cy=p.unbind()
    return torch.stack((fx*X/Z+cx,fy*Y/Z+cy))
def torch_loss(p):
    return .5*((torch_projection(p)-target)**2).sum()
torch_loss(parameters).backward()
print('PyTorch gradient:',parameters.grad.detach().numpy())
assert np.allclose(parameters.grad.detach().numpy(),manual)
torch_loss(parameters).backward()
print('without clearing:',parameters.grad.detach().numpy())
assert np.allclose(parameters.grad.detach().numpy(),2*manual)
parameters.grad=None
torch_loss(parameters).backward()
torch_J=torch.autograd.functional.jacobian(torch_projection,parameters)
assert np.allclose(torch_J.detach().numpy(),J)
print('gradcheck:',torch.autograd.gradcheck(torch_loss,(parameters,),eps=1e-6,atol=1e-5,rtol=1e-4))
```

```text
PyTorch gradient: [ 800.  -800.   -40.     0.2   -0.1    2.    -2. ]
without clearing: [ 1600.  -1600.    -80.      0.4    -0.2     4.     -4. ]
```

```text
gradcheck: True
```

## Производная не исправляет неверную геометрию

При $Z\to0$ отношения $1/Z$ и $1/Z^2$ растут. На графике чувствительность становится огромной, а допустимый линейный шаг — маленьким. Точка за камерой не превращается в рабочее наблюдение из-за того, что компьютер сумел разделить отрицательные числа. В этом опыте такие глубины отклоняются до расчёта.

Обрезка координаты по границе изображения тоже меняет задачу. Если сначала прижать прогноз к краю, его производная за краем станет нулевой: большой промах будет скрыт от подбора. Отбор видимых точек, интерполяция изображения, округление индекса и потеря соответствия требуют своих правил. Здесь проверен гладкий путь от допустимой точки к непрерывной координате пикселя.

Численная проверка полезна на **изменённом** примере, а не только в одном удачном положении. Она сравнивает независимый способ расчёта наклона. Совпадение трёх методов подтверждает производную заданной модели, но не правильность самой модели для реальной камеры.

```python
changed=np.array([-.3,.15,1.2,650.,700.,300.,220.])
changed_J=point_jacobian(changed)
numerical=np.empty_like(changed_J)
for k,h in enumerate(step_sizes):
    d=np.zeros(7);d[k]=h
    numerical[:,k]=(projection(changed+d)-projection(changed-d))/(2*h)
print('changed pixel:',projection(changed))
print('changed Jacobian maximum difference:',np.max(np.abs(changed_J-numerical)))
assert np.allclose(changed_J,numerical,atol=1e-6)
for Z in [2.,.2,.02]:
    p=theta.copy();p[2]=Z
    print('Z:',Z,'du/dX:',point_jacobian(p)[0,0],'du/dZ:',point_jacobian(p)[0,2])
```

```text
changed pixel: [137.5 307.5]
changed Jacobian maximum difference: 1.7545744412927888e-08
Z: 2.0 du/dX: 400.0 du/dZ: -40.0
Z: 0.2 du/dX: 4000.0 du/dZ: -3999.999999999999
Z: 0.02 du/dX: 40000.0 du/dZ: -400000.0
```

## Если точка вдвое дальше

При прежних $X=0.2$, $Y=0.1$ и фокусах 800 глубина стала 4 м. Какими будут $\partial u/\partial X$ и $\partial u/\partial Z$? Одинаково ли они уменьшатся? Что произойдёт со всей проекцией, если одновременно удвоить $X,Y,Z$?

<details>
<summary>Разбор</summary>

Первая производная равна $800/4=200$ px/m вместо 400: она уменьшилась вдвое. Вторая равна $-800\cdot0.2/4^2=-160/16=-10$ px/m вместо $-40$: она уменьшилась вчетверо, потому что глубина находится в квадрате. Одновременное удвоение всех трёх координат сохраняет $X/Z$ и $Y/Z$, поэтому пиксель не меняется. Это знакомая свобода масштаба, а не сбой производной. В направлении шага $(X,Y,Z)$ три геометрических столбца якобиана дают нулевой суммарный вклад.

</details>

У таблицы чувствительности теперь есть числовой смысл. В M04 она станет матрицей системы: маленькое изменение нескольких параметров должно объяснить несколько наблюдаемых остатков одновременно.

[PyTorch: autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) описывает запись графа и накопление градиентов. [Проверка производных](https://docs.pytorch.org/docs/stable/notes/gradcheck.html) сопоставляет аналитический обратный проход с конечными разностями.
