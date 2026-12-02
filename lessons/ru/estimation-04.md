[Jupyter-ноутбук](../../notebooks/ru/estimation-04.ipynb)


# M04. Несколько измерений, одно решение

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

У одной ошибки есть направление. У нескольких ошибок направления могут расходиться: поправка, полезная для одного угла, ухудшает другой. Теперь задача состоит в том, чтобы найти общие параметры камеры, которые объясняют все наблюдения сразу.

Сначала хватит двух чисел. Пусть горизонтальная координата описывается прямой $\hat u=aq+c$. Здесь $q$ — известное безразмерное положение метки, $a$ — масштаб в пикселях, $c$ — сдвиг в пикселях. Это та же форма, что у $u=f_x(X/Z)+c_x$, только числа пока маленькие.

## Две строки можно решить руками

Метка при $q=-1$ находится в пикселе 2, при $q=1$ — в пикселе 5:

```math
\begin{aligned}
-a+c&=2,\\
a+c&=5.
\end{aligned}
```

Сложение строк уничтожает $a$: $(-a+a)+(c+c)=2+5$, поэтому $2c=7$ и $c=3.5$. Подстановка во вторую строку даёт $a+3.5=5$, откуда $a=1.5$. Это **исключение неизвестной**: две записи о тех же параметрах превращаются в одну запись об одном параметре.

Но центральная метка при $q=0$ измерена как 3. Полученная прямая предсказывает 3.5. Три наблюдения не согласуются точно, а неизвестных по-прежнему два. Простое добавление ещё одного уравнения не гарантирует точного решения.

```python
q = np.array([-1., 0., 1.])
b = np.array([2., 3., 5.])
def line_experiment(middle=3., repeated=False):
    positions = np.ones(3) if repeated else q
    observations = np.array([2., middle, 5.])
    A = np.column_stack([positions, np.ones(3)])
    theta, _, rank, singular = np.linalg.lstsq(A, observations, rcond=None)
    predictions = A @ theta
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.linspace(-1.2, 1.3, 100)
    ax.plot(grid, theta[0]*grid+theta[1], label=text('Общая прямая', 'Shared line'))
    ax.scatter(positions, observations, marker='x', s=90, label=text('Наблюдения', 'Observations'))
    ax.scatter(positions, predictions, label=text('Прогноз', 'Prediction'))
    for x, y, yhat in zip(positions, observations, predictions):
        ax.plot([x, x], [y, yhat], color='tab:red')
    ax.set(xlabel='q', ylabel='u [px]', ylim=(0, 7))
    ax.grid(alpha=.2); ax.legend(); display(fig); plt.close(fig)
    print('a, c:', theta, '\nr:', predictions-observations)
    print(text('Ранг и сингулярные значения:', 'Rank and singular values:'), rank, singular)
    return theta
line_experiment()
```

![Рисунок 1](../../assets/estimation4/ru/figure-01.png)

```text
a, c: [1.5      3.333333]
r: [-0.166667  0.333333 -0.166667]
Ранг и сингулярные значения: 2 [1.732051 1.414214]
```

```text
array([1.5     , 3.333333])
```

## Компромисс тоже выводится из чисел

Остаток каждой строки $r_i=aq_i+c-b_i$, где $b_i$ — наблюдаемый пиксель. Минимизируется сумма квадратов $E=r_1^2+r_2^2+r_3^2$ в px². Деление на 3 изменило бы значение функции, но не положение её минимума.

Для масштаба производная равна $2\sum q_i r_i$, для сдвига — $2\sum r_i$. В минимуме обе равны нулю. Подстановка трёх строк сохраняет все операции:

```math
\begin{aligned}
0&=(-1)(-a+c-2)+0(c-3)+1(a+c-5)\\
 &=a-c+2+a+c-5=2a-3,\\
0&=(-a+c-2)+(c-3)+(a+c-5)\\
 &=3c-10.
\end{aligned}
```

Отсюда $a=3/2=1.5$, $c=10/3$. Прогноз равен $(11/6,10/3,29/6)$, остатки — $(-1/6,1/3,-1/6)$. Сумма квадратов:

```math
E=\frac{1}{36}+\frac{1}{9}+\frac{1}{36}=\frac{6}{36}=\frac16\approx0.166667\ \mathrm{px}^2.
```

У прямой по двум крайним точкам было $E=0^2+0.5^2+0^2=0.25$. Теперь центральный промах уменьшился, а крайние слегка выросли. Их суммарный квадрат стал меньше. **Метод наименьших квадратов** означает именно этот компромисс, а не прохождение через каждую точку.

В матричной записи каждая строка хранит коэффициенты перед неизвестными:

```math
A=\begin{bmatrix}-1&1\\0&1\\1&1\end{bmatrix},\quad
\theta=\begin{bmatrix}a\\c\end{bmatrix},\quad
b=\begin{bmatrix}2\\3\\5\end{bmatrix},\quad r=A\theta-b.
```

$A$ имеет размер $3\times2$: три наблюдения, два параметра. Умножение строки $[-1,1]$ на столбец $[a,c]^T$ означает $-1\cdot a+1\cdot c$. Буква $T$ меняет строки со столбцами. Две суммы производных можно собрать в систему $A^T(A\theta-b)=0$:

```math
\begin{aligned}
A^T A&=\begin{bmatrix}(-1)^2+0^2+1^2&-1+0+1\\-1+0+1&1+1+1\end{bmatrix}
=\begin{bmatrix}2&0\\0&3\end{bmatrix},\\
A^T b&=\begin{bmatrix}-1\cdot2+0\cdot3+1\cdot5\\2+3+5\end{bmatrix}
=\begin{bmatrix}3\\10\end{bmatrix}.
\end{aligned}
```

Поэтому система $A^T A\theta=A^T b$ снова даёт $2a=3$ и $3c=10$. Это **нормальные уравнения**. Они удобны для ручного вывода, но вычислять обратную матрицу ради решения не требуется. В коде `lstsq` работает с исходной $A$ и лучше переносит плохую обусловленность.

```python
A = np.column_stack([q, np.ones(3)])
theta = np.array([1.5, 10/3])
r = A @ theta - b
print('A.T @ A =', A.T @ A)
print('A.T @ b =', A.T @ b)
print('a, c =', theta, 'r =', r, 'SSE =', r @ r)
assert np.allclose(A.T @ r, 0)
assert np.allclose(theta, np.linalg.lstsq(A, b, rcond=None)[0])
# A shifted image changes the offset but leaves the slope and residuals alone.
shifted = np.linalg.lstsq(A, b-1, rcond=None)[0]
print(text('После сдвига измерений на −1 px:', 'After shifting observations by −1 px:'), shifted)
assert np.allclose(shifted, [1.5, 7/3])
```

```text
A.T @ A = [[2. 0.]
 [0. 3.]]
A.T @ b = [ 3. 10.]
a, c = [1.5      3.333333] r = [-0.166667  0.333333 -0.166667] SSE = 0.16666666666666652
После сдвига измерений на −1 px: [1.5      2.333333]
```

## Сто одинаковых строк не заменят второе направление

При $q=1$ во всех наблюдениях каждая строка сообщает лишь $a+c\approx b_i$. Пары $(a,c)=(1,2)$ и $(2,1)$ дают одинаковый прогноз 3. Изменение $(\Delta a,\Delta c)=(t,-t)$ вообще не сдвигает прогноз, каким бы ни было число повторов. Это **нулевое направление** системы.

Число независимых направлений называется **рангом**. У прежней $A$ он равен 2. У повторяющейся строки $[1,1]$ он равен 1. Повторные измерения помогают усреднять независимый шум, но не создают недостающую геометрию. `lstsq` возвращает одно решение с минимальной длиной: при среднем наблюдении 3 это $(1.5,1.5)$. Это выбор вычислительного метода, а не доказательство, что реальные параметры равны именно этим числам.

Почти одинаковые строки уже дают уникальное решение, но оно хрупкое. В системе

```math
\begin{aligned}
a+c&=3,\\
a+(1+\varepsilon)c&=3+\varepsilon\cdot2+\delta
\end{aligned}
```

вычитание первой строки из второй даёт $\varepsilon c=2\varepsilon+\delta$, то есть $c=2+\delta/\varepsilon$. При $\varepsilon=0.001$ ошибка наблюдения $\delta=0.01$ превращает правильное $c=2$ в $c=12$. Тогда $a=3-12=-9$. Маленькое изменение входа вызвало большое изменение ответа. Это **плохая обусловленность**; малый остаток сам по себе её не обнаруживает.

```python
repeated_A = np.ones((3, 2))
repeated_b = np.array([2.9, 3., 3.1])
answer, _, rank, singular = np.linalg.lstsq(repeated_A, repeated_b, rcond=None)
print(text('Повторные измерения:', 'Repeated measurements:'), answer, 'rank =', rank)
print('A @ [1, 2] =', repeated_A @ [1, 2])
print('A @ [2, 1] =', repeated_A @ [2, 1])
eps, delta = .001, .01
near_A = np.array([[1., 1.], [1., 1+eps]])
clean_b = near_A @ np.array([1., 2.])
noisy_b = clean_b + [0., delta]
print(text('Без шума / с шумом:', 'Clean / noisy:'), np.linalg.solve(near_A, clean_b), np.linalg.solve(near_A, noisy_b))
fig, ax = plt.subplots(figsize=(7, 4))
c_values = np.linspace(-2, 14, 300)
ax.plot(c_values, 3-c_values, label='a+c=3')
ax.plot(c_values, noisy_b[1]-(1+eps)*c_values, '--', label='a+1.001c=3.012')
ax.scatter([2, 12], [1, -9], c=['tab:green', 'tab:red'])
ax.set(xlabel='c [px]', ylabel='a [px]', title=text('Почти параллельные ограничения', 'Nearly parallel constraints'))
ax.legend(); ax.grid(alpha=.2); display(fig); plt.close(fig)
```

```text
Повторные измерения: [1.5 1.5] rank = 1
A @ [1, 2] = [3. 3. 3.]
A @ [2, 1] = [3. 3. 3.]
Без шума / с шумом: [1. 2.] [-9. 12.]
```

![Рисунок 2](../../assets/estimation4/ru/figure-02.png)

## SVD без чёрного ящика

Чтобы увидеть независимые направления, пригодится **сингулярное разложение**, SVD. У него три части: направления на входе, растяжения вдоль них и направления на выходе. Пока достаточно матрицы без единиц

```math
B=\begin{bmatrix}2&1\\1&2\end{bmatrix}.
```

Два диагональных направления $v_1=(1,1)^T/\sqrt2$ и $v_2=(1,-1)^T/\sqrt2$ имеют длину 1: $\sqrt{(1/\sqrt2)^2+(1/\sqrt2)^2}=1$. Их скалярное произведение равно $1/2-1/2=0$, поэтому они перпендикулярны. Прямое умножение даёт:

```math
\begin{aligned}
Bv_1&=\frac1{\sqrt2}\begin{bmatrix}2+1\\1+2\end{bmatrix}=3v_1,\\
Bv_2&=\frac1{\sqrt2}\begin{bmatrix}2-1\\1-2\end{bmatrix}=v_2.
\end{aligned}
```

Первое направление растянулось втрое, второе осталось прежним. Значения **3 и 1** получены умножением, а не вызовом библиотеки. Любой входной вектор записывается как $h=\alpha v_1+\beta v_2$, где $\alpha=v_1^Th$, $\beta=v_2^Th$ — его координаты в этих направлениях. Тогда $Bh=3\alpha v_1+\beta v_2$.

Матрица $V=[v_1\ v_2]$ хранит входные направления столбцами. $V^T$ находит координаты $\alpha,\beta$. Диагональная $\Sigma=\mathrm{diag}(3,1)$ умножает их на растяжения, а $U=[v_1\ v_2]$ возвращает результат в обычные координаты. Поэтому $B=U\Sigma V^T$.

В этом симметричном примере $U=V$. В общем случае входные и выходные направления различаются, а прямоугольная матрица меняет и число координат. **Сингулярные значения** — неотрицательные растяжения. Их обычно располагают от большего к меньшему. Число ненулевых значений даёт ранг.

Для $Bh=(5,4)^T$ координаты правой части равны $(9/\sqrt2,1/\sqrt2)$. После деления на 3 и 1 получаются $(3/\sqrt2,1/\sqrt2)$. Обратная сборка даёт $h=(2,1)^T$: первая координата $3/2+1/2=2$, вторая $3/2-1/2=1$. Проверка: $2\cdot2+1\cdot1=5$, $1\cdot2+2\cdot1=4$.

```python
B = np.array([[2., 1.], [1., 2.]])
v1, v2 = np.array([1., 1.])/np.sqrt(2), np.array([1., -1.])/np.sqrt(2)
V = np.column_stack([v1, v2])
stretches = np.array([3., 1.])
assert np.allclose(B, V @ np.diag(stretches) @ V.T)
rhs = np.array([5., 4.])
solution = V @ ((V.T @ rhs)/stretches)
print('Bv1 =', B @ v1, '3v1 =', 3*v1)
print('Bv2 =', B @ v2, 'v2 =', v2, '\nh =', solution)
angles = np.linspace(0, 2*np.pi, 301)
circle = np.stack([np.cos(angles), np.sin(angles)])
ellipse = B @ circle
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(*circle, label=text('Вход: единичный круг', 'Input: unit circle'))
ax.plot(*ellipse, label=text('Выход после B', 'Output after B'))
for v, stretch in zip([v1, v2], stretches):
    ax.plot([0, stretch*v[0]], [0, stretch*v[1]], linewidth=3)
ax.set(xlabel='h₁ / (Bh)₁', ylabel='h₂ / (Bh)₂', aspect='equal')
ax.grid(alpha=.2); ax.legend(); display(fig); plt.close(fig)
```

```text
Bv1 = [2.12132 2.12132] 3v1 = [2.12132 2.12132]
Bv2 = [ 0.707107 -0.707107] v2 = [ 0.707107 -0.707107]
h = [2. 1.]
```

![Рисунок 3](../../assets/estimation4/ru/figure-03.png)

## Последний столбец V: меньше всего движения

При поиске геометрии часто возникает однородная система $Ah\approx0$. Без ограничения ответ $h=0$ бесполезен: он подходит всегда. Ограничение $\|h\|=1$ фиксирует длину, оставляя выбор направления. Знак $h$ по-прежнему может измениться.

У нашей $B$ единичный вектор имеет $\alpha^2+\beta^2=1$. После умножения его квадрат длины равен

```math
\|Bh\|^2=9\alpha^2+\beta^2=1+8\alpha^2.
```

Минимум 1 достигается при $\alpha=0$, $\beta=1$ или $-1$, то есть $h=\pm v_2$. Это направление наименьшего растяжения. В общей записи $A=U\Sigma V^T$ та же сумма содержит квадраты всех сингулярных значений. Единичный вектор выгоднее целиком направить вдоль самого маленького. Поэтому решение — последний столбец $V$, если значения отсортированы по убыванию. NumPy возвращает `Vh`, то есть $V^T$ для вещественных матриц; вектор находится в **последней строке `Vh`**.

У следующей матрицы есть точное нулевое направление:

```math
B_0=\begin{bmatrix}1&-1\\2&-2\end{bmatrix}.
```

Направление $(1,1)^T/\sqrt2$ даёт ровно ноль. Второе направление $(1,-1)^T/\sqrt2$ превращается в $(\sqrt2,2\sqrt2)^T$ длины $\sqrt{2+8}=\sqrt{10}$. Значения теперь $\sqrt{10}$ и 0, ранг 1. Здесь однородное решение точное. В шумных данных последнее растяжение обычно маленькое, но ненулевое: найденное направление оставляет наименьшую, а не обязательно нулевую невязку.

Такой поиск появится в R03 при восстановлении преобразования плоскости. Ограничение длины устраняет произвольный множитель коэффициентов, но само по себе не задаёт физический масштаб сцены.

Для неоднородной системы $A\theta\approx b$ используется другая операция: разложение $b$ по выходным направлениям $U$, деление на ненулевые растяжения, сборка через $V$. Если $b$ содержит часть вне пространства возможных прогнозов, она остаётся остатком. На нулевое растяжение делить нельзя. Обнуление соответствующей входной координаты даёт решение минимальной длины.

```python
U, s, Vh = np.linalg.svd(B, full_matrices=False)
h = Vh[-1]
print('singular values =', s, 'h =', h, '||Bh|| =', np.linalg.norm(B @ h))
assert np.allclose(s, [3., 1.])
assert np.allclose(np.abs(h @ v2), 1)
assert np.allclose(U @ np.diag(s) @ Vh, B)
B0 = np.array([[1., -1.], [2., -2.]])
U0, s0, Vh0 = np.linalg.svd(B0)
print('B0: singular values =', s0, 'A @ h =', B0 @ Vh0[-1])
assert np.allclose(s0, [np.sqrt(10), 0])
# For the tall line matrix, the leftover observation component is the residual.
Ua, sa, Vha = np.linalg.svd(A, full_matrices=False)
theta_svd = Vha.T @ ((Ua.T @ b)/sa)
print('line: singular values =', sa, 'theta =', theta_svd)
assert np.allclose(theta_svd, [1.5, 10/3])
# Signs of corresponding U and V columns may flip together without changing A.
```

```text
singular values = [3. 1.] h = [-0.707107  0.707107] ||Bh|| = 1.0
B0: singular values = [3.162278 0.      ] A @ h = [0. 0.]
line: singular values = [1.732051 1.414214] theta = [1.5      3.333333]
```

## Как заметить слабое направление

У полной системы отношение самого большого растяжения к самому маленькому называется числом обусловленности: $\kappa=s_{\max}/s_{\min}$. Для $B$ это $3/1=3$. При нулевом последнем значении отношение бесконечно. Малое ненулевое значение опасно делением: ошибка правой части 0.01 вдоль направления с растяжением 0.001 меняет найденную координату на $0.01/0.001=10$.

В машинных вычислениях «ненулевой» зависит от точности и масштаба. Порог `rcond` в `lstsq` сравнивает малые значения с крупнейшим. Его изменение может менять численный ранг. Это не способ восстановить отсутствующее наблюдение.

Единицы параметров тоже важны. Столбец глубины в метрах и столбец пиксельного сдвига нельзя сравнивать как два одинаковых числа. Замена метров миллиметрами в тысячу раз меняет числовой столбец, хотя камера та же. Поэтому перед оценкой обусловленности и ограничением шага параметры приводятся к выбранным характерным масштабам.

Нормальные уравнения дополнительно ухудшают численную ситуацию: у $A^TA$ растяжения становятся $s_i^2$, так что отношение квадратов равно $\kappa(A)^2$. Для ручного счёта это удобно; для реальной системы QR или SVD исходной матрицы сохраняют больше точности. QR — другой способ разложить систему по перпендикулярным направлениям; здесь расчёты используют SVD через `lstsq`.

## Глубина находится в знаменателе

У следующей камеры фокус известен: $f=800$ px. Три метки имеют горизонтальные координаты $X=(-0.2,0,0.2)$ м и общую неизвестную глубину $Z>0$. Второй неизвестный параметр — главный пиксель $c$. Модель:

```math
\hat u_i=\frac{800X_i}{Z}+c.
```

Наблюдения $(240,320,400)$ px получены искусственно при $Z=2$ м, $c=320$ px. Начальная оценка $Z=1.5$ м, $c=325$ px даёт прогноз $(218.333333,325,431.666667)$ и остатки $(-21.666667,5,31.666667)$. Здесь функция ошибки $F=\tfrac12\sum r_i^2=748.611111$ px². Половина удобна для производной; это не MSE.

Прямая система для самих $Z,c$ не получается: глубина в знаменателе. Зато маленький шаг можно описать якобианом из M03:

```math
J_{i,:}=\begin{bmatrix}-800X_i/Z^2&1\end{bmatrix}.
```

В текущей точке это строки $[71.111111,1]$, $[0,1]$, $[-71.111111,1]$. Первый столбец имеет единицы px/m, второй — px/px. Для физического шага $\Delta=(\Delta Z,\Delta c)^T$ произведение $J\Delta$ измеряется в пикселях.

Локальное приближение имеет вид $r(\theta+\Delta)\approx r(\theta)+J\Delta$. Если бы оно было точным, обнуление остатков потребовало бы $J\Delta=-r$. Обычно наблюдений больше неизвестных, поэтому решается **линейная задача наименьших квадратов для шага**:

```math
J\Delta\approx-r.
```

После шага проекция считается заново по исходной дроби. Это идея **Гаусса — Ньютона**: нелинейная задача превращается в последовательность местных линейных задач. Якобиан обновляется каждый раз, а не остаётся от начальной камеры.

```python
X = np.array([-.2, 0., .2])
observed_u = np.array([240., 320., 400.])
def camera_residual(parameters, observations=observed_u):
    Z, c = np.asarray(parameters, dtype=float)
    if not np.isfinite([Z, c]).all() or Z <= 0:
        raise ValueError('Z must be positive; parameters must be finite')
    return 800*X/Z+c-observations
def camera_jacobian(parameters):
    Z, c = parameters
    return np.column_stack([-800*X/Z**2, np.ones(len(X))])
def camera_cost(parameters, observations=observed_u):
    r = camera_residual(parameters, observations)
    return .5*(r @ r)
start = np.array([1.5, 325.])
r0, J0 = camera_residual(start), camera_jacobian(start)
step = np.linalg.lstsq(J0, -r0, rcond=None)[0]
candidate = start+step
print('r =', r0, '\nJ =', J0)
print('step =', step, 'candidate =', candidate)
print('F before / after =', camera_cost(start), camera_cost(candidate))
assert np.allclose(step, [.375, -5.])
assert np.isclose(camera_cost(candidate), 28.4444444444)
```

```text
r = [-21.666667   5.        31.666667]
J = [[ 71.111111   1.      ]
 [ -0.         1.      ]
 [-71.111111   1.      ]]
step = [ 0.375 -5.   ] candidate = [  1.875 320.   ]
F before / after = 748.6111111111121 28.444444444444244
```

## Один шаг, включая масштаб и торможение

Для глубины выберем характерный масштаб 2 м, для сдвига — 100 px. Это выбор параметризации шага, не новые измерения:

```math
\Delta=S d,\qquad S=\begin{bmatrix}2&0\\0&100\end{bmatrix}.
```

$d$ — безразмерный столбец из двух чисел. Значение $d=(0.1,-0.05)^T$ означает физический шаг $(0.2\ \mathrm{m},-5\ \mathrm{px})^T$. У матрицы $A=JS$ теперь оба столбца имеют единицы px:

```math
A=\begin{bmatrix}142.222222&100\\0&100\\-142.222222&100\end{bmatrix}.
```

Прямое перемножение даёт

```math
\begin{aligned}
A^TA&=\begin{bmatrix}40454.320988&0\\0&30000\end{bmatrix},\\
A^Tr&=\begin{bmatrix}142.222222(-21.666667)-142.222222(31.666667)\\100(-21.666667+5+31.666667)\end{bmatrix}\\
&=\begin{bmatrix}-7585.185185\\1500\end{bmatrix}.
\end{aligned}
```

Без ограничения шага $d_1=7585.185185/40454.320988=0.1875$, $d_2=-1500/30000=-0.05$. После обратного масштаба $\Delta Z=2\cdot0.1875=0.375$ м и $\Delta c=100(-0.05)=-5$ px. Новые параметры $(1.875,320)$ уже уменьшают настоящую ошибку до 28.444444 px², хотя линейная модель предсказывала нулевой остаток. Причина расхождения — кривизна $1/Z$.

Слишком далёкий шаг делает линейную модель ненадёжной. Добавка $\tfrac12\lambda\|d\|^2$ штрафует большой **масштабированный шаг**:

```math
F_{\mathrm{local}}(d)=\tfrac12\|r+Ad\|^2+\tfrac12\lambda\|d\|^2.
```

$\lambda\ge0$ — демпфирование; при данной параметризации оно имеет единицы px², потому что $d$ безразмерен. Производная первой части — $A^T(r+Ad)$, второй — $\lambda d$. Приравнивание суммы к нулю даёт

```math
(A^TA+\lambda I)d=-A^Tr,\qquad I=\begin{bmatrix}1&0\\0&1\end{bmatrix}.
```

При $\lambda=10000$ знаменатели становятся $50454.320988$ и $40000$. Поэтому $d_1\approx0.15033767$, $d_2=-0.0375$, а новые параметры равны $(1.80067535,321.25)$. Настоящая ошибка 80.764534 px². Этот шаг короче и в данном удачном старте медленнее. Большое демпфирование не означает автоматически лучший результат.

Это вариант шага **Левенберга — Марквардта** в масштабированных координатах. В разных реализациях отличаются диагональ демпфирования и правило изменения $\lambda$. Здесь смысл каждой добавки виден явно. Штраф относится к текущему шагу, а не требует, чтобы глубина или главный пиксель были близки к нулю.

```python
scales = np.array([2., 100.])
def damped_camera_step(parameters, damping, observations=observed_u):
    if not np.isfinite(damping) or damping < 0:
        raise ValueError('damping must be finite and nonnegative')
    residual = camera_residual(parameters, observations)
    scaled_J = camera_jacobian(parameters)*scales
    # This augmented least-squares problem has exactly the same local objective.
    augmented = np.vstack([scaled_J, np.sqrt(damping)*np.eye(2)])
    target = np.concatenate([-residual, np.zeros(2)])
    scaled_step = np.linalg.lstsq(augmented, target, rcond=None)[0]
    candidate = np.asarray(parameters)+scales*scaled_step
    old_cost = .5*(residual @ residual)
    valid = np.isfinite(candidate).all() and candidate[0] > 0
    new_cost = camera_cost(candidate, observations) if valid else np.inf
    accepted = valid and new_cost < old_cost
    reason = 'lower cost' if accepted else ('nonpositive depth' if not valid else 'cost did not decrease')
    return dict(candidate=candidate, old_cost=old_cost, new_cost=new_cost,
                accepted=accepted, reason=reason, scaled_step=scaled_step)
for damping in [0., 10000.]:
    trial = damped_camera_step(start, damping)
    print('lambda =', damping, trial)
assert np.allclose(damped_camera_step(start, 10000)['candidate'], [1.80067535, 321.25])
```

```text
lambda = 0.0 {'candidate': array([  1.875, 320.   ]), 'old_cost': np.float64(748.6111111111121), 'new_cost': np.float64(28.444444444444244), 'accepted': np.True_, 'reason': 'lower cost', 'scaled_step': array([ 0.1875, -0.05  ])}
lambda = 10000.0 {'candidate': array([  1.800675, 321.25    ]), 'old_cost': np.float64(748.6111111111121), 'new_cost': np.float64(80.76453397328527), 'accepted': np.True_, 'reason': 'lower cost', 'scaled_step': array([ 0.150338, -0.0375  ])}
```

В коде решается расширенная система с дополнительными строками $\sqrt\lambda I$ и нулевой правой частью. Квадрат её остатка равен $\|r+Ad\|^2+\lambda\|d\|^2$, поэтому минимум тот же. При этом не нужно явно формировать $A^TA$ и усиливать обусловленность. При $\lambda=0$ дополнительные строки нулевые.

## Плохой шаг можно отклонить

Старт $Z=5$ м, $c=325$ px даёт ошибку 2341.5 px². Нулевое демпфирование предлагает $\Delta Z=-7.5$ м, то есть новую глубину $-2.5$ м. Такая точка позади камеры; шаг не принимается. Ограничение результата до маленького положительного числа подменило бы рассчитанный шаг другим и не гарантировало бы улучшения.

При $\lambda=100$ предложенная глубина всё ещё отрицательна: около $-0.74635$ м. При $\lambda=1000$ кандидат уже $(3.14895155,320.16129032)$ с ошибкой 852.062279 px². Он допустим и улучшает **настоящую** проекцию, поэтому становится новой камерой.

Рабочий цикл хранит предыдущие параметры до проверки. Отклонённый шаг увеличивает $\lambda$ в 10 раз; принятый уменьшает втрое. Это простое учебное правило, не единственно возможная политика LM. Оно не обещает глобальный минимум. Остановка при маленьком градиенте, маленьком принятом шаге или лимите итераций тоже не доказывает, что геометрия верна: ранг, наблюдения и проверочный кадр остаются отдельными проверками.

```python
bad_start = np.array([5., 325.])
for damping in [0., 100., 1000.]:
    trial = damped_camera_step(bad_start, damping)
    print('lambda =', damping, 'candidate =', trial['candidate'],
          'F =', trial['new_cost'], trial['reason'])
assert not damped_camera_step(bad_start, 0)['accepted']
assert damped_camera_step(bad_start, 1000)['accepted']

def fit_depth_offset(initial, observations=observed_u, initial_damping=100., attempts=30):
    parameters = np.array(initial, dtype=float)
    damping = initial_damping
    history = []
    for attempt in range(attempts):
        residual = camera_residual(parameters, observations)
        scaled_gradient = (camera_jacobian(parameters)*scales).T @ residual
        if np.linalg.norm(scaled_gradient, ord=np.inf) < 1e-8:
            break
        trial = damped_camera_step(parameters, damping, observations)
        history.append((attempt, damping, *trial['candidate'], trial['new_cost'], trial['accepted']))
        if trial['accepted']:
            parameters = trial['candidate']
            damping = max(damping/3, 1e-9)
            if np.linalg.norm(trial['scaled_step']) < 1e-10:
                break
        else:
            damping = max(10*damping, 1.)
    return parameters, history
fitted, history = fit_depth_offset(bad_start)
print(text('Попытка, λ, кандидат Z, c, F, принят:', 'Attempt, lambda, candidate Z, c, F, accepted:'))
for row in history: print(row)
print(text('Итог:', 'Final:'), fitted)
assert np.allclose(fitted, [2, 320], atol=1e-7)
fig, ax = plt.subplots(figsize=(7, 4))
accepted = [(row[0], row[4]) for row in history if row[5]]
ax.semilogy([0]+[i+1 for i, _ in accepted], [camera_cost(bad_start)]+[max(f, 1e-20) for _, f in accepted], 'o-')
ax.set(xlabel=text('Попытка шага', 'Step attempt'), ylabel='F [px²]', title=text('Ошибки только принятых камер', 'Objectives of accepted cameras'))
ax.grid(alpha=.2); display(fig); plt.close(fig)
```

```text
lambda = 0.0 candidate = [ -2.5 320. ] F = inf nonpositive depth
lambda = 100.0 candidate = [ -0.746352 320.016611] F = inf nonpositive depth
lambda = 1000.0 candidate = [  3.148952 320.16129 ] F = 852.0622792295753 lower cost
Попытка, λ, кандидат Z, c, F, принят:
(0, 100.0, np.float64(-0.7463524130190793), np.float64(320.01661129568106), inf, np.False_)
(1, 1000.0, np.float64(3.148951554591468), np.float64(320.16129032258067), np.float64(852.0622792295753), np.True_)
(2, 333.3333333333333, np.float64(1.5895178365288836), np.float64(320.00177242112727), np.float64(426.8131080224113), np.True_)
(3, 111.1111111111111, np.float64(1.9146262512316605), np.float64(320.00000654029935), np.float64(12.725084036930758), np.True_)
(4, 37.03703703703703, np.float64(1.9961575240727882), np.float64(320.0000000080645), np.float64(0.023714428589269327), np.True_)
(5, 12.345679012345677, np.float64(1.9999889505723636), np.float64(320.0000000000033), np.float64(1.9534592018486535e-07), np.True_)
(6, 4.115226337448559, np.float64(1.9999999963877806), np.float64(320.0), np.float64(2.0877011667443622e-14), np.True_)
(7, 1.3717421124828528, np.float64(1.9999999999996134), np.float64(320.0), np.float64(2.39055197027825e-22), np.True_)
Итог: [  2. 320.]
```

![Рисунок 4](../../assets/estimation4/ru/figure-04.png)

## Другие измерения, тот же расчёт

Теперь настоящие параметры равны $Z=3$ м, $c=310$ px. К трём пикселям добавлены известные возмущения $(0.2,-0.1,0.1)$ px. Метод уже не обязан вернуть ровно $(3,310)$: он подгоняет шумные наблюдения. Отдельная четвёртая метка $X=0.1$ м не участвует в подборе. Она показывает ошибку предсказания в новом месте, хотя это всё ещё искусственный и очень простой опыт, а не независимая реальная съёмка.

```python
true_parameters = np.array([3., 310.])
new_observations = 800*X/true_parameters[0]+true_parameters[1]+[.2, -.1, .1]
new_fit, new_history = fit_depth_offset([1.5, 325.], new_observations)
heldout_X = .1
heldout_true = 800*heldout_X/true_parameters[0]+true_parameters[1]
heldout_prediction = 800*heldout_X/new_fit[0]+new_fit[1]
print('observed =', new_observations, 'fit =', new_fit)
print('fit residuals =', camera_residual(new_fit, new_observations))
print('held-out residual [px] =', heldout_prediction-heldout_true)
fig, ax = plt.subplots(figsize=(7, 4))
xgrid = np.linspace(-.25, .25, 100)
ax.plot(xgrid, 800*xgrid/new_fit[0]+new_fit[1], label=text('Найденная камера', 'Fitted camera'))
ax.scatter(X, new_observations, label=text('Данные подбора', 'Fit observations'))
ax.scatter([heldout_X], [heldout_true], marker='x', s=100, label=text('Отдельная метка', 'Held-out marker'))
ax.set(xlabel='X [m]', ylabel='u [px]'); ax.legend(); ax.grid(alpha=.2)
display(fig); plt.close(fig)
```

```text
observed = [256.866667 309.9      363.433333] fit = [  3.002815 310.066667]
fit residuals = [-0.083333  0.166667 -0.083333]
held-out residual [px] = 0.04166666672131214
```

![Рисунок 5](../../assets/estimation4/ru/figure-05.png)

## Почему маленький шаг ещё ничего не доказывает

При очень большом $\lambda$ шаг почти нулевой. Значит ли это, что камера уже найдена? Что изменится в задаче глубины, если все три метки окажутся при $X=0$? Почему нельзя заменить наблюдение новой метки её прогнозом и использовать это как проверку?

<details>
<summary>Разбор</summary>

Большое демпфирование само подавляет движение: маленький шаг может означать лишь сильный штраф. При всех $X=0$ модель сводится к $u=c$, столбец производной по глубине равен нулю, и никакая точность пиксельных измерений не восстановит $Z$. Предсказание вместо отдельного наблюдения даёт нулевой остаток по построению: проверяется совпадение модели с собой. В реальной калибровке нужны дополнительные пространственные направления, разные положения мишени и данные, которые не участвовали в подгонке.

</details>

У оценивания теперь есть полный маленький цикл: остаток в пикселях, производная, линейная система, проверка ранга, пробный шаг и контроль настоящей ошибки. R01 применит его к параметрам внутренней камеры; R02 — к положению и повороту; R03 — к измерениям плоской мишени. Более длинный вектор параметров увеличит таблицы, но не отменит ни одну из этих проверок.

Точные соглашения возвращаемых массивов описаны в [NumPy: SVD](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) и [NumPy: least squares](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). Длина решения минимизируется только среди равнозначных решений наименьших квадратов; это не дополнительное физическое измерение.
