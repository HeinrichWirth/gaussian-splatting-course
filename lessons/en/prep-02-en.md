[Jupyter notebook](../../notebooks/en/prep-02.ipynb)


# P02. A program in a few lines

[Course programme](../../CURRICULUM.md) · [Numbers and units](prep-01-en.md) · [Next: an image as an array](prep-03-en.md)

A 240-pixel-wide image contains three marks. Their offsets from the center are −10, 0 and 15 pixels. The center is at coordinate 120, so the marks are at 110, 120 and 135.

This calculation fits comfortably in one's head. A program becomes useful when there are more marks or the center changes. We begin with one mark and gradually handle a list. Each new Python construct solves a specific part of that task.


```python
%matplotlib inline

```

## A name holds a number

`center = 120` binds the name `center` to the number 120. In Python, `=` is **assignment**, not a mathematical equality test. The right-hand side is evaluated first; its result receives the name on the left.

The second line makes `offset` equal to −10. The third adds it to the center and stores the answer under `x`. The fourth passes that number to `print`, a function that displays it as text. Parentheses after a function name contain its inputs, called **arguments**.

The program executes the lines in order. Both input names already exist before the third line uses them.


```python
center = 120
offset = -10
x = center + offset
print(x)

```

```text
110
```

The output is 110. In `print(x)`, the name `x` supplies the stored number. In `print("x")`, quotation marks would mean literal text, so the output would be the character x.

Names help explain the calculation. In `width_px`, an underscore joins words and the suffix `px` recalls pixels. Python itself does not check units: numbers representing millimeters and pixels can still be added. Keeping units consistent is part of the calculation.

`120` is an integer, type `int`. `0.004` is a floating-point number, type `float`. Quoted text has type `str`. The function `type` reports its argument's type. A comma inside `print` separates arguments; the output places spaces between them.


```python
width_px = 240
exposure_s = 1 / 250
label = "pixel position"
print(label, x)
print(type(width_px))
print(type(exposure_s))
print(type(label))

```

```text
pixel position 110
<class 'int'>
<class 'float'>
<class 'str'>
```

## A stored number is not a live formula

The value in `x` is the already calculated 110. Changing `center` to 150 later does not automatically update `x`. This is a sequence of operations, rather than a spreadsheet formula that continually recalculates.

Repeating `x = center + offset` gives $150+(-10)=140$. The example ends by restoring the original values, so the next experiment starts from a center of 120.

The same logic explains `x = x + 1`. The right-hand side reads the old value and adds 1; the name `x` then receives the new answer. This is a valid update, although it would look incorrect as a mathematical equation.


```python
center = 150
print("Stored:", x)
x = center + offset
print("Recomputed:", x)

center = 120
x = center + offset
x = x + 1
print("After adding one:", x)
x = center + offset

```

```text
Stored: 110
Recomputed: 140
After adding one: 111
```

## Several numbers in one list

The list `[-10, 0, 15]` stores three values in order. Square brackets create a list, and commas separate its elements. The name `offsets` will refer to the whole list.

A number in brackets after the name selects an **index**. Indices start at zero: `offsets[0]` is −10, `offsets[1]` is 0 and `offsets[2]` is 15. An index gives an element's position; its value can be an entirely different number.

`len(offsets)` returns the list's length, here 3. The last nonnegative index is one less than the length: 2. Python also uses index −1 for the last element. That convention is unrelated to a mark's negative displacement.


```python
offsets = [-10, 0, 15]
print("Count:", len(offsets))
print("First:", offsets[0])
print("Second:", offsets[1])
print("Last:", offsets[2], offsets[-1])
print("First position:", center + offsets[0])

```

```text
Count: 3
First: -10
Second: 0
Last: 15 15
First position: 110
```

## A condition returns true or false

Columns in a 240-pixel-wide image have indices from 0 through 239. The condition $0\le x<240$ includes the left boundary and excludes the right boundary. Coordinate 240 is therefore outside the array.

Python's `0 <= x < width_px` returns one of two values: `True` or `False`. Their type is `bool`. The operators `<` and `<=` mean “less than” and “less than or equal to.” Equality is tested with two signs, `==`. One `=` stores a value; two `==` compare values.

The `if` construct chooses an action based on a condition. A colon starts a group of lines, and indentation shows which lines belong to it. This example uses four spaces. The `else` branch runs when the condition is false. A following unindented line continues the overall program.


```python
x = 135
inside = 0 <= x < width_px
print(inside, type(inside))
print("Exactly at center:", x == center)

if inside:
    print("Inside the frame")
else:
    print("Outside the frame")
print("The check has finished")

```

```text
True <class 'bool'>
Exactly at center: False
Inside the frame
The check has finished
```

## A loop repeats a familiar operation

The list `positions` starts empty: `[]`. The line `for offset in offsets:` takes −10, 0 and 15 in turn. On each pass, `offset` receives the next element. The indented lines run again for that value.

`positions.append(x)` adds one number to the end of the list. The dot identifies an operation of the object on its left: the `append` method belongs to `positions`. After three passes, the list contains [110, 120, 135]. The original list of offsets has not changed.

The program has no notion of performing a “vector transformation.” These are still three ordinary additions joined by repetition.


```python
positions = []
for offset in offsets:
    x = center + offset
    positions.append(x)
    print("Offset:", offset, "position:", x)
print("All positions:", positions)

```

```text
Offset: -10 position: 110
Offset: 0 position: 120
Offset: 15 position: 135
All positions: [110, 120, 135]
```

## A function gives the calculation a name

The same offset-to-coordinate operation can be called `position`. The line `def position(center, offset):` defines a function. Names in parentheses are **parameters**, places for future inputs.

Defining the function does not yet execute its body. Calling `position(120, -10)` supplies 120 as `center` and −10 as `offset`, then executes the body. `return` ends the call and passes its result back to the calling expression.

`print` displays text, whereas `return` supplies a value to further calculations. A function that only prints an answer and never returns it produces the special value `None`, meaning no returned value.

Parameter names are local to a function call. Calling it with center 150 does not change the outer variable `center`, which is 120.


```python
def position(center, offset):
    result = center + offset
    return result

first = position(120, -10)
shifted = position(150, -10)
print(first, shifted)
print("The outer center:", center)
print("A further calculation:", first + 5)

```

```text
110 140
The outer center: 120
A further calculation: 115
```

## An error identifies where the calculation stopped

A width of 0 cannot describe an existing image with columns. The function `inside_frame` will reject it explicitly.

`raise ValueError(...)` creates an exception—a report of an invalid value—and stops the current call. Ordinarily a **traceback** appears: the sequence of locations through which execution reached the error. Its bottom line contains the error type and explanation; the lines above show the call and the location inside the function.

Here `try` runs an intentionally invalid case, while `except ValueError` catches that particular exception. The notebook therefore continues. The `traceback` module is included with Python; `import traceback` makes its functions available. `print_exc` displays the caught error. The named argument `limit=2` limits the display to two levels.

Catching an exception does not automatically repair its input. The invalid-width calculation still has no result. In a real pipeline, correcting the width at the source is usually more useful.


```python
def inside_frame(x, width):
    if width <= 0:
        raise ValueError("width must be positive")
    return 0 <= x < width

print("Last valid column:", inside_frame(239, 240))
print("The next column:", inside_frame(240, 240))

import traceback
try:
    inside_frame(110, 0)
except ValueError:
    traceback.print_exc(limit=2)
print("The example continues after the handled error")

```

```text
Last valid column: True
The next column: False
The example continues after the handled error
```

```text
Traceback (most recent call last):
  File "C:\Users\hdjgj\AppData\Local\Temp\ipykernel_276\169015780.py", line 11, in <module>
    inside_frame(110, 0)
    ~~~~~~~~~~~~^^^^^^^^
  File "C:\Users\hdjgj\AppData\Local\Temp\ipykernel_276\169015780.py", line 3, in inside_frame
    raise ValueError("width must be positive")
ValueError: width must be positive
```

Another common error is indexing beyond a list. Three elements have indices 0, 1 and 2, so `offsets[3]` raises `IndexError`. A `NameError` instead means an unknown name: for example, `centre` was typed although only `center` exists. A `SyntaxError` means the written expression cannot form a program, such as an `if` line missing its colon.

The exception text helps distinguish invalid data from a typo. This small handler preserves the message; subsequent experiments use valid indices.


```python
try:
    print(offsets[3])
except IndexError as error:
    print(type(error).__name__, str(error))
print("Valid last value:", offsets[len(offsets) - 1])

```

```text
IndexError list index out of range
Valid last value: 15
```

In `except ... as error`, the caught exception receives the name `error`. `str(error)` converts its message to text. In `type(error).__name__`, the attribute after the dot gives the type's name, here IndexError. These details format the error message; the coordinate calculation remains unchanged.

## Three marks in one pass

The inputs now appear together at the beginning. The loop obtains coordinates through `position` and checks them through `inside_frame`. The same functions work for any number of offsets.

The output contains three rows. Beside it, a plot places the same coordinates on a horizontal axis. The plot uses the existing Matplotlib library. `import matplotlib.pyplot as plt` gives its module the short name `plt`. This is a display library; the numerical answers have already been obtained without it.


```python
center = 120
width_px = 240
offsets = [-10, 0, 15]

positions = []
for offset in offsets:
    x = position(center, offset)
    positions.append(x)
    print(offset, x, inside_frame(x, width_px))

```

```text
-10 110 True
0 120 True
15 135 True
```

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 2.5))
ax.axvspan(0, width_px, color="#e8eef5")
ax.axvline(center, color="#dd8d46", linestyle="--", label="center")
ax.scatter(positions, [0] * len(positions), color="#4766bb", s=70)
for x in positions:
    ax.annotate(str(x), (x, 0), xytext=(0, 10),
                textcoords="offset points", ha="center")
ax.set_xlim(-15, width_px + 15)
ax.set_ylim(-0.3, 0.4)
ax.set_xlabel("Pixel coordinate")
ax.set_yticks([])
ax.legend()
fig.tight_layout()
plt.show()

```

![Figure 1](../../assets/prep2/en/figure-01.png)

In the plotting code, `[0] * len(positions)` repeats a list element, producing three zeros for the vertical coordinates. Multiplying a list by an integer repeats its contents; multiplying numbers performs arithmetic. The input type changes the operation's meaning. That is why the next discussion stores image data in a numeric array with an explicit type.

## A different center and a boundary mark

Suppose the center moves to 10, the offsets become [−15, 0, 230], and the width remains 240. Is each mark inside the image?

<details>
<summary>Calculation and explanation</summary>

The first coordinate is $10+(-15)=-5$, left of the image. The second is $10+0=10$, inside. The third is $10+230=240$, immediately beyond the final column, 239.

The checks return False, True, False. Using `x <= width` instead of `x < width` would incorrectly include nonexistent column 240.

</details>


```python
new_center = 10
new_offsets = [-15, 0, 230]
for offset in new_offsets:
    x = position(new_center, offset)
    print(x, inside_frame(x, 240))

```

```text
-5 False
10 True
240 False
```

The small program now has inputs, an evaluation sequence, boundary checks and returned results. Its operations remain visible: each coordinate can still be checked with one addition. An image contains millions of values; an array will let us store and process them together.
