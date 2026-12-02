[Jupyter notebook](../../notebooks/en/prep-03.ipynb)


# P03. An image as a table of numbers

[Course programme](../../CURRICULUM.md) · [A program in a few lines](prep-02-en.md) · [Next: light, sensor and pixel](camera-01-en.md)

A small picture contains six colored cells. The top row is red, green and blue; the bottom row is yellow, gray and black. Storing it requires a color and a location for each cell.

This tiny example has the same arrangement as an ordinary RGB photograph: rows first, columns within each row, and three numbers within each pixel. Errors that disappear among millions of values in a large photograph are easy to see here.


```python
%matplotlib inline

```

## Three numbers for one color

RGB has three channels: red R, green G and blue B. In a common eight-bit representation, each channel is an integer from 0 to 255. Zero is the lowest stored level and 255 the highest. A red cell has [255, 0, 0]; a gray one has [128, 128, 128].

A **bit** has two possible values, 0 and 1. Eight bits allow $2^8=256$ combinations. Counting from zero gives integers 0–255. A group of eight bits is a byte.

A NumPy array stores numerical data of one type. `import numpy as np` makes the library available under the short name `np`. The function `np.array` builds an array from nested lists. The argument `dtype=np.uint8` selects an unsigned eight-bit integer type. “Unsigned” means negative values are not represented.

The three bracket levels in the code describe the whole image, a row, and a pixel's color. Line breaks help readability; brackets and commas determine the arrangement.


```python
import numpy as np

image = np.array([
    [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    [[255, 255, 0], [128, 128, 128], [0, 0, 0]]
], dtype=np.uint8)

print(image)
print("Shape:", image.shape)
print("Type:", image.dtype)
print("Channel values:", image.size)
print("Array bytes:", image.nbytes)

```

```text
[[[255   0   0]
  [  0 255   0]
  [  0   0 255]]

 [[255 255   0]
  [128 128 128]
  [  0   0   0]]]
Shape: (2, 3, 3)
Type: uint8
Channel values: 18
Array bytes: 18
```

`image.shape` is (2, 3, 3): **2 rows, 3 columns, 3 channels**. This collection of dimensions is a tuple. The image contains six pixels but eighteen numerical values: $2\cdot3\cdot3=18$.

`image.dtype` reports the element type. `image.size` counts every value, including channels; `image.nbytes` gives the size of the numerical data in bytes. Eighteen one-byte values occupy 18 bytes. Python's supporting objects and a future file header are not included.

## Where x and y belong

Coordinate $x$ selects a column from left to right, while $y$ selects a row from top to bottom. Array access begins with the row: `image[y, x]`. The gray cell therefore has $x=1$, $y=1$; the blue cell has $x=2$, $y=0$.

The third index selects a channel: 0 is R, 1 is G, 2 is B. The expression `image[1, 1, 0]` returns the gray cell's red channel, 128. All these indices are integers.

For shape (2, 3, 3), valid indices satisfy $0\le y<2$, $0\le x<3$, $0\le c<3$, where $c$ is the channel index. Confusing (x, y) on a diagram with [y, x] in an array can select the wrong pixel or go out of bounds.


```python
x = 1
y = 1
channel = 0
print("Gray RGB:", image[y, x])
print("Gray R:", image[y, x, channel])
print("Blue RGB:", image[0, 2])

height, width, channels = image.shape
print("Height:", height, "width:", width, "channels:", channels)

```

```text
Gray RGB: [128 128 128]
Gray R: 128
Blue RGB: [  0   0 255]
Height: 2 width: 3 channels: 3
```

The line `height, width, channels = image.shape` assigns the three dimensions to three names. This is called unpacking. The number of names matches the number of values on the right.

The figure places coordinates over each cell. It displays the original RGB values without calculating new colors between neighboring cells.


```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 4))
ax.imshow(image, interpolation="nearest", vmin=0, vmax=255)
for row in range(height):
    for col in range(width):
        label = f"x={col}, y={row}\n{image[row, col].tolist()}"
        text_color = "black"
        ax.text(col, row, label, ha="center", va="center",
                color=text_color, fontsize=10,
                bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none"})
ax.set_xticks(range(width))
ax.set_yticks(range(height))
ax.set_xlabel("x / column")
ax.set_ylabel("y / row")
fig.tight_layout()
plt.show()

```

![Figure 1](../../assets/prep3/en/figure-01.png)

In the figure label, `f"x={col}"` inserts the value of the expression in braces. This is a formatted string. `tolist()` turns the small color array into a familiar list for a text label. These operations change how the result is written, not the color itself.

## A slice is a rectangle from the array

`image[0:2, 1:3, :]` selects rows 0 and 1, columns 1 and 2, and all three channels. A `start:stop` interval includes its start and excludes its stop. A lone `:` selects every element along that axis.

The result has shape (2, 2, 3): green and blue above gray and black. Its size follows before execution: $2-0=2$ rows and $3-1=2$ columns.

A simple NumPy slice usually **refers to the same data**, rather than creating an independent image. Changing the slice can change the original array. The method `copy()` makes a separate copy. Here the small rectangle is copied, so replacing its first cell leaves the source image's green pixel unchanged.


```python
crop = image[0:2, 1:3, :].copy()
print("Crop shape:", crop.shape)
print(crop)
crop[0, 0] = [255, 255, 255]
print("Changed copy:", crop[0, 0])
print("Original remains:", image[0, 1])

```

```text
Crop shape: (2, 2, 3)
[[[  0 255   0]
  [  0   0 255]]

 [[128 128 128]
  [  0   0   0]]]
Changed copy: [255 255 255]
Original remains: [  0 255   0]
```

## Why 250 plus 10 can become 4

Ordinary arithmetic gives $250+10=260$, but `uint8` cannot hold 260. Adding two arrays of this type keeps an eight-bit result: the count wraps around after 255, turning 260 into 4. This is overflow.

Both operands explicitly have type `uint8` here. Rules for mixing an array with an ordinary Python number can depend on the operation and library version; implicit promotion is not a reliable plan.

The array is converted to `float64` with `astype` for intermediate calculations. Now 260 is representable. Then `np.clip` limits values to an interval: values below its lower bound become the lower bound, and those above its upper bound become the upper bound. Clipping to [0, 255] turns 260 into 255. Conversion back with `astype(np.uint8)` happens only after values have been brought into range.


```python
bright = np.array([250], dtype=np.uint8)
increment = np.array([10], dtype=np.uint8)
wrapped = bright + increment

wide_result = bright.astype(np.float64) + 10
limited = np.clip(wide_result, 0, 255).astype(np.uint8)
print("uint8 arithmetic:", wrapped)
print("float64 arithmetic:", wide_result)
print("Clipped output:", limited)

```

```text
uint8 arithmetic: [4]
float64 arithmetic: [260.]
Clipped output: [255]
```

## From 0–255 to 0–1 and back

Dividing by 255 expresses the stored level as a fraction of its maximum. For the gray pixel:

```math
\begin{aligned}
v &= 128,\\
u &= \frac{v}{255}=\frac{128}{255}\approx0.50196078.
\end{aligned}
```

Here $v$ is the integer channel code and $u$ its normalized value. One represents the maximum code, not a measured amount of light. **Range normalization does not make sRGB linear light.** C06 introduces that separate conversion.

In this array experiment, the normalized value is multiplied by $g=1.5$. This increases code values; it is not a physical model of ISO or exposure:

```math
\begin{aligned}
u\cdot g &= \frac{128}{255}\cdot1.5\\
&=\frac{192}{255}\\
&\approx0.75294118.
\end{aligned}
```

After clipping to [0, 1], the number is multiplied by 255 and rounded to the nearest integer. Here the answer is 192. A maximum-level channel would give $255\cdot1.5=382.5$, so clipping returns 255. Values above the ceiling are no longer distinguishable.

The rounding rule is explicit: **halfway values round upward**. For nonnegative $z$, this is `floor(z + 0.5)`. The `floor` function returns the largest integer no greater than its input: floor(76.9) = 76 and floor(77.0) = 77. With $z=76.5$, adding 0.5 gives 77 and floor leaves 77.

Other tools can handle exact halves differently: `np.rint` chooses the nearest even integer. The explicit formula keeps Python and the browser consistent at rounding boundaries too.


```python
normalized = image.astype(np.float64) / 255.0
gain = 1.5
scaled = normalized * gain
clipped = np.clip(scaled, 0.0, 1.0)
output = np.floor(clipped * 255.0 + 0.5).astype(np.uint8)

print("Gray normalized:", normalized[1, 1])
print("Gray after multiplication:", scaled[1, 1])
print("Gray output:", output[1, 1])
print("Red output:", output[0, 0])
print("Source is still gray 128:", image[1, 1])

```

```text
Gray normalized: [0.50196078 0.50196078 0.50196078]
Gray after multiplication: [0.75294118 0.75294118 0.75294118]
Gray output: [192 192 192]
Red output: [255   0   0]
Source is still gray 128: [128 128 128]
```

The single number `gain` multiplied every channel of every pixel. This array operation works **element by element**. No special vector or matrix algebra is required yet; numerically, these are eighteen identical multiplications.

`image` retains the source data. Intermediate names refer to separate results. The operation `image *= gain` would instead try to modify the source itself and also encounter restrictions from its integer type.

## A file path and a working directory

The string `"images/frame.png"` is a relative path. Its origin is the Python process's current working directory, which is not necessarily the open file's folder. An absolute path gives the complete location from the drive root.

The `Path` class from the standard `pathlib` module represents a path as an object. `Path.cwd()` obtains the working directory. The `/` operator between path objects joins components; here it does not divide numbers. The method `as_posix()` writes separators as forward slashes, and `is_absolute()` checks whether the path is absolute.

This example only constructs paths. Creating a `Path` object does not create a file or directory.


```python
from pathlib import Path

working_folder = Path.cwd()
relative_path = Path("images") / "frame.png"
absolute_path = working_folder / relative_path
print("Relative:", relative_path.as_posix())
print("Is the first path absolute?", relative_path.is_absolute())
print("Is the joined path absolute?", absolute_path.is_absolute())

```

```text
Relative: images/frame.png
Is the first path absolute? False
Is the joined path absolute? True
```

## A file makes the round trip

The array `output` already contains an image. We save it as PNG, open it again and compare the numbers.

Pillow's `Image` converts arrays into images and reads image files. `Image.fromarray(output)` uses our array as pixel data. `save` writes a PNG. `Image.open` reads the file, and `convert("RGB")` explicitly selects three channels. The source is already RGB in this experiment, so that conversion leaves its colors unchanged.

PNG stores these integer channel values losslessly. JPEG uses different coding and may change them slightly after saving; PNG is chosen here for an exact round-trip check.

The experiment uses a temporary folder. `TemporaryDirectory` creates a separate directory, and `with` defines its lifetime: leaving the block removes it. This avoids overwriting course photographs or leaving files in an unexpected working folder. The second `with` closes the opened image file.

`np.array_equal` checks that two arrays have the same shape and all the same elements. `stat().st_size` gives the PNG file size, including its supporting data. For a six-pixel picture, headers can occupy more space than the 18 bytes of colors.


```python
from tempfile import TemporaryDirectory
from PIL import Image

with TemporaryDirectory(prefix="camera-example-") as folder:
    file_path = Path(folder) / "frame.png"
    Image.fromarray(output).save(file_path)
    with Image.open(file_path) as loaded_image:
        reopened = np.array(loaded_image.convert("RGB"))
    print("File:", file_path.name)
    print("Read shape and type:", reopened.shape, reopened.dtype)
    print("Exactly the same pixels:", np.array_equal(output, reopened))
    print("Array bytes:", output.nbytes)
    print("PNG file bytes:", file_path.stat().st_size)

print("The array remains in memory:", reopened.shape)

```

```text
File: frame.png
Read shape and type: (2, 3, 3) uint8
Exactly the same pixels: True
Array bytes: 18
PNG file bytes: 84
The array remains in memory: (2, 3, 3)
```

The temporary file disappears after the block, but `reopened` is already in memory and remains available. Ordinary saved work uses an explicitly chosen permanent directory instead.

## Environment and kernel: what executes the code

**Python** is the program that understands these written instructions. A **library** adds ready-made functions: NumPy handles arrays, Pillow handles image files, and Matplotlib handles plots.

An **environment** contains a selected Python installation and libraries with particular versions. Two environments on the same computer can have different contents. Installing a library successfully in one does not make it available in the other.

A notebook **kernel** is the running process that executes cells and keeps names between them. That is why `image` exists after its creation cell. Restarting the kernel removes that name; the saved notebook still exists as a file. Restarting does not remove an image saved in a permanent directory.

`ModuleNotFoundError` at `import numpy` usually means the active Python cannot find the library. `NameError` for `image` means something different: the library may be available, but the array has not been created in this process. Installation commands and kernel selection belong in the [README](../../README.md); the distinction here is between the file, the running process and its data.


## Checking a different value

The gain is now 0.3. What happens to a maximum channel of 255 and a gray channel of 128? What is the shape of `image[1:2, 0:2, :]`?

<details>
<summary>Breakdown</summary>

For 255, $255\cdot0.3=76.5$. The chosen halfway rule rounds upward: $\lfloor76.5+0.5\rfloor=77$.

For 128, $128\cdot0.3=38.4$. Adding 0.5 gives 38.9; floor gives 38. The result remains in [0, 255].

The slice contains one row, index 1; two columns, 0 and 1; and three channels. Its shape is (1, 2, 3): two pixels and six numerical values.

</details>


```python
test_values = np.array([255, 128], dtype=np.uint8)
test_gain = 0.3
test_normalized = test_values.astype(np.float64) / 255.0
test_output = np.floor(np.clip(test_normalized * test_gain, 0, 1) * 255 + 0.5)
print("Rounded channel values:", test_output.astype(np.uint8))
print("Slice shape:", image[1:2, 0:2, :].shape)

```

```text
Rounded channel values: [77 38]
Slice shape: (1, 2, 3)
```

The small image has now completed the whole route: numbers → array → calculation → range limit → file → rereading. Every cell has an address, a type and an interpretable value. The camera will next explain how light becomes those numbers in the first place.
