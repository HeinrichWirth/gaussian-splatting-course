# Gaussian Splatting Course

**[Open the interactive course](https://heinrichwirth.github.io/gaussian-splatting-course/#/en)** · [Русский](https://heinrichwirth.github.io/gaussian-splatting-course/#/ru)

The site now has 74 lessons. The revised route starts with numbers and a camera, passes through calibration and reconstruction, and reaches a complete static Gaussian trainer. Sections S and L connect the forward image, gradients, Adam, directional color and changes in splat membership. The 30 lessons of the earlier six blocks remain available; the revised end-to-end GPU projects and advanced sections are still being developed. Each experiment has expandable code.

[The revised curriculum](CURRICULUM.md) starts with a physical camera and its settings, then connects a personal capture to camera recovery, full static and dynamic reconstruction, and optimization. It specifies the prerequisites, experiments and verifiable outputs of the planned topics.

[Website source and local setup](site/README.md)


---

![Poster](assets/Poster.jpg)

---

**[🇷🇺 Русский](README_ru.md)**

## What This Is
Gaussian Splatting reconstructs a representation of a 3D scene from photographs and produces images from new viewpoints. Quality depends on the observations; surfaces absent from every input photo cannot be reliably recovered. The 2023 3DGS method enabled high-quality real-time rendering of such scenes on suitable hardware.

This course explains how it works. From the inside. From the math of a single element to running it on a GPU.

---

## Why I Made This

I started learning Gaussian Splatting and quickly realized: I can't freely read the papers. Too much math, too few examples. I need analogies, concrete numbers, code — not half-page formulas with no explanation of what they mean.

A free course that would take me from zero to understanding — I couldn't find one. In the paid segment, literally a couple of courses of questionable quality. So I started building my own. The kind that would make sense to me from day one. I dig into the topic, test it through examples, structure it, and write it up.

The course grows with me.

---

## Who This Is For

Engineers, enthusiasts, and anyone who writes code and wants to understand how this works.

I'm not a mathematician. I'm a CV/3D engineer.

---

## Prerequisites

- **Python** — the preparation section introduces variables, functions, loops, and image arrays through a small working program.
- **PyTorch** — not needed for the preparation and camera experiments. Tensors, autograd, and training appear later, with examples.
- **Math** — ordinary arithmetic is enough to start. Vectors, matrices, derivatives, and other necessary concepts are introduced before use, with pictures and concrete numbers.

Section P begins with ordinary arithmetic and ends with a small script, an image array and a saved result. Setup commands appear below under “Running the experiments”.

---

## How Learning Works

**Visual result → hands-on experiment → concrete numbers → math step by step → code → understanding check.**

We first look at the result and try changing it. Then we investigate why it changes. The math explains behavior we have already observed.

Every formula we use is taken apart:

1. What problem it solves and where it comes from.
2. How to read every symbol; the inputs and outputs, their dimensions, and their valid ranges.
3. Why each operation is needed and the order in which it is performed.
4. A complete numerical calculation, without skipped intermediate steps.
5. What the result means on a graph, in an image, or in a scene.
6. How changing one parameter affects the result and what happens at boundary cases.
7. How each step maps to code.

New concepts — the exponential, variance, an inverse matrix, a derivative, a Jacobian — receive their own explanation before appearing in a larger formula. We check analogies against numbers and show their limits. Simplifications and approximations are identified explicitly.

Every lesson includes an interactive experiment or runnable example with adjustable parameters. In the closing exercise, we predict a change in the image, test the prediction, and explain the result.

---

## A new beginning: from numbers to a camera

| Topic | Text and calculations | Interactive |
|---|---|---|
| Numbers become measurements | [Read](lessons/en/prep-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/prep-01) |
| A small program | [Read](lessons/en/prep-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/prep-02) |
| An image as an array | [Read](lessons/en/prep-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/prep-03) |
| Light becomes a pixel | [Read](lessons/en/camera-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-01) |
| What fits in the frame | [Read](lessons/en/camera-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-02) |
| Where the image is sharp | [Read](lessons/en/camera-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-03) |
| How long an image takes | [Read](lessons/en/camera-04-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-04) |
| Light, gain and noise | [Read](lessons/en/camera-05-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-05) |
| Color passes through numbers | [Read](lessons/en/camera-06-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-06) |
| A capture that can be explained | [Read](lessons/en/camera-07-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/camera-07) |

Real photographs accompany the lens, exposure, noise and color models. [Sources, licenses and comparison limits](data/camera-examples/README.md). These reference series do not form one reconstruction capture.

## Geometry, estimation and calibration

| Topic | Text and calculations | Interactive |
|---|---|---|
| A point and its coordinates | [Read](lessons/en/geometry-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/geometry-01) |
| Axes become a matrix | [Read](lessons/en/geometry-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/geometry-02) |
| The camera rotates | [Read](lessons/en/geometry-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/geometry-03) |
| Coordinates become pixels | [Read](lessons/en/geometry-04-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/geometry-04) |
| A pixel defines a ray | [Read](lessons/en/geometry-05-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/geometry-05) |
| A straight line bends | [Read](lessons/en/geometry-06-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/geometry-06) |
| Prediction differs from the image | [Read](lessons/en/estimation-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/estimation-01) |
| The error suggests a move | [Read](lessons/en/estimation-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/estimation-02) |
| A derivative passes through the camera | [Read](lessons/en/estimation-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/estimation-03) |
| Several unknowns at once | [Read](lessons/en/estimation-04-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/estimation-04) |
| An unknown focal length | [Read](lessons/en/calibration-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/calibration-01) |
| Where the camera was | [Read](lessons/en/calibration-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/calibration-02) |
| Calibration from several images | [Read](lessons/en/calibration-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/calibration-03) |

An open series of 13 photographs supplies the camera measurements. Separate views and separate corners test the resulting calibration. [Original photographs, data split and limits](data/calibration-example/README.md).

## From photographs to cameras and a cloud

| Topic | Text and calculations | Interactive |
|---|---|---|
| R04. One feature in two photographs | [Read](lessons/en/sfm-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/sfm-01) |
| R05. Geometric verification of matches | [Read](lessons/en/sfm-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/sfm-02) |
| R06. Two photographs locate cameras | [Read](lessons/en/sfm-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/sfm-03) |
| R07. Observations become tracks | [Read](lessons/en/sfm-04-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/sfm-04) |
| R08. Cameras and a cloud refine together | [Read](lessons/en/sfm-05-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/sfm-05) |
| R09. Photographs go through COLMAP | [Read](lessons/en/sfm-06-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/sfm-06) |

Project A uses an open series of 21 sculpture photographs. Twenty images reconstruct cameras from scratch; one remains for separate evaluation. A shortened series shows the effect of insufficient overlap. [Photographs, license and results](data/sfm-example/README.md).

## Gaussians and rendering

From a soft curve to the calculation of any pixel. S06 carries R09 cameras and points into an untrained preview and saves the scene as JSON. S07 adds directional color; S08 compares a center sample with an area average.

| Topic | Reading on GitHub | Interactive |
|---|---|---|
| S01. A soft spot from a few operations | [Read](lessons/en/render-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-01) |
| S02. A footprint in four numbers | [Read](lessons/en/render-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-02) |
| S03. Color passes through layers | [Read](lessons/en/render-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-03) |
| S04. A splat gains volume | [Read](lessons/en/render-04-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-04) |
| S05. A volume leaves a screen footprint | [Read](lessons/en/render-05-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-05) |
| S06. A scene becomes a pixel | [Read](lessons/en/render-06-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-06) |
| S07. Color depends on direction | [Read](lessons/en/render-07-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-07) |
| S08. A pixel has an area | [Read](lessons/en/render-08-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/render-08) |

## Static-scene learning

The same photographs pass through nine controlled training runs. Saved scenes, actual loss curves, checkpoint continuation and CPU/GPU measurements accompany the derivations.

| Topic | Reading on GitHub | Interactive |
|---|---|---|
| L01. An image fits its splats | [Read](lessons/en/learning-01-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-01) |
| L02. Several photographs change one scene | [Read](lessons/en/learning-02-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-02) |
| L03. Adam remembers earlier steps | [Read](lessons/en/learning-03-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-03) |
| L04. Loss and directional color | [Read](lessons/en/learning-04-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-04) |
| L05. The scene changes its membership | [Read](lessons/en/learning-05-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-05) |
| L06. The renderer does less work | [Read](lessons/en/learning-06-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-06) |
| L07. One complete training loop | [Read](lessons/en/learning-07-en.md) | [Experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/learning-07) |

## Available Materials

| Lesson | Reading on GitHub | Practice in Jupyter |
|---|---|---|
| 01 | [What Gaussian Splatting Is and What Problem It Solves](lessons/en/lesson-01-en.md) | [Scene exploration notebook](notebooks/en/lesson-01.ipynb) |
| 02 | [One Gaussian on a Line: Taking Apart the Bell Curve](lessons/en/lesson-02-en.md) | [Graphs and calculations notebook](notebooks/en/lesson-02.ipynb) |
| 03 | [A Gaussian on a Plane: From a Bell Curve to a Spot](lessons/en/lesson-03-en.md) | [Heatmap, hill, and slices of one spot](notebooks/en/lesson-03.ipynb) |
| 04 | [Shape and Rotation: Why We Need a Covariance Matrix](lessons/en/lesson-04-en.md) | [Ellipse rotation and matrix calculations](notebooks/en/lesson-04.ipynb) |
| 05 | [Several Spots: Color, Opacity, and Overlap](lessons/en/lesson-05-en.md) | [Color blending and a Gaussian editor](notebooks/en/lesson-05.ipynb) |
| 06 | [Measuring Image Error](lessons/en/lesson-06-en.md) | [Difference maps and MAE/MSE calculations](notebooks/en/lesson-06.ipynb) |
| 07 | [Derivatives and Gradients: Which Way to Move a Parameter](lessons/en/lesson-07-en.md) | [Loss slopes and step size](notebooks/en/lesson-07.ipynb) |
| 08 | [Automatic Differentiation and the First Training Loop](lessons/en/lesson-08-en.md) | [The chain rule and training with PyTorch](notebooks/en/lesson-08.ipynb) |
| 09 | [Reconstructing an Image with Gaussians](lessons/en/lesson-09-en.md) | [Training, comparison, and saving a scene](notebooks/en/lesson-09.ipynb) |
| 10 | [Coordinates and Transformations in 3D](lessons/en/lesson-10-en.md) | [Experiment and calculations](notebooks/en/lesson-10.ipynb) |
| 11 | [How a Camera and Perspective Work](lessons/en/lesson-11-en.md) | [Experiment and calculations](notebooks/en/lesson-11.ipynb) |
| 12 | [A Gaussian in 3D: Shape, Scale, and Rotation](lessons/en/lesson-12-en.md) | [Experiment and calculations](notebooks/en/lesson-12.ipynb) |
| 13 | [Projecting a Gaussian: From a Volume to a Spot](lessons/en/lesson-13-en.md) | [Experiment and calculations](notebooks/en/lesson-13.ipynb) |
| 14 | [Rendering a Scene: Depth, Visibility, and Blending](lessons/en/lesson-14-en.md) | [Experiment and calculations](notebooks/en/lesson-14.ipynb) |
| 15 | [Why Color Changes with Viewing Direction](lessons/en/lesson-15-en.md) | [Experiment and calculations](notebooks/en/lesson-15.ipynb) |
| 16 | [Training a 3D Scene from Multiple Images](lessons/en/lesson-16-en.md) | [Experiment and calculations](notebooks/en/lesson-16.ipynb) |
| 17 | [How the Model Changes the Number of Gaussians](lessons/en/lesson-17-en.md) | [Experiment and calculations](notebooks/en/lesson-17.ipynb) |
| 18 | [The Original Paper and the Fast Implementation](lessons/en/lesson-18-en.md) | [Experiment and calculations](notebooks/en/lesson-18.ipynb) |
| 19 | [Preparing Data: Capture, Cameras, and COLMAP](lessons/en/lesson-19-en.md) | [Experiment and calculations](notebooks/en/lesson-19.ipynb) |
| 20 | [A First Captured Scene](lessons/en/lesson-20-en.md) | [Experiment and calculations](notebooks/en/lesson-20.ipynb) |
| 21 | [Evaluating Quality and Diagnosing Artifacts](lessons/en/lesson-21-en.md) | [Experiment and calculations](notebooks/en/lesson-21.ipynb) |
| 22 | [What Changes When a Scene Moves](lessons/en/lesson-22-en.md) | [Experiment and calculations](notebooks/en/lesson-22.ipynb) |
| 23 | [One Gaussian over Time](lessons/en/lesson-23-en.md) | [Experiment and calculations](notebooks/en/lesson-23.ipynb) |
| 24 | [Persistent Gaussians: Dynamic 3D Gaussians](lessons/en/lesson-24-en.md) | [Experiment and calculations](notebooks/en/lesson-24.ipynb) |
| 25 | [A Canonical Scene and Its Deformation: 4D-GS](lessons/en/lesson-25-en.md) | [Experiment and calculations](notebooks/en/lesson-25.ipynb) |
| 26 | [Building a Simple Dynamic Model](lessons/en/lesson-26-en.md) | [Experiment and calculations](notebooks/en/lesson-26.ipynb) |
| 27 | [Where File Size and Memory Use Come From](lessons/en/lesson-27-en.md) | [Experiment and calculations](notebooks/en/lesson-27.ipynb) |
| 28 | [Compressing a Static Scene](lessons/en/lesson-28-en.md) | [Experiment and calculations](notebooks/en/lesson-28.ipynb) |
| 29 | [Compressing Dynamics](lessons/en/lesson-29-en.md) | [Experiment and calculations](notebooks/en/lesson-29.ipynb) |
| 30 | [Final Experiment: Choosing a Method for a Task](lessons/en/lesson-30-en.md) | [Experiment and calculations](notebooks/en/lesson-30.ipynb) |

The notebooks contain the full lessons, code, figures, and interactive exercises. The reading versions preserve the text, code, and static results. GitHub shows the saved results; the interactive experiments run in Jupyter.

The first block takes us from one bell curve to a small image. The lesson 5 editor supports adding and removing spots, moving them, changing their sizes, rotation, color, and opacity, and reordering the layers. Scenes can be saved as JSON and loaded again: block 2 adjusts these parameters automatically. A trained scene from lesson 9 uses the same file format and opens in the lesson 5 editor.

Lessons 19–21 include [nine calibrated photographs of a sculpture](data/photographic-example/README.md). Eight views provide the training images. The ninth shows how the scene looks from a held-out camera. The lessons also cover preparing personal photographs in COLMAP and running the full CUDA implementation separately.

In the [motion block](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/22), time and camera have separate controls. The [final experiment](https://heinrichwirth.github.io/gaussian-splatting-course/#/en/30) saves comparison settings to a file. The [saved CPU run](data/codec-study/reference.json) records the size and timing of each version. Timing depends on the machine. This command replays the comparison.

```sh
python scripts/benchmark_codecs.py --settings data/codec-study/settings.json --output codec-study-result/report.json
```

### Running the Experiments

The examples run from a downloaded and extracted copy of the entire repository: the notebooks need the calculation and plotting modules in the course folder. Preparation, camera capture and the five lessons in the first Gaussian block require only a CPU and Python 3.11 or newer; no GPU, PyTorch, or external-service accounts. Internet access is needed for the initial dependency installation and optional research links.

The commands run in a terminal opened in the course folder. The first creates a separate environment:

```text
python -m venv .venv
```

In Windows PowerShell, these commands install the dependencies in that environment and start JupyterLab:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux, the equivalent commands are:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

M03 introduces PyTorch; the earlier lesson 8 continues with Gaussian training. All six blocks run on a CPU with the additional training dependencies. The Windows PowerShell command before starting Jupyter is:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-calibration.txt
```

On macOS and Linux, the Python path in this command is `.venv/bin/python`. A CPU-only PyTorch build for Windows and Linux is available through the [official PyTorch installation guide](https://pytorch.org/get-started/locally/). Only `torch` is needed, without `torchvision` or `torchaudio`.

The website runs its calculations in the browser, so its experiments need no Python installation. Expandable code sections preserve the notebook examples; PyTorch training runs in Jupyter.

With an existing Anaconda setup, the dependencies can be installed in the selected environment and Jupyter launched from there. The server and Python kernel use the environment containing those dependencies.

The course begins at `notebooks/en/prep-01.ipynb`, continues through `prep-03`, then `camera-01` to `camera-07`. The Gaussian sequence starts at `lesson-01`. In an open notebook, **Kernel → Restart Kernel and Run All Cells** restarts the kernel and runs every cell in order. Once execution finishes, the figures and parameter controls are ready. The reset button restores the initial settings where an experiment provides one.

Text such as `VBox(...)` instead of sliders usually means widget support has not loaded. In that case, we check the `ipywidgets` installation in the kernel environment and restart Jupyter. **Shift+Enter** runs one cell and moves to the next.

Lesson text is edited in the notebooks. Running `python scripts/build_lessons.py` executes the 60 notebooks in the six Gaussian blocks and updates the Markdown versions and figures. `python scripts/build_lessons.py --chapter prep` builds the six preparation notebooks; `python scripts/build_lessons.py --chapter camera` builds the fourteen camera notebooks. The `--lessons` option selects lesson numbers within a chapter. The `--languages ru` and `--languages en` options select one language.

Geometry, estimation, calibration, reconstruction, rendering and training are built with `--chapter geometry`, `--chapter estimation`, `--chapter calibration`, `--chapter sfm`, `--chapter render` and `--chapter learning`. There are 148 published notebooks, 74 per language. [Reproduction from original photographs](data/calibration-example/README.md) saves a separate camera file.

---

### Reconstructing the photographic project

The full reconstruction uses COLMAP through its pinned Python package, PyCOLMAP 4.2.1, on CPU. The command starts from photographs, estimates cameras and points, refines them and exports a scene. It does not read the previously supplied poses. From the course root in the same Python environment:

```sh
python -m pip install -r requirements-sfm.txt
python scripts/reconstruct_sfm.py --images data/sfm-example/images --config data/sfm-example/config.json --output sfm-result
```

`sfm-result/scene.json` contains cameras, points and their image observations. `report.json` records feature counts, verified pairs, registered views, reprojection errors and the held-out evaluation. `sparse/0/` contains COLMAP's model; `undistorted/` contains rectified training images and their matching camera model. The R09 viewer accepts `scene.json` and displays its geometry. A new image directory uses the same command with its own options file; the example's held-out filename belongs only to this dataset.

`--stop-after features`, `matching`, `mapping` or `undistortion` exposes an intermediate stage. Repeating the command continues from saved stages when image hashes, settings and software version match. Changed inputs require a new output directory. A partial reconstruction returns a diagnostic report and a nonzero exit code. A small pixel error alone is not treated as a complete reconstruction.

The processed JPEGs are accompanied by a PINHOLE model, so the example uses `SIMPLE_PINHOLE`; the exact rectification procedure is not documented. Original lens photographs need a suitable distortion model or a compatible calibration from R03. `--calibration` accepts that camera file; `--capture-plan` preserves capture-plan provenance. A plan with status `planned` remains a plan and is not presented as measured camera metadata.

### Static-scene training

The CPU environment uses `requirements-training.txt`. From the repository root, the full L07 model and the nine-run comparison are reproduced with:

```sh
python scripts/train_static.py --output static-training-result/full
python scripts/train_static.py --study --output static-training-result/study
```

The shared [configuration](data/static-training-example/config.json) fixes the images, 17/3/1 RGB split, 80×53 targets, initialization, trainable groups and 600-update budget. Paths in the data settings resolve from the repository root; absolute paths also work for another capture. The loader accepts R09 `gs-course-sfm-v1`, undistorted images with matching hashes and an optional matching held-out pose report. Validation names belong to the chosen capture. Initial colors use only training-view observations.

Each run saves `scene.json`, `checkpoint.json`, `report.json` and intermediate `scene-NNNN.json` files. The scene opens in S06. The checkpoint also contains raw parameters, Adam moments, density statistics and exact continuation state. A partial run and its continuation keep the original total schedule:

```sh
python scripts/train_static.py --stop-at 300 --output static-training-result/partial
python scripts/train_static.py --resume static-training-result/partial/checkpoint.json --output static-training-result/continued
```

Continuation verifies data, code and configuration fingerprints, and copies prior scene snapshots with hash checks. An existing output containing another run is rejected. The isolated clone/split/prune/reset comparison starts from the same trained checkpoint:

```sh
python scripts/study_static_interventions.py --checkpoint static-training-result/full/checkpoint.json --output static-training-result/interventions
```

L06 measures the same forward and backward calculation on different devices. GPU runs use an appropriate PyTorch build from the official [CUDA/CPU installation guide](https://pytorch.org/get-started/locally/) or [Intel XPU guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html). The published Intel measurements use float32; GPU support for float64 is not assumed.

```sh
python scripts/benchmark_static_render.py --device cpu --output static-training-result/cpu.json
python scripts/benchmark_static_render.py --device xpu --output static-training-result/xpu.json
```

`--device cuda` selects CUDA. `--backend tiled` adds the explicit support cutoff and early-exit experiment; `--full-support --early-threshold 0` removes those approximations. An unavailable device returns an error, never a silent CPU fallback. These are readable PyTorch implementations, not a fused production rasterizer. Timings, memory scopes, image and gradient discrepancies are recorded in JSON. [Published data and results](data/static-training-example/README.md) describe the limits of the comparison.

## Curriculum

[Detailed curriculum in English](CURRICULUM.md) · [Программа на русском](CURRICULUM_ru.md)

The next edition starts with the camera. A photograph carries the story from capture settings and pixel measurements to a reconstructed scene. Each mathematical tool appears before its first use.

| Section | Route |
|---|---|
| P. Preparation | Arithmetic, Python, images, the environment and saving an experiment |
| C. Camera and photograph | Sensor, lens, focus, shutter speed, aperture, ISO, noise and color |
| G. Geometry | Coordinates, matrices, pose, perspective, the inverse ray and distortion |
| M. Parameter estimation | Error, derivatives, gradients, the chain rule, autograd, systems and least squares |
| R. Reconstruction | Calibration, matches, poses, triangulation, joint refinement and COLMAP |
| S. Gaussians and images | Shape, projection, visibility, compositing, directional color and filtering |
| L. Scene training | Initialization, Adam, losses, SH, density changes and GPU rendering |
| T. Static project | Full setup, a personal capture, training, viewing and evaluation |
| D. Motion | Synchronized video, networks, trainable features, Dynamic 3D Gaussians and 4D-GS |
| Q. Optimization and final project | Complete models, real files, compression, speed and an independent repeat |

Three continuing projects connect the sections. Project A currently uses the open sculpture capture; C07's mug plan remains preparation for another scene. A desk capture will add depth, occlusion and fine detail. Synchronized recordings of a moving textured ribbon will supply observations for dynamic training. The inputs and handoffs for those later captures are specified; they are not presented as completed datasets.

In the detailed curriculum, each topic has prerequisites, an observable experiment and a reproducible output. Separate tables track the first introduction of mathematics, the files passed between projects and the role of existing lessons. New topics will be published as they are completed. The available lessons are listed above.

---

## How to Go Through This

The lessons follow a sequence, with examples to run along the way. Each block builds on the previous one and ends with a working result.

Understanding a formula starts with its meaning. If a symbol or operation is unclear, we return to concrete numbers and the image, work through the missing step, and then continue.

We change one parameter at a time at first: we predict what will happen, test it, and explain any difference from our expectations. Then we combine changes. Intermediate results give us a record for comparing quality, speed, and size.

---

## Author

**Heinrich Wirth**

[@wirth_heinrich](https://x.com/wirth_heinrich)

---

## License

Code and original text: MIT. Third-party photographs retain the licenses listed in the [camera data documentation](data/camera-examples/README.md), [calibration data documentation](data/calibration-example/README.md) and [SfM photograph licence](data/sfm-example/LICENSE.md).
