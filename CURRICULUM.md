# From the Camera to Gaussian Splatting

[Русский](CURRICULUM_ru.md) · [Published lessons](README.md#available-materials) · [Interactive course](https://heinrichwirth.github.io/gaussian-splatting-course/#/en)

This is the curriculum for the next edition of the course. Preparation P01–P03, camera topics C01–C07, geometry G01–G06, estimation M01–M04, calibration and camera reconstruction R01–R09, Gaussians and rendering S01–S08, and the 30 lessons of the previous six blocks are published. The sequence below includes sections still to be written. The letter codes identify topics in the curriculum. A topic may span several lessons when its calculation or experiment needs a separate explanation.

The route starts with the camera and ends with a static and a dynamic reconstruction from an independent capture, checked against new observations and ready to view. Along the way, a photograph becomes an array of numbers, coordinates become a pixel, and several pixels constrain the shape of a scene. Each new operation appears alongside the problem that calls for it.

## How the route works

Each topic starts with a concrete observation. An interactive experiment changes one parameter, then the same case is worked through with numbers. Every formula comes with an explanation of its symbols, units, allowed values and order of operations. Code repeats the calculation. Another example changes the conditions and tests the limits of the conclusion.

The tables connect each topic to its prerequisites, experiment and saved result. “Arithmetic” means addition, subtraction, multiplication and division. Fractions, negative numbers, powers, roots, averages and other necessary operations receive an explanation before they are used. Progress to the next topic follows a check of both the calculation and its meaning in the picture.

Technical preparation P runs alongside the first introduction to the camera. Installation commands and instructions for running the experiments live in the README. The preparation section moves from arithmetic to a small script, an image array and a saved file.

[Published sections P and C](README.md#a-new-beginning-from-numbers-to-a-camera) contain calculations, interactive experiments, worked answers and real reference photographs. Continuing captures A–C are prepared separately before reconstruction.

## P. Preparing an experiment

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| P01. Numbers, fractions and units | Arithmetic | One segment is measured in meters, millimeters and fractions. Negative displacements, integer and fractional powers, and roots are introduced | A calculation with explicit units and a scale check |
| P02. A small Python program | P01 | Numbers, variables, lists, indices, conditions, loops and functions build up a calculation for several marked points | A runnable script with a clear message for invalid input |
| P03. Images, arrays and the working directory | P02 | Loading an image, array shape, rows, columns, RGB, slices and elementwise operations. A saved file is opened again | A first notebook, checked paths and dependencies, and a reproducible file |

## C. The camera and the photograph

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| C01. Light, lens, sensor and pixel | P01 | A measurement grid becomes denser. A patch of the scene is compared with sensor samples and recorded channels | An explanation of sensor size, resolution and sampling |
| C02. Focal length and field of view | C01 | One scene with different focal lengths, sensor sizes and crops | A connection between millimeters, image dimensions and the visible part of the scene |
| C03. Focus and aperture | C02 | A foreground and a background object take turns being sharp. The lens opening changes | A distinction between focal length, focus distance and depth of field |
| C04. Exposure time and sensor readout | C01 | A moving mark at different exposure times, frame rates and row readout times | A distinction between blur, missed motion and geometric distortion |
| C05. Exposure, gain and noise | C03, C04, P03 | A dark patch with different amounts of light and ISO settings. The mean, deviations and their mean square introduce variance. Noise and saturation are compared | An explanation of a bright, noisy or detail-free patch |
| C06. Color and the numbers in a file | C05 | White balance, encoding linear light as recorded RGB, range limits and a RAW/JPEG comparison | An explicit choice of color space for later comparisons |
| C07. Photographing one object | C02–C06 | A controlled series for project A changes one condition at a time. A separate series keeps the settings stable | Photographs, capture settings, a scale marker and explained defects |

## G. Image geometry

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| G01. Points, vectors and coordinate systems | P01, C02 | One object is measured from two origins. An arrow's length is calculated using squares and a root | A distinction between position, displacement and distance |
| G02. A basis and a matrix | G01, P03 | One displacement is measured along three rulers. These measurements build up the dot product and matrix multiplication | Forward and reverse transformations between simple coordinate systems |
| G03. Rotation, translation and camera pose | G02 | A circle introduces radians, sine and cosine. Rotation and translation change order. Homogeneous coordinates combine the operations | Pose matrices with checks of the reverse transformation and axis directions |
| G04. Perspective and image parameters | G03, C02 | Similar triangles, millimeters → pixels, the principal point, resizing and cropping | A world point projected into a pixel, with image-boundary checks |
| G05. From a pixel to a ray | G04 | One pixel permits different depths. A two-camera baseline changes uncertainty at the intersection | Rays in a shared coordinate system, triangulation with known cameras and scale ambiguity |
| G06. Lens distortion | G04, C03 | Radial and tangential coefficients bend a straight grid, then the distortion is corrected | Coordinates and an image that agree after correction |

## M. Estimating unknown parameters

This section comes before calibration. Fitting a camera already requires a clear error criterion and a way to change the unknown numbers.

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| M01. Measurements, residuals and loss | P03, C06, G06 | Several predicted pixels are compared with measurements. Sums, means, absolute and squared errors, tolerances and outliers are introduced | A residual map and data separated in advance for fitting, selection and evaluation |
| M02. Derivatives and gradients | M01 | A sweep of one parameter, a finite difference, a graph's slope and an update. Then two parameters change | A checkable step that reduces error, verified numerically |
| M03. The chain rule, Jacobians and autograd | M02, G02 | One parameter passes through several operations to a pixel. Partial derivatives form a table | A manual backward pass that agrees with a numerical check and PyTorch |
| M04. Systems of equations and least squares | M03, G02 | Consistent, noisy and repeated measurements. Elimination, rank, singular directions and SVD on a small matrix | A solution with explained limits and detection of unconstrained directions |

## R. From measurements to cameras and a point cloud

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| R01. Unknown focal length and principal point | G06, M04 | Known points in controlled geometry supply measurements for fitting the intrinsics | Estimated parameters checked on new points |
| R02. Camera pose from known points | R01, G03, M04 | Known 3D marks and measured pixels constrain translation and rotation. The PnP problem is introduced | An estimated pose, positive depths and a reprojection map |
| R03. Full calibration from several views | R02, G06, M03 | Tilting the target allows poses, intrinsics and distortion to be estimated together | Calibration checked at a separate target pose |
| R04. A feature and its match in another image | C07, M01 | A pixel neighborhood becomes a descriptor. A correct pair is compared with a repeated pattern and blur | Candidate matches with an explained selection criterion |
| R05. Geometric verification of matches | R04, G05, M04 | Epipolar lines, fundamental and essential matrices. The fraction of correct matches introduces the probability of a successful sample. RANSAC tests hypotheses in the presence of outliers | Verified pairs and a visible reason for rejecting a false match |
| R06. From two images to relative pose | R05, R03 | Decomposing the essential matrix, choosing a solution using depths, scale ambiguity and degenerate captures | The relative pose of two cameras with checks of the assumptions |
| R07. Tracks and multiview triangulation | R06, G05 | Several observations of a feature produce one shared point. A third view checks the prediction | A point cloud connected to the original measurements by IDs |
| R08. Refining cameras and points together | R07, R03, M03 | Bundle adjustment reduces reprojection errors. Coordinate-system freedoms are fixed, and an outlier-resistant loss is introduced | A refined scene with separate camera and geometry checks |
| R09. A complete pass through a real capture | R08, C07, P03 | Project A's open image series passes through COLMAP installation, preparation, matching, reconstruction without supplied poses, correction and export. The same input accepts a new capture | Cameras and a cloud in a consistent format, with diagnosis of a failed series |

## S. Gaussians and rendering

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| S01. One soft spot | P01, M02 | Subtraction, division, squaring and the exponential build a bell curve. The inverse operation introduces the logarithm | A function value at a chosen point and its response to center and width |
| S02. A plane, spread and covariance | S01, G02, C05 | A circle becomes an ellipse. Deviations, variance, covariance, the determinant and the inverse matrix are connected to the picture | The weight of an arbitrary pixel as the spot rotates |
| S03. Color and opacity | S02, C06 | Two layers change order. Local alpha, remaining visibility and background are followed through the calculation | A manual final-RGB calculation and a flat-scene editor |
| S04. Volume and rotation | S02, G03 | An ellipsoid, its axes and slices. Eigenvectors are connected to shape, and axis–angle rotation and quaternions receive numerical explanations | A valid 3D shape and a checkable rotation |
| S05. Projecting a 3D Gaussian | S04, G04, M03 | A Jacobian takes small displacements and covariance to the screen. The approximation is compared with exact perspective | A projected center and shape with known accuracy limits |
| S06. Depth, visibility and a complete image | S05, S03 | A scene is projected, sorted and composited. Changing the view reveals ordering errors | One renderer with a breakdown of each splat's contribution |
| S07. Color as a function of viewing direction | S06, G02, M04 | A function basis is introduced through coefficient fitting. Averaging over directions progresses from a sum to an integral before normalization. SH degree increases, and new cameras check the color | Directional color with explained coefficients and overfitting |
| S08. A pixel with finite area | S07, C01 | A tiny footprint moves between samples. Point sampling, averaging and filtering are compared | An explanation of flicker, smoothing and changes of scale |

## L. Training a scene

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| L01. An image made of trainable spots | S03, M03 | Manual adjustment becomes 2D-scene training. Initialization, splat count and step size are investigated | A fitted image that has been saved and reopened |
| L02. Several cameras and shared geometry | L01, S06, R09 | The point cloud supplies centers and initial widths through distances to neighbors. Shared parameters explain several photographs. The exponential, sigmoid and normalization keep values valid | Trainable geometry, color and opacity with a gradient check |
| L03. Adam and training state | L02, M02 | A sequence of gradients updates two averages, the initial-bias correction and a parameter. Parameter groups and learning-rate schedules are compared | A reproducible Adam step and resumption from a checkpoint |
| L04. Image loss and directional color | L03, S07, S02 | L1, MSE and SSIM are worked through numerically and enabled in turn. SH degree and observation selection change the result | Comparable runs on one capture with held-out views |
| L05. Changing the number of Gaussians | L04 | Accumulated screen-space gradients, cloning, splitting, pruning and opacity resets change the scene | Training that keeps parameters and optimizer state consistent after topology changes |
| L06. Fast rendering and the backward pass | L05, S08 | Tiles, bounds, sorting, early termination and GPU processing are compared with the readable CPU version | Checks of accuracy, gradients, memory and time on identical inputs |
| L07. One complete static trainer | L06 | Geometry, SH, density changes and losses join one run. Each addition is compared with the preceding version | A full training sequence with recorded settings and reproducible intermediate scenes |

## T. An independent static reconstruction

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| T01. From an environment to a viewer | L07, P03 | Project A passes through a clean installation of the CPU experiments and selected GPU implementation, training, export and viewing. Formats and parameters are checked | A repeatable static scene, hardware requirements and expected files |
| T02. A more complex capture | T01 | Project B adds depth, background, occlusion and fine details. Data, camera, model and renderer are investigated in turn | A reconstruction of a new scene with explained artifacts |
| T03. Measuring quality and cost | T02, M01, L06 | PSNR is derived through the logarithm and SSIM is reused. Memory, time and quality are measured on shared data | A report by camera and along a path, saved for compression comparisons |

## D. Time, motion and learned deformation

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| D01. Time and several cameras | T01, C04 | Camera and subject move independently. A timing offset between cameras and occlusion change the observations | A synchronized-capture protocol for project C and splits across time and cameras |
| D02. A trajectory and a persistent element | D01, M04 | A line, a parabola, interpolation and extrapolation are compared against marks. Identical appearance can hide different identities | A checkable simple trajectory and its ambiguities |
| D03. A small neural network | L03, M03 | A weighted sum, a bias and a nonlinearity receive numerical forward and backward passes | A trained network checked against a manual update |
| D04. Features and interpolation | D03, G02 | A value is read between grid nodes, then its gradient returns to those nodes. Resolution and coordinate normalization change | Trainable features with explained interpolation |
| D05. A canonical scene and a deformation field | D04, S04, S06 | A decoder changes the canonical scene's centers, rotations and scales. RGB error updates the network and Gaussians | A small deforming scene trained from images |
| D06. Dynamic 3D Gaussians | D02, L07, D01 | Neighborhoods, local rigidity and consistent rotations receive calculations, gradients and a shared RGB training loop | A reproducible implementation with persistent elements and a comparison of its constraints |
| D07. 4D-GS | D05, L07 | Six planes, several resolutions, a decoder and regularization are enabled in sequence within shared training | A reproducible 4D-GS implementation with explained forward and backward passes |
| D08. Reconstructing real motion | D06, D07, R09 | Project C's source RGB recordings pass through synchronization, camera estimation, initialization and training of the selected models | A dynamic scene checked at a new time, a new viewpoint and their combination |
| D09. Comparing dynamic models | D08, T03 | Blur, correspondence errors, flicker and extrapolation limits are examined separately. Convolution, feature maps and a fixed pretrained network are introduced before the LPIPS calculation and its preprocessing | A common comparison protocol for motion, images and computational cost |

## Q. Size, speed and the final project

| Code and topic | Already understood | Experiment | What it produces |
|---|---|---|---|
| Q01. What takes up memory and file space | T03, D09 | Bits, bytes, floats, arrays, file structure, gradients and optimizer state are counted separately | A cost breakdown of the complete static and dynamic models |
| Q02. Quantization and coding | Q01 | Range, step size, rounding, sign and number reconstruction produce measurable error. Repetitions are encoded and decoded | An actual binary package with a round-trip check |
| Q03. Compressing a static scene | Q02, L07 | Pruning, geometry precision and SH coefficients are compared on independently reconstructed A and B | Several versions of a complete scene with measured losses |
| Q04. Compressing a dynamic scene | Q02, D09 | Temporal anchors and residuals are applied to centers, rotations, shape and appearance. Features and decoder weights are packaged separately | Packages for both studied dynamic models, checked at intermediate times |
| Q05. Choosing under constraints | Q03, Q04, T03 | Size, memory and time limits select candidates. Unpacking, loading and viewing are measured separately | A reproducible choice using an independent model and another machine |
| Q06. An independent repeat of the whole route | Q05 | A new capture passes through preparation, reconstruction, evaluation and packaging using the course materials | A complete project with source data, settings, a model and a report |

## Where the mathematics first appears

| Concept | First explanation | Used later in |
|---|---|---|
| Fractions, units, signs, powers and roots | P01 | Exposure, pixels, lengths and scale |
| Means, deviations and measurement variance | C05 | Errors M01, covariance S02 and SSIM L04 |
| Linear light and brightness encoding | C06 | Compositing S03 and image comparison L04 |
| Vectors, dot products, matrices and bases | G01–G02 | Pose G03, systems M04 and shape S02 |
| Radians, sine, cosine and inverse rotation | G03 | Calibration R02–R03 and quaternions S04 |
| Residuals, tolerance, selection and independent evaluation | M01 | Cameras R01–R09, training L and dynamics D |
| Derivatives, gradients, the chain rule and Jacobians | M02–M03 | Cameras R, projection S05 and training L |
| Least squares, rank and SVD | M04 | Calibration R, the essential matrix R06 and SH S07 |
| Fraction of correct observations and sampling probability | R05 | RANSAC and assessing the reliability of matches |
| Exponentials and logarithms | S01 | Parameter constraints L02 and PSNR T03 |
| Inverse matrices | G02 | Pose G03, calibration R03 and shape S02 |
| Determinants and orientation | R03 | Covariance S02 and volume S04 |
| Covariance | S02 | Volume S04, projection S05 and SSIM L04 |
| Eigenvectors, axis–angle rotation and quaternions | S04 | Shape and dynamic rotation |
| Function bases, integration over directions and spherical harmonics | S07 | Color L04, memory Q01 and compression Q03 |
| Adam's two averages and initial-bias correction | L03 | Full training L07 and neural networks D03 |
| Networks, nonlinearities and feature learning | D03–D04 | Deformation D05–D07 and LPIPS D09 |
| Convolution, feature maps and a fixed pretrained network | D09 | Perceptual error through LPIPS in evaluation and compression comparisons |

Notation is also introduced in order within each topic. For example, the matrix in R06 comes after the small SVD calculation in M04. SH in S07 starts with a set of simple functions and fitting their coefficients. A method's name and implementation link accompany the mechanism already worked through.

## Three projects that continue through the course

Project A includes an open NVIDIA image series under CC BY 4.0: 21 photographs of a sculpture, 20 for reconstruction and one for independent evaluation. The processed JPEGs are accompanied by a PINHOLE model, but the exact rectification procedure is not documented. Poses and the cloud are reconstructed again without the numerical values of the supplied calibration. Captures B and C remain part of the material-preparation plan. Before an associated experiment is published, its source data, redistribution terms, device information and processing history will be included. A synthetic scene provides a known answer for checking a formula. A real capture tests work with measurements.

| Project | Scene and input data | Route and result passed onward | Transfer check |
|---|---|---|---|
| A. A sculpture from several sides | Open Nikon series from struktur28_auto. Geometry uses 20 images; DSC_4040 is held out. The surface has highlights and physical scale is unknown. Image provenance and processing are recorded in the [data description](data/sfm-example/README.md) | C07 → R09 → L07 → T01 → Q03. Capture plan and source images → estimated intrinsics, poses and tracks → Gaussians and a checkpoint → a viewable model → compressed versions | A matte object with nonrepeating texture, different distances and resolution. C07's mug plan remains an example of preparing another scene; a scale marker can establish physical units |
| B. A desk with several objects | A static scene with near and far layers, a thin feature, occlusion and part of the background. Areas prone to highlights or weak texture are marked in advance | T02 → T03 → Q03 → Q05. A new set of photographs uses the same loader and trainer. The model, viewing path and complete report are saved | The same quality and memory constraints are applied to an independently captured scene. Explanations of errors are checked by region |
| C. A moving textured ribbon above a stationary support | A short recording with a return motion, bending and occlusion. At least three synchronized calibrated views. For two cameras, time is split between training, setting selection and final evaluation. The third camera is held out entirely for final evaluation | D01 → D08 → D09 → Q04 → Q05. RGB and timestamps → checked cameras and initialization from training data → a dynamic model → a package containing its motion | A different amplitude, duration and pace. Separate checks of a new time, a new camera and their combination |

C can use an independently recorded multiview capture or an open dataset with suitable observations and permitted redistribution. Before D01 is published, the selected dataset must provide synchronized RGB, calibration information, an initial static segment or reproducible initialization, and an independent view. Gaussian coordinates and identities will be found during reconstruction. Manual marks are used in the separate small experiment D02.

The frame list for C defines nonoverlapping time intervals for training, setting selection and final evaluation in advance. Validation intervals from the two available cameras help select settings. The entirely held-out third camera participates only in final measurements. This preserves the distinct meaning of three checks — a new time with familiar cameras, a new view at a familiar time, and a new view at a new time.

The earlier nine-image, low-resolution dataset of the same sculpture remains in the old lessons, with supplied calibration. The new project A includes more viewpoints and reconstructs cameras from scratch. These two results cannot be mixed without a coordinate transformation and projection checks. [Earlier data and provenance](data/photographic-example/README.md)

## What passes between project stages

| Transition | What is saved | What is checked on reading |
|---|---|---|
| Capture → geometry | Source images or video, names, resolution, time, camera settings, license and transformation history | Dimensions, frame order, time units and the file associated with each measurement |
| Geometry → training | Lens model, poses, units, axes, initial cloud and tracks, data splits | Reprojection of measured points, depth sign and changes to intrinsics after cropping or resizing |
| Training → viewing | Complete Gaussian parameters, color coefficients, render settings and format version | The same view before saving and after reading |
| Training → resumption | Model and optimizer parameters, step, random state, settings and dependency versions | State restoration and explainable reproducibility of the next step |
| Dynamics → packaging | Canonical scene, duration, motion parameters or learned features and decoder | Consistent time, shape, rotation and color between anchor frames |
| Model → comparison report | Original model, candidates, constraints, evaluation data, device and measurement method | Identical cameras and pixels, actual file bytes and separate operation timings |

Data is split before fitting. The training portion changes parameters, the validation portion helps choose settings, and independent evaluation follows selection. Dynamic splits account for both time and cameras. The observations used for calibration are documented separately. A known evaluation-camera pose is a condition of rendering. Its RGB and subject tracks do not add to the training geometry.

## How the published lessons fit

The numbers in this table refer to the current 30 lessons. Links lead to available texts. New curriculum codes connect them with future sections. A new section's readiness is checked across its complete sequence of experiments.

| Available material | Place in the new curriculum | What is connected or added |
|---|---|---|
| [01–05. Shape and color](lessons/en/lesson-01-en.md) | S01–S03, introduction to a scene in S06 | Connections to camera C, color processing and shared geometry |
| [06–08. Error and gradients](lessons/en/lesson-06-en.md) | M01–M03, L01 | Early calibration examples, systems M04 and complete Adam L03 |
| [09. A trainable image](lessons/en/lesson-09-en.md) | L01 | Continuation in the shared 3D trainer |
| [10–11. Coordinates and perspective](lessons/en/lesson-10-en.md) | G01–G05 | Estimating an unknown camera, distortion and calibration |
| [12–15. Volume, projection and color](lessons/en/lesson-12-en.md) | S04–S08 | The full selected SH degree, filtering and a shared implementation |
| [16–18. Training, density and speed](lessons/en/lesson-16-en.md) | L02–L07 | Unified training, optimizer state and backward-pass checks |
| [19. Photographs and COLMAP](lessons/en/lesson-19-en.md) | R01–R09 | Estimating unknown cameras, small calculations of the mechanisms and a complete pass |
| [20–21. Scene and evaluation](lessons/en/lesson-20-en.md) | T01–T03 | A clean installation, complete formats and repetition on another capture |
| [22–24. Motion and correspondences](lessons/en/lesson-22-en.md) | D01–D02, D06 | Synchronized RGB, full joint fitting and motion constraints |
| [25–26. Deformation](lessons/en/lesson-25-en.md) | D03–D08 | A network, feature learning and reconstruction from a real recording |
| [27–30. Size and compression](lessons/en/lesson-27-en.md) | Q01–Q06 | SH, dynamic shape and rotation, packaging a deformation field and independently supplied models |

## When a section is ready

A published section has Russian and English versions with the same content. The numerical calculation, picture and code describe one experiment. Each formula explains its symbols, units, operations, substitution and connection to the result. A simplification comes with an example of where it begins to fail.

A reproducible experiment includes input data, dependencies, settings and an expected result. A separate check changes the scene or conditions. The saved result is read by the next section. An independent review follows the complete transition through the published materials and checks whether the cause of an intentionally introduced error can be found.

Before release, calculations, formulas and answers on GitHub, website controls, narrow-screen layout, links and agreement between languages are checked. Projects record the working device, versions, data provenance and differences explained by randomness or timing measurement.

The final check Q06 follows the whole route on new data. Its materials include the source capture, camera parameters, reconstruction, training, viewing, evaluation and compression. That is what establishes the completeness of the course.
