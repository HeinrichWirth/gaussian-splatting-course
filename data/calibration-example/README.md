# Calibration from real photographs

[Русская версия](README_ru.md)

These thirteen photographs come from the [OpenCV sample collection](https://github.com/opencv/opencv/tree/fe38fc608f6acb8b68953438a62305d8318f4fcd/samples/data), release 4.13.0, commit `fe38fc608f6acb8b68953438a62305d8318f4fcd`. They are an existing public calibration series, not photographs taken for this course or project A. The JPEG bytes are unchanged. The source repository distributes them under Apache-2.0; its complete license is preserved in [LICENSE-OpenCV.txt](LICENSE-OpenCV.txt). No separate image license or photographer attribution accompanies these samples. URLs, file sizes and SHA-256 hashes are in [manifest.json](manifest.json).

The [OpenCV tutorial](https://docs.opencv.org/4.13.0/dc/dbb/tutorial_py_calibration.html) uses a smaller 7 × 6 detection pattern. The complete board visible in the supplied photographs has **9 × 6 inner corners**, or 54 points. Detection of that complete grid succeeds on all thirteen images. `left10.jpg` is absent from the pinned source collection; there is no substitute or renamed image.

The physical square size is unknown. Adjacent corners therefore lie one `board-square` apart. Translation and camera-center coordinates use that unit; they are not metres. Object points follow row-major order: `[0,0,0]`, `[1,0,0]`, …, `[8,0,0]`, `[0,1,0]`, …, `[8,5,0]`. The unmarked board can reverse its detected indexing by 180° between views. Each pose refers to its own board-local frame, not a shared world trajectory.

## A fixed split

The filename rule was fixed before fitting either camera model. No image was removed after inspecting calibration errors.

| Role | Images | What their measurements determine |
|---|---|---|
| Fit | left01–left09 | Intrinsics, distortion and nine board poses; all 486 corners |
| Model selection | left11, left12 | A pose from 12 corners per image; model choice from the other 42 |
| Final test | left13, left14 | A pose from 12 corners per image; final error on the other 42 |

The same 12 pose indices are fixed for every unseen view: `0,4,8,18,22,26,27,31,35,45,49,53`. These are columns 0, 4 and 8 in rows 0, 2, 3 and 5. The other 42 points do not participate in pose estimation. Intrinsics and distortion remain frozen. This measures prediction at unused corners **after locating the board**; it is not prediction without any observations of the new image.

Both models use zero skew. The first fixes all distortion coefficients to zero. The second fits normalized-coordinate Brown coefficients `k1,k2,p1,p2,k3`. Selection compares the 84 unused corners of left11–left12. There is no subsequent refit on selection images. Only the selected model reaches the final test.

## Measured result

| Model | Fit RMS, px | Selection RMS, px |
|---|---:|---:|
| Pinhole | 1.630855 | 2.053211 |
| Brown, five coefficients | 0.452802 | 0.243257 |

Brown is selected. Its final RMS over 84 unused test corners is **0.406444 px**: 0.519695 px on left13 and 0.245580 px on left14. RMS means `sqrt(mean(dx² + dy²))`, a distance per two-dimensional point. For residuals `(3,4)` and `(0,0)`, that is `sqrt((25+0)/2) = 3.5355 px`; it is not the smaller RMS over four separate scalar coordinates.

The recovered intrinsics are `fx=537.886814`, `fy=538.117818`, `cx=340.134334`, `cy=236.947498`, all in pixels at 640 × 480. Distortion coefficients are dimensionless. Their full values, both directions of every pose, predicted points and per-view errors are saved in [calibration.json](calibration.json). [observations.json](observations.json) preserves every measured corner, detector settings, image hashes and the fixed point partition. The output also hashes the complete observation document, so source images, measured pixels and the resulting camera remain traceable.

The average does not describe every observation. Fit image left02 has RMS 1.209808 px and a maximum residual of 4.738575 px; it remains in the series. The largest final-test residual is 2.618337 px. These are disagreements between measured corners and a fitted model, not known errors against exact camera ground truth.

## Coverage and limits

The fit points span x=151.48…603.78 and y=49.72…431.68. Almost the entire left quarter of the frame lacks observations. The stored 4 × 3 coverage grid makes that gap visible. Fitted board tilts range from 15.28° to 40.96° away from a front-facing board. A series containing only front-facing boards would not constrain the planar calibration reliably; variation in distance alone does not replace tilt.

This small collection cannot establish accuracy near every image border, across focus settings or for another lens. Exposure settings, lens identity, sensor dimensions and physical board spacing are not supplied. Lens-model mismatch, imperfect corner locations and board flatness can all contribute to residuals. The calibration is a reproducible reference case, not a metric-accuracy certificate.

## Reproduction

Commands below run from the repository root. Dependency installation is described in the course README; the additional package set is `requirements-calibration.txt`.

```sh
python data/calibration-example/fetch.py --verify
python scripts/calibrate_camera.py --save-observations data/calibration-example/observations.json --output data/calibration-example/calibration.json
```

Without `--verify`, `fetch.py` restores missing originals from the pinned commit, verifies every hash before saving, and rejects existing files with different bytes. Saved detections can replace image processing:

```sh
python scripts/calibrate_camera.py --observations data/calibration-example/observations.json --output calibration-result.json
```

The pinned reference uses OpenCV 4.13.0, CPU, one thread, classical chessboard detection and subpixel refinement. OpenCV performs the complete photographic fit; the small mathematical solver in the lessons exposes the underlying steps separately. Reported projections are independently recomputed with NumPy rather than copied from OpenCV's projection function.

`gs-course-calibration-v1` stores `camera.K` and `camera.distortion`, image dimensions, board units, splits, observations provenance and metrics. Camera axes are x right, y down, z forward. Each pose contains `world_to_camera: {R,t}` for `p_camera = R @ p_world + t`, and `camera_to_world: {R,C}` with `Rcw = R.T`, `C = -R.T @ t`. JSON contains ordinary numbers and arrays, with no Python-specific objects. Content hashes use UTF-8 JSON with sorted keys, no separator spaces and unescaped Unicode.
