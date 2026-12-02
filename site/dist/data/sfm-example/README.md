# От фотографий к камерам · From photographs to cameras

Здесь 21 фотография скульптуры из открытой серии NVIDIA **PhysicalAI-NuRec-PPISP**, `struktur28_auto/images/nikon`. Это внешняя съёмка. Она заменяет ещё не снятую кружку в сквозном проекте A. Камеры и облако строятся заново из JPEG: исходные позы, точки и соответствия поставщика в расчёт не входят.

Twenty-one photographs come from NVIDIA's open **PhysicalAI-NuRec-PPISP** series, `struktur28_auto/images/nikon`. This external capture takes the place of the not-yet-photographed mug in project A. Camera poses and the cloud are reconstructed from the JPEGs. The provider's poses, points and correspondences are not inputs to this reconstruction.

## Происхождение · Provenance

- Источник / Source: [NVIDIA dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-NuRec-PPISP), revision `2521064a3af6ab1c1caa2ba1b01ddde7eecded69`, archive `colmap/struktur28_colmap.zip`.
- Автор фотографий / Photograph owner: NVIDIA Corporation, 2026. [CC BY 4.0 attribution and licence](LICENSE.md).
- Камера / Camera: Nikon Z7. The provider reports manual, fixed aperture and focus, disabled stabilization, and automatic exposure and white-balance reprocessing for the `auto` variant. Per-frame exposure settings and timestamps are not present in these distributed image files.
- Обработка / Course processing: 2000 × 1330 → 1000 × 665, Pillow LANCZOS, JPEG quality 94, no chroma subsampling. No crop. EXIF metadata is not copied.
- `manifest.json` records source filenames, source-byte hashes, published-byte hashes, image dimensions and the fixed data split.

Архив связывает эти обработанные JPEG с моделью PINHOLE. В опыте используется SIMPLE_PINHOLE: один общий фокус оценивается по обучающим снимкам, главная точка закреплена в центре кадра, дисторсия равна нулю. Исходное значение фокуса 1200 px — обычное начальное приближение `1.2 × ширина`, а не ответ из исходной калибровки. В опубликованном расчёте получился фокус около 636 px. Оценка дисторсии необработанного объектива здесь не проверяется; её отдельный разбор находится в R03.

The source archive pairs these processed JPEGs with a PINHOLE model. This experiment uses SIMPLE_PINHOLE: a shared focal length is estimated from reconstruction photographs, the principal point stays at the image centre, and distortion is zero. The initial 1200 px focal length is the generic `1.2 × width` guess, not the provider's calibrated answer. The published reconstruction estimates approximately 636 px. This experiment does not validate raw-lens distortion estimation; R03 treats that separate problem.

## Что измерено · What was measured

`config.json` reserves `DSC_4040.jpg` before feature extraction. Its pixels do not enter the reconstruction's feature database, triangulation, camera refinement or bundle adjustment. The other 20 photographs produce the reference `scene.json`. That scene contains every reconstructed point and its original feature observations, rather than only a picture of the cloud.

| Опыт · Experiment | Камеры · Cameras | Точки · Points | RMS, px | Медиана · Median, px |
|---|---:|---:|---:|---:|
| Все 20 кадров · All 20 reconstruction photographs | 20 / 20 | 1353 | 0.7332 | 0.3164 |
| Восемь разнесённых кадров · Eight more widely spaced photographs | 4 / 8 | 173 | 0.6731 | 0.2296 |

У короткой серии ошибка меньше, но половина камер потеряна. Число 0.673 px относится только к оставшейся части. В `report-sparse.json` результат поэтому имеет статус `partial`. `config-sparse.json` сохраняет точный список исключённых кадров; параметры самого метода остаются прежними. В `matching.pairs` видны кандидаты и геометрически подтверждённые пары, а `unregistered` перечисляет потерянные фотографии.

The shorter series has a lower error but loses half the cameras. Its 0.673 px score describes only the surviving component, so `report-sparse.json` marks the result `partial`. `config-sparse.json` records the excluded photographs; the method's settings otherwise stay the same. `matching.pairs` records descriptor candidates and geometrically verified matches, while `unregistered` lists the missing photographs.

Последний общий шаг использует Soft L1 с масштабом 2 px. Медиана уменьшилась с 0.3319 до 0.3164 px, 90-й процентиль — с 1.1679 до 1.1142 px. При этом RMS вырос с 0.7286 до 0.7332 px. Это согласуется с целью: большие выбросы получают меньший вес, и минимум устойчивой ошибки не обязан совпадать с минимумом квадратов.

The last joint refinement uses Soft L1 with a 2 px scale. Median error falls from 0.3319 to 0.3164 px and the 90th percentile from 1.1679 to 1.1142 px. RMS rises from 0.7286 to 0.7332 px. Large outliers receive less weight, so minimizing this robust objective need not minimize squared error.

## Отложенный снимок · Held-out photograph

После фиксации облака и внутренних параметров для `DSC_4040.jpg` отдельно находятся соответствия с уже готовыми 3D-точками. Одна округлённая пиксельная позиция даёт только одно наблюдение: несколько ориентаций SIFT не превращают одну метку в два независимых измерения. Детерминированное разбиение по имени и координатам отводит 213 позиций для определения позы и другие 54 — для оценки. Позы обучающих камер, фокус и облако остаются закреплены.

Once the cloud and intrinsics are fixed, `DSC_4040.jpg` is matched to existing 3D points. Each rounded pixel location contributes one observation: multiple SIFT orientations do not turn a single location into two independent measurements. A deterministic split based on filename and coordinates assigns 213 locations to pose fitting and another 54 to scoring. Training-camera poses, focal length and the cloud remain fixed.

Медиана ошибки этих 54 наблюдений — 0.3559 px; 90-й процентиль — 1.3685 px. В предел 4 px попадает 51 из 54. **RMS по всем 54 равен 91.5045 px**: три ложные связи, включая одну с промахом в сотни пикселей, не удалены из оценки. `evaluation.scoring_observations` сохраняет каждое измерение и его ошибку. Это одновременно пример удачной позы и напоминание, почему одной средней ошибки недостаточно для диагностики совпадений.

For those 54 observations, median error is 0.3559 px and the 90th percentile is 1.3685 px; 51 of 54 fall within 4 px. **RMS over all 54 is 91.5045 px**: three false associations, including one hundreds of pixels away, remain in the score. `evaluation.scoring_observations` preserves each observation and its error. The pose can be useful even while individual descriptor associations are wrong; the error distribution makes that distinction visible.

Это проверка новых пиксельных измерений после подбора позы по другой части того же снимка. Она не является предсказанием неизвестной камеры без измерений. Соседние детали всё ещё могут быть статистически связаны; соответствия не являются вручную размеченной геометрической истиной.

This tests unused pixel measurements after fitting the pose from another part of the same photograph. It is not a prediction of an unknown camera without measurements. Nearby features can remain statistically correlated, and descriptor associations are not manually verified geometric ground truth.

## Файлы и соглашения · Files and conventions

| Файл · File | Содержимое · Contents |
|---|---|
| `images/` | 21 JPEG, including the reserved evaluation view |
| `manifest.json` | Provenance, transformations, hashes and image roles |
| `config.json`, `config-sparse.json` | Exact input split and method settings for the two experiments |
| `scene.json` | Cameras, poses, points, track IDs, measured pixels, predicted pixels and residual vectors |
| `report.json`, `report-sparse.json` | Registration coverage, match graph, reprojection distribution, evaluation and limitations |
| `matches.json` | A deterministic display sample of raw descriptor matches and their geometric acceptance flags; exact total counts are separate |
| `resolution-check.json` | A separate fresh reconstruction after resizing the same inputs to 800 × 532; processing, hashes, settings and measured result |

При уменьшении входных JPEG до 800 × 532 весь процесс выполнен заново: 20 из 20 камер, 1006 точек, RMS 0.6922 px и фокус 509.7984 px. Фокус близок к 0.8 от исходных 636 px, как ожидается при уменьшении ширины. Число признаков и треков изменилось: это новый расчёт по меньшим изображениям, а не простое уменьшение координат готового облака. Ошибки в пикселях разных разрешений не сравниваются напрямую как оценка качества одной и той же геометрии.

After resizing the input JPEGs to 800 × 532, a fresh run registers all 20 cameras and reconstructs 1006 points, with 0.6922 px RMS and a 509.7984 px focal length. The focal length is close to 0.8 of the original 636 px, as expected from the width change. Feature and track counts change: this is a reconstruction from smaller photographs, not a rescaling of the finished model. Pixel errors at different resolutions are not directly comparable as scores for the same geometry.

Камерные оси направлены вправо, вниз и вперёд. В `scene.json` центры пикселей имеют целочисленные координаты: из COLMAP-наблюдений и главной точки вычтено 0.5. Для F в `matches.json` сделано соответствующее преобразование. Вектор `residual_px` равен «прогноз минус измерение». `world_to_camera` хранит `R,t`; `camera_to_world` — `R.T,C`, где `C=-R.T@t`. Масштаб произволен: никакое число в сцене не объявляется метрами.

Camera axes point right, down and forward. `scene.json` uses integer pixel centres: 0.5 is subtracted from COLMAP observations and principal points, and `matches.json` transforms F accordingly. `residual_px` is predicted minus measured position. `world_to_camera` stores `R,t`; `camera_to_world` stores `R.T,C`, with `C=-R.T@t`. Scale is arbitrary; scene distances are not metres.

В облаке 5337 SIFT-наблюдений, но только 5312 различных пар «3D-точка — ракурс». Для 21 точки COLMAP сохранил два разных признака одного изображения; всего таких повторяющихся пар 25. Расстояния между их пиксельными метками — от 0.0877 до 1.6863 px. Это близкие, но не тождественные детекции. Причину каждого повтора без отдельного изучения масштаба и окрестности признака определить нельзя. Такие наблюдения не добавляют новый ракурс и не являются доказательством независимого подтверждения точки. Каждая точка опубликованного облака всё же наблюдается минимум с двух разных ракурсов; покрытие считается по уникальным идентификаторам камер.

The cloud contains 5337 SIFT observations but only 5312 distinct 3D-point/view pairs. For 21 points, COLMAP retains two different features from the same image, producing 25 repeated point/view pairs. Their pixel locations are 0.0877–1.6863 px apart: nearby detections, not identical copies. The cause of each duplicate would require inspecting its feature scale and image patch. These observations do not add a viewpoint or establish independent confirmation. Every published point still has observations from at least two different views; coverage counts distinct camera-view identifiers.

Полный проход выполняет `scripts/reconstruct_sfm.py`; установка и команды находятся в корневом README. Рабочая папка содержит отдельные этапы SIFT, сопоставления, восстановления, выпрямления и экспорта. Повторный запуск сверяет SHA-256 изображений, настроек, версии библиотеки, исходного кода и уже записанных результатов. Изменённый опыт получает другую выходную папку. На Windows временные ASCII-имена обходят ограничение пути в сборке COLMAP; исходные имена сохраняются в JSON.

The complete run uses `scripts/reconstruct_sfm.py`; installation and commands are in the root README. Its output keeps separate feature, matching, mapping, undistortion and export stages. A repeated run verifies SHA-256 hashes of inputs, settings, the library version, pipeline source and saved artifacts. A changed experiment uses a different output directory. On Windows, temporary ASCII filenames avoid a path limitation in the COLMAP build; JSON keeps the original names.

Расчёт выполнен PyCOLMAP 4.2.1 на CPU. Параллельные операции и численная оптимизация могут немного изменить число точек и последние разряды при новом запуске. Проверяются покрытие камер, отсутствие утечки отложенного снимка, знак глубины, распределение ошибок и согласованность репроекции, а не побайтовое равенство облака. Вода, отражения и изменения экспозиции остаются ограничениями серии: низкий пиксельный промах сам по себе не доказывает правильную форму каждой поверхности.

The reference was produced with PyCOLMAP 4.2.1 on CPU. Parallel operations and numerical optimization can slightly change point counts and final digits on a new run. Validation checks camera coverage, held-out isolation, positive depths, error distributions and reprojection consistency, rather than byte-identical clouds. Water, reflections and exposure changes remain limitations: a small pixel residual does not establish correct geometry for every surface.
