# Photographs for the camera experiments

[Русский](README_ru.md)

These are real photographs from five independent examples. They accompany the numerical models in C02–C06. They are reference observations, not the course's future mug capture and not one shared reconstruction dataset. The original authors' montages and processing are identified below.

## Sources and licenses

| Files | Author and source | License | Local changes |
|---|---|---|---|
| `images/aperture-f2.8.jpg`, `aperture-f4.jpg`, `aperture-f8.jpg`, `aperture-f22.jpg` | Koyaanis Qatsi: [f/2.8](https://commons.wikimedia.org/wiki/File:Aperture_f2.8.jpg), [f/4](https://commons.wikimedia.org/wiki/File:Aperture_f4.jpg), [f/8](https://commons.wikimedia.org/wiki/File:Aperture_f8.jpg), [f/22](https://commons.wikimedia.org/wiki/File:Aperture_f22.jpg) | Released into the public domain by the author | None; original JPEGs |
| `images/focal-length-24-72.jpg` | Patche99z: [24–72 mm zoom demo](https://commons.wikimedia.org/wiki/File:24-72mm_zoom_demo.jpg) | Released into the public domain by the author | None; original montage |
| `images/shutter-fan-00.png` through `shutter-fan-08.png` | Urban Versis 32: [Shutter Speed Fan](https://commons.wikimedia.org/wiki/File:Shutter_Speed_Fan.gif) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | The nine decoded GIF frames are saved as PNG; RGB pixels are unchanged |
| `images/noise-iso200.jpg`, `images/noise-iso6400.jpg` | Trougnouf (Benoit Brummer): [ISO 200](https://commons.wikimedia.org/wiki/File:NIND_droid_ISO200.jpg), [ISO 6400](https://commons.wikimedia.org/wiki/File:NIND_droid_ISO6400.jpg), [NIND](https://commons.wikimedia.org/wiki/Natural_Image_Noise_Dataset) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Wikimedia's 1920-pixel-wide JPEG versions; no further changes |
| `images/white-balance.jpg` | Thomas Steiner: [Whitebalance4](https://commons.wikimedia.org/wiki/File:Whitebalance4.jpg) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | None; the author combined four developments of one RAW photograph |

The image licenses remain separate from the license for course code. The fan frame derivatives retain CC BY-SA 4.0; the white-balance image retains CC BY-SA 3.0. Credits, source links and license links travel with copies of these images. The NIND pages explicitly offer CC BY 4.0; their older embedded copyright field also mentions CC BY-SA 4.0. This package uses the license offered on the file description pages.

## What each comparison establishes

- **Aperture:** the author reports a fixed camera and unchanged lens. Background sharpness changes across f/2.8, f/4, f/8 and f/22. Shutter time, ISO, exact focus and distances are undocumented. Different source dimensions are preserved. The images do not establish an exposure ratio.
- **Focal length:** five views show changing coverage. Labels 24, 28, 35, 50 and 72 mm are **35 mm equivalents**, not physical focal lengths. Fixed viewpoint and camera direction are undocumented; the montage is not a quantitative perspective test.
- **Shutter:** frame order follows the source caption. Aperture, ISO, rotation speed and lighting are undocumented. GIF palette banding must not be mistaken for sensor noise. Motion appearance can be compared, but absolute brightness or speed cannot be inferred.
- **Noise:** EXIF gives an X-T1 at 52.7 mm and f/11: ISO 200, 1.4 s versus ISO 6400, 0.04 s. ISO rises 32-fold while exposure time falls 35-fold. This is a changed-exposure comparison. Developed, resized JPEGs do not provide a direct RAW sensor-noise measurement.
- **White balance:** the four panels come from **one** real exposure developed at 2800 K, 4500 K, 10000 K and auto. They illustrate processing choices; they do not establish the scene's true lighting temperature.

| Fan frame index | File suffix | Exposure time, s |
|---|---|---|
| 0 | `00.png` | 2 |
| 1 | `01.png` | 1 |
| 2 | `02.png` | 0.1 |
| 3 | `03.png` | 0.01 |
| 4 | `04.png` | 0.005 |
| 5 | `05.png` | 0.002 |
| 6 | `06.png` | 0.001 |
| 7 | `07.png` | 0.0005 |
| 8 | `08.png` | 0.00025 |

`manifest.json` records every file's dimensions, SHA-256, known settings, source and processing. Unknown capture settings remain unknown. The source GIF is not duplicated in the package; its URL and hash are recorded. `fetch.py` downloads missing sources and reproduces the PNG frames, checking hashes. Existing matching files are reused. The image package contains 17 files totaling 13,554,880 bytes.
