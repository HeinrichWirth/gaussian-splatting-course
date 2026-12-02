"""Small camera experiments, with units written into argument names.

The lens is paraxial, thin and aberration-free; diffraction is not simulated.
Field of view uses a sensor at the focal plane (the distant-focus approximation).
Noise statistics describe independent photoelectron shot noise and fixed read
noise before clipping. ISO is a pure gain here: real cameras can change their
input-referred read noise with gain. There is no dark current, CFA, demosaicing,
tone mapping or denoising. These experiments are not a calibrated camera model.

References:
https://visionbook.mit.edu/lenses.html
https://www.emva.org/wp-content/uploads/EMVA1288Linear_4.0Release.pdf
https://registry.color.org/rgb-registry/srgb
"""

import math

import numpy as np


def _finite(value, name, *, positive=False, nonnegative=False):
    value = float(value)
    if (not math.isfinite(value) or (positive and value <= 0)
            or (nonnegative and value < 0)):
        raise ValueError(f"{name} must be finite and in its physical range")
    return value


def _count(value, name):
    number = _finite(value, name, positive=True)
    if number != int(number):
        raise ValueError(f"{name} must be an integer")
    return int(number)


def sensor_sampling(sensor_width_mm, width_px):
    """Pixel pitch along one sensor dimension; no CFA or fill-factor model."""
    width = _finite(sensor_width_mm, "sensor width", positive=True)
    count = _count(width_px, "pixel count")
    return {"pitch_mm": width / count, "pitch_um": 1000 * width / count}


def sample_stripes(width_px, cycles, phase_cycles=0, integrate=True):
    """Sample 0.5+0.5*cos(2*pi*(cycles*x+phase)) across x in [0,1].

    With integrate=True each value is the exact average across a full pixel.
    Otherwise it is the value at the pixel center. Box integration attenuates
    high frequencies but does not remove every possible alias.
    """
    count = _count(width_px, "pixel count")
    frequency = _finite(cycles, "cycles", nonnegative=True)
    phase = _finite(phase_cycles, "phase")
    factor = float(np.sinc(frequency / count)) if integrate else 1.0
    x = (np.arange(count) + .5) / count
    return np.clip(.5 + .5 * factor * np.cos(2 * np.pi * (frequency * x + phase)), 0, 1)


def sample_box_stripes(width_px, cycles, phase_cycles=0, integrate=True):
    """Alternating equal-width bright/dark strips, without trigonometry.

    Each period is white on its first half and black on its second half.
    Integration counts the fraction of each pixel covered by white strips.
    """
    count = _count(width_px, "pixel count")
    frequency = _finite(cycles, "cycles", nonnegative=True)
    phase = _finite(phase_cycles, "phase")
    if not integrate or frequency == 0:
        centers = frequency * (np.arange(count) + .5) / count + phase
        return ((centers % 1) < .5).astype(float)
    edges = frequency * np.arange(count + 1) / count + phase
    whole = np.floor(edges)
    bright_length = .5 * whole + np.minimum(edges - whole, .5)
    return np.clip(np.diff(bright_length) / (frequency / count), 0, 1)


def field_of_view(focal_mm, sensor_mm):
    """Full angular field in degrees at distant focus, for a rectilinear lens."""
    focal = _finite(focal_mm, "focal length", positive=True)
    sensor = _finite(sensor_mm, "sensor size", positive=True)
    return math.degrees(2 * math.atan(sensor / (2 * focal)))


def field_width(focal_mm, sensor_mm, distance_m):
    """Width in metres on a plane perpendicular to the optical axis."""
    focal = _finite(focal_mm, "focal length", positive=True)
    sensor = _finite(sensor_mm, "sensor size", positive=True)
    distance = _finite(distance_m, "distance", positive=True)
    return distance * sensor / focal


def image_distance(focal_mm, object_m):
    """Real-image distance in mm: 1/f = 1/u + 1/v; infinity gives v=f."""
    focal = _finite(focal_mm, "focal length", positive=True)
    if object_m == math.inf:
        return focal
    distance_mm = 1000 * _finite(object_m, "object distance", positive=True)
    if distance_mm <= focal:
        raise ValueError("object must be farther than the focal length")
    return focal * distance_mm / (distance_mm - focal)


def defocus_circle(focal_mm, f_number, focus_m, object_m, pixel_pitch_um=6):
    """Diameter of a geometric blur disc at the focused sensor plane.

    Similar triangles give c = aperture * abs(v_focus-v_object)/v_object.
    All distances are measured from the ideal thin lens. This is defocus only;
    a zero disc does not imply that a physical camera resolves infinite detail.
    """
    focal = _finite(focal_mm, "focal length", positive=True)
    aperture = focal / _finite(f_number, "f-number", positive=True)
    pitch = _finite(pixel_pitch_um, "pixel pitch", positive=True)
    sensor_distance = image_distance(focal, focus_m)
    image_plane = image_distance(focal, object_m)
    diameter = aperture * abs(sensor_distance - image_plane) / image_plane
    return {"aperture_mm": aperture, "sensor_distance_mm": sensor_distance,
            "image_distance_mm": image_plane, "diameter_mm": diameter,
            "diameter_px": diameter * 1000 / pitch}


def depth_of_field(focal_mm, f_number, focus_m, circle_mm=.03):
    """Near/far object distances in m for a chosen acceptable disc diameter.

    The tolerance is an explicit input, not a universal definition of sharpness.
    Infinity is returned for an unbounded far limit.
    """
    focal = _finite(focal_mm, "focal length", positive=True)
    n = _finite(f_number, "f-number", positive=True)
    c = _finite(circle_mm, "circle diameter", positive=True)
    if c >= focal / n:
        raise ValueError("circle tolerance must be smaller than the aperture")
    image_distance(focal, focus_m)
    if focus_m == math.inf:
        return {"near_m": focal * focal / (n * c) / 1000, "far_m": math.inf}
    focus = float(focus_m) * 1000
    allowance = n * c * (focus - focal)
    near = focus * focal * focal / (focal * focal + allowance)
    denominator = focal * focal - allowance
    far = focus * focal * focal / denominator if denominator > 0 else math.inf
    return {"near_m": near / 1000, "far_m": far / 1000}


def exposure_ratio(exposure_s, f_number, reference_s=.01, reference_f_number=4):
    """Relative collected light at fixed scene illumination and transmission.

    The t/N^2 approximation omits close-focus bellows factor and vignetting.
    ISO does not appear because gain adds no collected light.
    """
    time = _finite(exposure_s, "exposure", nonnegative=True)
    n = _finite(f_number, "f-number", positive=True)
    reference_time = _finite(reference_s, "reference exposure", positive=True)
    reference_n = _finite(reference_f_number, "reference f-number", positive=True)
    return time / reference_time * (reference_n / n) ** 2


def motion_blur(speed_px_s, exposure_s):
    """Path length in pixels for constant image-plane speed during exposure."""
    speed = _finite(speed_px_s, "image speed")
    time = _finite(exposure_s, "exposure", nonnegative=True)
    return abs(speed) * time


def rolling_shutter_offset(speed_px_s, readout_s, row_fraction):
    """Signed center offset from the first row; row_fraction lies in [0,1].

    Readout means first-row to last-row exposure-start delay. Every row has
    the same exposure duration; this function adds no within-row blur.
    """
    speed = _finite(speed_px_s, "image speed")
    readout = _finite(readout_s, "readout", nonnegative=True)
    row = _finite(row_fraction, "row fraction")
    if not 0 <= row <= 1:
        raise ValueError("row fraction must lie in [0,1]")
    return speed * readout * row


def sensor_signal(expected_electrons, read_noise_e=3, iso=100, base_iso=100, full_well_e=10000):
    """Expected signal and pre-clipping noise statistics in photoelectrons.

    shot variance = mean electron count; independent read variance adds to it.
    The normalized output is min(mean,full_well)*gain/full_well, clipped to 1.
    SNR refers to the unsaturated measurement, not to a clipped output pixel.
    """
    mean = _finite(expected_electrons, "expected electrons", nonnegative=True)
    read = _finite(read_noise_e, "read noise", nonnegative=True)
    gain = _finite(iso, "ISO", positive=True) / _finite(base_iso, "base ISO", positive=True)
    well = _finite(full_well_e, "full well", positive=True)
    noise = math.sqrt(mean + read * read)
    unclipped = min(mean, well) * gain / well
    return {"expected_electrons": mean, "shot_noise_e": math.sqrt(mean),
            "read_noise_e": read, "total_noise_e": noise,
            "snr": mean / noise if noise else 0.0, "gain": gain,
            "linear_unclipped": unclipped, "linear": min(1.0, unclipped),
            "well_clipped": mean > well, "output_clipped": unclipped > 1}


class _Random:
    """32-bit LCG and Box-Muller transform, shared with the browser example."""

    def __init__(self, seed):
        seed = _finite(seed, "seed", nonnegative=True)
        if seed != int(seed) or seed > 0xffffffff:
            raise ValueError("seed must be a uint32 integer")
        self.state = int(seed)

    def uniform(self):
        self.state = (1664525 * self.state + 1013904223) & 0xffffffff
        return (self.state + .5) / 4294967296

    def normal(self):
        return math.sqrt(-2 * math.log(self.uniform())) * math.cos(2 * math.pi * self.uniform())

    def electrons(self, mean):
        if mean == 0:
            return 0.0
        if mean < 30:
            # Inversion by exponential waiting times is exact for small counts.
            limit, product, count = math.exp(-mean), 1.0, 0
            while product > limit:
                product *= self.uniform()
                count += 1
            return float(count - 1)
        # Explicit large-count normal approximation, not exact Poisson sampling.
        return max(0.0, math.floor(mean + math.sqrt(mean) * self.normal() + .5))


def sample_sensor(expected_electrons, read_noise_e=3, iso=100, base_iso=100, full_well_e=10000, seed=7):
    """Seeded 2D sensor example; small-count Poisson / >=30 normal approximation.

    Poisson counts are rounded only in the large-count approximation. Charge is
    limited by full well before independent Gaussian read noise is added. Output
    clipping follows gain. Returned `electrons` includes read noise, before gain
    and output clipping, and can be negative. The same inputs and seed produce
    the same samples in Python and JavaScript to floating-point precision.
    """
    means = np.asarray(expected_electrons, dtype=float)
    if means.ndim != 2 or not means.size or not np.all(np.isfinite(means) & (means >= 0)):
        raise ValueError("expected electrons must be a nonempty finite nonnegative 2D array")
    spec = sensor_signal(0, read_noise_e, iso, base_iso, full_well_e)
    rng = _Random(seed)
    samples = np.empty_like(means)
    for index, mean in np.ndenumerate(means):
        samples[index] = min(rng.electrons(float(mean)), full_well_e) + spec["read_noise_e"] * rng.normal()
    return {"electrons": samples, "linear": np.clip(samples * spec["gain"] / full_well_e, 0, 1)}


def _channel_values(values):
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array) & (array >= 0) & (array <= 1)):
        raise ValueError("color channels must lie in [0,1]")
    return array


def linear_to_srgb(linear):
    """Encode normalized linear sRGB components; no clipping or tone mapping."""
    values = _channel_values(linear)
    result = np.where(values <= .0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - .055)
    return float(result) if result.ndim == 0 else result


def srgb_to_linear(encoded):
    """Decode normalized sRGB components (divide 8-bit codes by 255 first)."""
    values = _channel_values(encoded)
    result = np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)
    return float(result) if result.ndim == 0 else result


def white_balance(rgb, gains):
    """Channel multiplication on linear RGB; clipping is explicit and irreversible.

    This is an illustrative diagonal adjustment, not a camera-specific raw-to-
    sRGB transform. No color correction matrix or mixed-illuminant model is used.
    """
    channels = _channel_values(rgb)
    factors = np.asarray(gains, dtype=float)
    if channels.shape != (3,) or factors.shape != (3,) or not np.all(np.isfinite(factors) & (factors >= 0)):
        raise ValueError("RGB and gains must have three entries; gains must be finite and nonnegative")
    result = channels * factors
    return {"unclipped": result, "linear": np.clip(result, 0, 1), "clipped": result > 1}
