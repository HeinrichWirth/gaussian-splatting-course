"""Forward-only Gaussian and linear-light compositing experiments for S01–S03.

The drawing plane follows image coordinates: x right, y down. Positive rotation
therefore appears clockwise. Gaussian kernels have peak one, not integral one.
Colors are straight (not premultiplied), normalized linear sRGB components.
The layer sequence is front to back; the final background is opaque.
"""
from __future__ import annotations

import json
import math

import numpy as np


def _number(value, name):
    if isinstance(value, (bool, str, bytes)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _array(value, name, shape=None):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if not np.all(np.isfinite(result)) or (shape is not None and result.shape != shape):
        raise ValueError(f"{name} must contain finite numbers with shape {shape}")
    return result.copy()


def _unit_array(value, name, shape=None):
    result = _array(value, name, shape)
    if np.any(result < 0) or np.any(result > 1):
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _sigma(value):
    value = _number(value, "sigma")
    if value <= 0:
        raise ValueError("sigma must be strictly positive")
    return value


def gaussian_1d(x, mu=0.0, sigma=1.0):
    """Peak-one Gaussian; scalar or array input in the same units as mu/sigma."""
    x, mu, sigma = _array(x, "x"), _number(mu, "mu"), _sigma(sigma)
    with np.errstate(over="ignore", under="ignore"):
        value = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
    return float(value) if value.ndim == 0 else value


def gaussian_trace(x, mu=0.0, sigma=1.0):
    """Expose the subtraction, normalization, square and exponent for one point."""
    x, mu, sigma = _number(x, "x"), _number(mu, "mu"), _sigma(sigma)
    delta = x - mu
    relative = delta / sigma
    squared = relative * relative
    if not all(math.isfinite(v) for v in (delta, relative, squared)):
        raise ValueError("trace intermediates exceed floating-point range")
    exponent = -squared / 2
    return dict(delta=delta, relative=relative, squared=squared,
                exponent=exponent, weight=math.exp(exponent))


def gaussian_radius(weight, sigma=1.0):
    """Distance from the peak at a relative weight in (0, 1], via inverse exp."""
    weight, sigma = _number(weight, "weight"), _sigma(sigma)
    if not 0 < weight <= 1:
        raise ValueError("weight must be in (0, 1]")
    result = sigma * math.sqrt(-2 * math.log(weight))
    if not math.isfinite(result):
        raise ValueError("radius exceeds floating-point range")
    return result


def _covariance(matrix):
    matrix = _array(matrix, "covariance", (2, 2))
    scale = float(np.max(np.abs(matrix)))
    if scale == 0 or abs(matrix[0, 1] - matrix[1, 0]) > 1e-12 * scale:
        raise ValueError("covariance must be symmetric positive definite")
    matrix = matrix * .5 + matrix.T * .5
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc
    return matrix


def covariance_2d(scales=(2.0, 1.0), angle_deg=0.0):
    """R diag(s1²,s2²) Rᵀ in squared coordinate units, with positive scales."""
    scales = _array(scales, "scales", (2,))
    if np.any(scales <= 0):
        raise ValueError("scales must be strictly positive")
    angle = math.radians(_number(angle_deg, "angle_deg") % 360)
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        matrix = (rotation * scales ** 2) @ rotation.T
    return _covariance(matrix)


def covariance_from_samples(points):
    """Describe this complete finite set, dividing by N (not the N−1 estimator).

    A collinear set may have singular covariance. It is a valid description of
    the set, but gaussian_2d rejects it as a two-dimensional Gaussian shape.
    """
    points = _array(points, "points")
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("points must be a nonempty N by 2 array")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = points.mean(axis=0)
        deviations = points - mean
        covariance = deviations.T @ deviations / len(points)
    if not np.all(np.isfinite(covariance)) or not np.all(np.isfinite(mean)):
        raise ValueError("sample moments exceed floating-point range")
    return dict(mean=mean.tolist(), deviations=deviations.tolist(),
                covariance=covariance.tolist())


def gaussian_2d(points, center=(0.0, 0.0), covariance=((4.0, 0.0), (0.0, 1.0))):
    """Peak-one Gaussian at (..., 2) coordinates; solve Σv=d instead of inverting."""
    points, center = _array(points, "points"), _array(center, "center", (2,))
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError("points must have final dimension 2")
    matrix = _covariance(covariance)
    delta = points - center
    solved = np.linalg.solve(matrix, delta.reshape(-1, 2).T).T.reshape(delta.shape)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        q = np.sum(delta * solved, axis=-1)
        result = np.exp(-.5 * np.maximum(q, 0))
    if np.any(np.isnan(result)):
        raise ValueError("Gaussian calculation exceeds floating-point range")
    return float(result) if result.ndim == 0 else result


def gaussian_2d_trace(point, center=(0.0, 0.0), covariance=((4.0, 0.0), (0.0, 1.0))):
    """Explicit two-by-two inverse and quadratic form for one pixel."""
    point, center = _array(point, "point", (2,)), _array(center, "center", (2,))
    matrix = _covariance(covariance)
    a, b, c = matrix[0, 0], matrix[0, 1], matrix[1, 1]
    determinant = float(a * c - b * b)
    if not math.isfinite(determinant) or determinant <= 0:
        raise ValueError("determinant exceeds supported numeric range")
    inverse = np.array([[c, -b], [-b, a]]) / determinant
    delta = point - center
    transformed = inverse @ delta
    q = float(delta @ transformed)
    if not math.isfinite(q) or not np.all(np.isfinite(inverse)):
        raise ValueError("trace exceeds floating-point range")
    return dict(delta=delta.tolist(), covariance=matrix.tolist(), determinant=determinant,
                inverse=inverse.tolist(), transformed=transformed.tolist(),
                squared=q, exponent=-q / 2, weight=math.exp(-max(q, 0) / 2))


def composite_front_to_back(colors_linear, alphas, background_linear=(1.0, 1.0, 1.0)):
    """Composite arbitrary ordered layers and expose every color/visibility term.

    effective_weight is T_before * alpha. Together with final transmittance,
    those weights sum to one. No alpha clipping, early stop or gamma conversion
    is hidden in this reference operation.
    """
    alphas = _unit_array(alphas, "alphas")
    if alphas.ndim != 1:
        raise ValueError("alphas must be a one-dimensional sequence")
    colors = _unit_array(colors_linear, "colors_linear")
    if len(alphas) == 0 and colors.shape == (0,):
        colors = colors.reshape(0, 3)
    if colors.shape != (len(alphas), 3):
        raise ValueError("colors_linear must have one RGB row per alpha")
    background = _unit_array(background_linear, "background_linear", (3,))
    color = np.zeros(3)
    transmittance, layers = 1.0, []
    for index, (rgb, alpha) in enumerate(zip(colors, alphas)):
        before = transmittance
        weight = before * float(alpha)
        contribution = weight * rgb
        color += contribution
        transmittance = before * (1 - float(alpha))
        layers.append(dict(index=index, alpha=float(alpha), transmittance_before=before,
                           effective_weight=weight, contribution=contribution.tolist(),
                           transmittance_after=transmittance))
    background_contribution = transmittance * background
    # Convex combinations stay in [0, 1]; remove roundoff at those endpoints.
    return dict(color_linear=np.clip(color + background_contribution, 0, 1).tolist(), layers=layers,
                transmittance=transmittance, background_contribution=background_contribution.tolist(),
                weight_sum=sum(layer["effective_weight"] for layer in layers) + transmittance)


FLAT_FORMAT = "gs-course-flat-linear-v1"


def validate_flat_scene(scene):
    """Return a detached, JSON-compatible scene; reject ambiguous color/order conventions."""
    fields = {"format", "size_px", "background_linear", "layers"}
    if not isinstance(scene, dict) or set(scene) != fields or scene["format"] != FLAT_FORMAT:
        raise ValueError(f"scene must contain {sorted(fields)} and format {FLAT_FORMAT}")
    size = _array(scene["size_px"], "size_px", (2,))
    if np.any(size != np.floor(size)) or np.any(size < 1) or np.any(size > 2048):
        raise ValueError("size_px must contain width/height integers in [1, 2048]")
    background = _unit_array(scene["background_linear"], "background_linear", (3,))
    if not isinstance(scene["layers"], list) or len(scene["layers"]) > 256:
        raise ValueError("layers must be a list of at most 256 entries")
    layers = []
    layer_fields = {"name", "center_px", "scales_px", "angle_deg", "color_linear", "opacity"}
    for layer in scene["layers"]:
        if not isinstance(layer, dict) or set(layer) != layer_fields:
            raise ValueError(f"a layer must contain exactly {sorted(layer_fields)}")
        name = layer["name"]
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("layer name must contain 1 to 80 characters")
        center = _array(layer["center_px"], "center_px", (2,))
        scales = _array(layer["scales_px"], "scales_px", (2,))
        angle = _number(layer["angle_deg"], "angle_deg")
        covariance_2d(scales, angle)
        color = _unit_array(layer["color_linear"], "color_linear", (3,))
        opacity = _number(layer["opacity"], "opacity")
        if not 0 <= opacity <= 1:
            raise ValueError("opacity must be in [0, 1]")
        layers.append(dict(name=name, center_px=center.tolist(), scales_px=scales.tolist(),
                           angle_deg=angle, color_linear=color.tolist(), opacity=opacity))
    return dict(format=FLAT_FORMAT, size_px=size.astype(int).tolist(),
                background_linear=background.tolist(), layers=layers)


def flat_scene_dumps(scene):
    return json.dumps(validate_flat_scene(scene), ensure_ascii=False, indent=2, allow_nan=False)


def flat_scene_loads(text):
    if not isinstance(text, str) or len(text) > 1_000_000:
        raise ValueError("scene JSON must be a string of at most 1,000,000 characters")
    def no_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    try:
        data = json.loads(text, object_pairs_hook=no_duplicates)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid scene JSON") from exc
    return validate_flat_scene(data)


def flat_scene_pixel(scene, point):
    scene = validate_flat_scene(scene)
    point = _array(point, "point", (2,))
    weights = [gaussian_2d(point, layer["center_px"], covariance_2d(layer["scales_px"], layer["angle_deg"]))
               for layer in scene["layers"]]
    ledger = composite_front_to_back([layer["color_linear"] for layer in scene["layers"]],
                                     [layer["opacity"] * weight for layer, weight in zip(scene["layers"], weights)],
                                     scene["background_linear"])
    for row, layer, weight in zip(ledger["layers"], scene["layers"], weights):
        row.update(name=layer["name"], gaussian_weight=weight, opacity=layer["opacity"])
    return ledger


def flat_scene_image(scene):
    """Sample integer pixel centers, returning H by W by 3 linear RGB (no filtering)."""
    scene = validate_flat_scene(scene)
    width, height = scene["size_px"]
    y, x = np.mgrid[:height, :width]
    points = np.stack((x, y), axis=-1)
    image, transmittance = np.zeros((height, width, 3)), np.ones((height, width))
    for layer in scene["layers"]:
        alpha = layer["opacity"] * gaussian_2d(points, layer["center_px"],
                                               covariance_2d(layer["scales_px"], layer["angle_deg"]))
        image += (transmittance * alpha)[..., None] * layer["color_linear"]
        transmittance *= 1 - alpha
    image += transmittance[..., None] * scene["background_linear"]
    return np.clip(image, 0, 1)
