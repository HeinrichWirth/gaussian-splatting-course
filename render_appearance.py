"""Directional linear RGB and finite-pixel experiments for S07–S08.

Real SH use l*l+l+m ordering and the Condon–Shortley phase, matching
Graphdeco's real basis through degree 3. Directions point from camera to splat
in world coordinates. This implementation evaluates the Legendre recurrence.
Pixel coordinates have integer centers; covariance entries are in px squared.
"""
import math

import numpy as np


def _degree(degree):
    if isinstance(degree, bool) or degree != int(degree) or not 0 <= degree <= 3:
        raise ValueError("degree must be an integer from 0 to 3")
    return int(degree)


def real_sh_basis(direction, degree=3):
    """Return (..., (degree+1)**2) real SH values for nonzero directions."""
    degree = _degree(degree)
    direction = np.asarray(direction, dtype=float)
    if direction.shape[-1:] != (3,) or not np.isfinite(direction).all():
        raise ValueError("direction must contain finite triples")
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    if np.any(length == 0) or not np.isfinite(length).all():
        raise ValueError("direction must be nonzero")
    x, y, z = np.moveaxis(direction / length, -1, 0)
    phi = np.arctan2(y, x)
    radial = np.sqrt(np.maximum(0, 1 - z * z))
    basis = np.zeros(direction.shape[:-1] + ((degree + 1) ** 2,))
    pmm = np.ones_like(z)
    for m in range(degree + 1):
        if m:
            pmm = -(2 * m - 1) * radial * pmm
        previous, current = None, pmm
        for ell in range(m, degree + 1):
            if ell == m:
                polynomial = pmm
            elif ell == m + 1:
                polynomial = (2 * m + 1) * z * pmm
            else:
                polynomial = ((2 * ell - 1) * z * current
                              - (ell + m - 1) * previous) / (ell - m)
            normalization = math.sqrt((2 * ell + 1) / (4 * math.pi)
                                      * math.factorial(ell - m) / math.factorial(ell + m))
            index = ell * ell + ell
            if m == 0:
                basis[..., index] = normalization * polynomial
            else:
                scale = math.sqrt(2) * normalization * polynomial
                basis[..., index - m] = scale * np.sin(m * phi)
                basis[..., index + m] = scale * np.cos(m * phi)
            previous, current = current, polynomial
    return basis


def evaluate_sh(coefficients, direction, degree=None, offset=.5, clip=False):
    """Evaluate one splat's (K,3) coefficients; clip=False exposes overshoot."""
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.ndim != 2 or coefficients.shape[1] != 3 or not np.isfinite(coefficients).all():
        raise ValueError("coefficients must be a finite (K,3) array")
    if degree is None:
        degree = math.isqrt(len(coefficients)) - 1
    degree = _degree(degree)
    if len(coefficients) != (degree + 1) ** 2 or not math.isfinite(offset):
        raise ValueError("coefficient count must match degree and offset must be finite")
    color = real_sh_basis(direction, degree) @ coefficients + offset
    return np.clip(color, 0, 1) if clip else color


def fit_sh(directions, colors, degree=3, ridge=0., offset=.5):
    """SVD least squares. Ridge penalizes every coefficient, including DC.

    The rank and condition describe the unregularized observation matrix;
    regularization does not create missing directional evidence.
    """
    design = real_sh_basis(directions, degree)
    colors = np.asarray(colors, dtype=float)
    if design.ndim != 2 or len(design) == 0 or colors.shape != (len(design), 3):
        raise ValueError("directions must be (N,3) and colors (N,3), N > 0")
    if not np.isfinite(colors).all() or not math.isfinite(ridge) or ridge < 0 or not math.isfinite(offset):
        raise ValueError("colors and offset must be finite, ridge nonnegative")
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    threshold = max(design.shape) * np.finfo(float).eps * singular[0]
    active = singular > threshold
    gains = np.where(active, singular / (singular * singular + ridge + (~active)), 0)
    coefficients = (vt.T * gains) @ u.T @ (colors - offset)
    residual = design @ coefficients + offset - colors
    rank = int(active.sum())
    condition = float(singular[0] / singular[-1]) if rank == design.shape[1] else float("inf")
    return {"coefficients": coefficients, "rank": rank, "singular_values": singular,
            "condition": condition, "residual": residual,
            "rmse": float(np.sqrt(np.mean(residual ** 2)))}


def _covariance(covariance_px2):
    covariance = np.asarray(covariance_px2, dtype=float)
    if (covariance.shape != (2, 2) or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14)):
        raise ValueError("covariance must be finite symmetric 2x2")
    if np.min(np.linalg.eigvalsh(covariance)) <= 0:
        raise ValueError("covariance must be positive definite")
    return covariance


def filter_covariance(covariance_px2, filter_variance=1 / 12):
    """Convolve with a unit-integral Gaussian; 1/12 matches box second moment.

    This is not an exact box integral and not the full 3D Mip-Splatting method.
    amplitude_scale preserves the continuous integral of an isolated footprint.
    """
    covariance = _covariance(covariance_px2)
    if not math.isfinite(filter_variance) or filter_variance < 0:
        raise ValueError("filter_variance must be finite and nonnegative")
    filtered = covariance + np.eye(2) * filter_variance
    return {"covariance": filtered,
            "amplitude_scale": float(np.sqrt(np.linalg.det(covariance) / np.linalg.det(filtered)))}


def gaussian_footprint(points_px, center_px, covariance_px2):
    """Unit-peak Gaussian, with no radius truncation, alpha or clipping."""
    covariance = _covariance(covariance_px2)
    points, center = np.asarray(points_px, dtype=float), np.asarray(center_px, dtype=float)
    if points.shape[-1:] != (2,) or center.shape != (2,) or not np.isfinite(points).all() or not np.isfinite(center).all():
        raise ValueError("points must end in two coordinates and center must be a finite pair")
    delta = points - center
    return np.exp(-.5 * np.einsum("...i,ij,...j->...", delta, np.linalg.inv(covariance), delta))


def gaussian_pixel_average(pixel_centers, center_px, covariance_px2, samples=32):
    """Midpoint quadrature over each unit square; samples is per axis.

    Averages an isolated footprint. Averaging each layer before compositing is
    in general different from compositing subpixels before the final average.
    """
    if isinstance(samples, bool) or samples != int(samples) or not 1 <= samples <= 512:
        raise ValueError("samples must be an integer from 1 to 512")
    centers = np.asarray(pixel_centers, dtype=float)
    _covariance(covariance_px2)
    offsets = (np.arange(int(samples)) + .5) / samples - .5
    result = np.zeros(centers.shape[:-1])
    # Streaming avoids an image-height x image-width x samples**2 allocation.
    for dy in offsets:
        points = centers[..., None, :] + np.stack([offsets, np.full_like(offsets, dy)], axis=-1)
        result += gaussian_footprint(points, center_px, covariance_px2).mean(axis=-1)
    return result / samples


def axis_aligned_pixel_average(pixel_centers, center_px, sigma_px):
    """Independent analytic reference: product of two Gaussian erf integrals."""
    centers, center = np.asarray(pixel_centers, float), np.asarray(center_px, float)
    sigma = np.asarray(sigma_px, float)
    if centers.shape[-1:] != (2,) or center.shape != (2,) or sigma.shape != (2,):
        raise ValueError("centers must end in pairs; center and sigma must be pairs")
    if not np.isfinite(centers).all() or not np.isfinite(center).all() or not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("inputs must be finite and sigmas positive")
    erf = np.vectorize(math.erf, otypes=[float])
    upper = (centers + .5 - center) / (math.sqrt(2) * sigma)
    lower = (centers - .5 - center) / (math.sqrt(2) * sigma)
    integrals = sigma * math.sqrt(math.pi / 2) * (erf(upper) - erf(lower))
    return np.prod(integrals, axis=-1)
