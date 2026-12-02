"""Volume and pinhole projection for the rendering chapters.

Column vectors; camera axes right/down/forward; quaternion order w,x,y,z.
Lengths share one world unit, intrinsics use pixels and integer pixel centers.
The projected Gaussian is a local affine approximation, not an exact integral.
"""
import numpy as np

from geometry3d import axis_angle_quaternion, quaternion_matrix, projection_jacobian


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


def normalize_quaternion(quaternion):
    """Normalize wxyz safely even for very large/small finite components."""
    q = _array(quaternion, (4,), "quaternion")
    largest = np.max(np.abs(q))
    if largest == 0:
        raise ValueError("quaternion must be nonzero")
    q = q / largest
    return q / np.linalg.norm(q)


def _covariance(value, dimension):
    cov = _array(value, (dimension, dimension), "covariance")
    if not np.allclose(cov, cov.T, rtol=1e-12, atol=1e-14):
        raise ValueError("covariance must be symmetric")
    cov = (cov + cov.T) / 2
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite") from error
    return cov


def _rotation(value):
    matrix = _array(value, (3, 3), "world-to-camera rotation")
    if not (np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-10, rtol=1e-10)
            and np.isclose(np.linalg.det(matrix), 1, atol=1e-10, rtol=1e-10)):
        raise ValueError("world-to-camera matrix must be a proper rotation")
    return matrix


def covariance_from_scale_rotation(scales, quaternion):
    """R diag(s_x²,s_y²,s_z²) R.T; scales are strictly positive lengths."""
    s = _array(scales, (3,), "scales")
    if np.any(s <= 0):
        raise ValueError("scales must be positive")
    basis = quaternion_matrix(normalize_quaternion(quaternion)) * s
    return _covariance(basis @ basis.T, 3)


def principal_axes(covariance):
    """Descending scales and unit direction columns. Signs are arbitrary."""
    eigenvalues, directions = np.linalg.eigh(_covariance(covariance, 3))
    order = np.argsort(eigenvalues)[::-1]
    return {"scales": np.sqrt(eigenvalues[order]), "directions": directions[:, order]}


def gaussian_shape(point, mean, covariance):
    """Unnormalized shape with peak one; it has no probability-density factor."""
    delta = _array(point, (3,), "point") - _array(mean, (3,), "mean")
    cov = _covariance(covariance, 3)
    return float(np.exp(-0.5 * (delta @ np.linalg.solve(cov, delta))))


def intrinsics_tuple(intrinsics):
    """Accept (fx,fy,cx,cy) or an unskewed 3×3 pinhole K."""
    k = np.asarray(intrinsics, dtype=float)
    if k.shape == (3, 3):
        if not np.all(np.isfinite(k)) or not np.array_equal(k[[0,1,2,2,2],[1,0,0,1,2]], [0,0,0,0,1]):
            raise ValueError("K must be an unskewed pinhole matrix")
        k = k[[0,1,0,1],[0,1,2,2]]
    k = _array(k, (4,), "intrinsics")
    if np.any(k[:2] <= 0):
        raise ValueError("focal lengths must be positive")
    return k


def camera_geometry(mean_world, covariance_world, world_to_camera=None, camera_center=(0,0,0)):
    """Transform center and offsets consistently: W(mu-C), W Sigma W.T."""
    w = _rotation(np.eye(3) if world_to_camera is None else world_to_camera)
    mean = _array(mean_world, (3,), "mean")
    center = _array(camera_center, (3,), "camera center")
    cov = _covariance(covariance_world, 3)
    return w @ (mean-center), w @ cov @ w.T


def conic_from_covariance(covariance):
    """Inverse 2D covariance in inverse square pixels, and determinant in px⁴."""
    cov = _covariance(covariance, 2)
    a, b, d = cov[0,0], cov[0,1], cov[1,1]
    determinant = float(a*d-b*b)
    if not np.isfinite(determinant) or determinant <= 0:
        raise ValueError("projected covariance is numerically singular")
    return np.array([[d,-b],[-b,a]]) / determinant, determinant


def footprint_intersects_image(center, conic, image_size, support_sigma=3):
    """Exact intersection of the affine support ellipse with the image rectangle."""
    uv = _array(center, (2,), "screen center")
    q = _covariance(conic, 2)
    size = _array(image_size, (2,), "image size")
    if np.any(size <= 0) or np.any(size != np.floor(size)):
        raise ValueError("image dimensions must be positive integers")
    if not np.isfinite(support_sigma) or support_sigma <= 0:
        raise ValueError("support_sigma must be positive")
    lo, hi = -0.5-uv, size-0.5-uv
    if np.all(lo <= 0) and np.all(hi >= 0):
        return True
    candidates = []
    for x in (lo[0], hi[0]):
        candidates.append(np.array([x, np.clip(-q[0,1]*x/q[1,1], lo[1], hi[1])]))
    for y in (lo[1], hi[1]):
        candidates.append(np.array([np.clip(-q[0,1]*y/q[0,0], lo[0], hi[0]), y]))
    return bool(min(p @ q @ p for p in candidates) <= support_sigma**2)


def project_gaussian(mean_world, covariance_world, world_to_camera=None, camera_center=(0,0,0),
                     intrinsics=(80,80,100,60), near=0.05, image_size=None,
                     support_sigma=3, pixel_variance=0):
    """Project one Gaussian and retain the intermediate quantities for inspection.

    A clipped center returns valid=False. A support shell crossing near is flagged,
    not repaired; this renderer does not clip an ellipsoid or integrate its rays.
    bounds=[min_u,min_v,max_u,max_v] encloses the chosen affine support ellipse.
    pixel_variance is an optional isotropic screen filter in px² (zero by default).
    """
    if not np.isfinite(near) or near < 0:
        raise ValueError("near must be nonnegative")
    if not np.isfinite(support_sigma) or support_sigma <= 0:
        raise ValueError("support_sigma must be positive")
    if not np.isfinite(pixel_variance) or pixel_variance < 0:
        raise ValueError("pixel_variance must be nonnegative")
    fx, fy, cx, cy = intrinsics_tuple(intrinsics)
    mean, cov = camera_geometry(mean_world, covariance_world, world_to_camera, camera_center)
    if image_size is not None:
        size = _array(image_size, (2,), "image size")
        if np.any(size <= 0) or np.any(size != np.floor(size)):
            raise ValueError("image dimensions must be positive integers")
    result = {"camera_mean": mean, "camera_covariance": cov, "depth": float(mean[2]),
              "support_crosses_near": bool(mean[2]-support_sigma*np.sqrt(cov[2,2]) <= near)}
    if mean[2] <= near:
        return {**result, "valid": False, "reason": "center_clipped", "intersects_image": False}
    uv = np.array([cx,cy]) + np.array([fx,fy])*mean[:2]/mean[2]
    j = projection_jacobian(mean, [fx,fy])
    projected = j @ cov @ j.T + pixel_variance*np.eye(2)
    conic, determinant = conic_from_covariance(projected)
    radius = support_sigma*np.sqrt(np.diag(projected))
    visible = None if image_size is None else footprint_intersects_image(uv, conic, image_size, support_sigma)
    return {**result, "valid": True, "reason": None, "center": uv, "jacobian": j,
            "covariance": projected, "conic": conic, "determinant": determinant,
            "bounds": np.r_[uv-radius, uv+radius], "intersects_image": visible}
