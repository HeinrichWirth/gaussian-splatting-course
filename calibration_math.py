"""Small camera-calibration experiments used by G, M and R.

Camera axes point right, down, forward. Pixel centers have integer coordinates.
The six pose numbers here map board/world points into the camera, not vice versa:
Euler angles in degrees (Rz @ Ry @ Rx), then translation in board units.
"""
from __future__ import annotations

import numpy as np


def euler_matrix(angles_deg):
    x, y, z = np.deg2rad(np.asarray(angles_deg, dtype=float))
    cx, cy, cz = np.cos([x, y, z]); sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def matrix_euler(matrix):
    """Inverse for the lesson poses, away from the +/-90 degree gimbal lock."""
    r = np.asarray(matrix, dtype=float)
    y = np.arcsin(np.clip(-r[2, 0], -1, 1))
    if abs(np.cos(y)) < 1e-8:
        raise ValueError("Euler coordinates are singular at this rotation")
    return np.rad2deg([np.arctan2(r[2, 1], r[2, 2]), y,
                      np.arctan2(r[1, 0], r[0, 0])])


def distort_normalized(xy, coefficients=(0, 0, 0, 0, 0)):
    xy = np.asarray(xy, dtype=float)
    k1, k2, p1, p2, k3 = np.pad(np.asarray(coefficients, float), (0, 5-len(coefficients)))
    x, y = xy[..., 0], xy[..., 1]
    r2 = x*x + y*y
    radial = 1 + k1*r2 + k2*r2*r2 + k3*r2*r2*r2
    return np.stack([x*radial + 2*p1*x*y + p2*(r2+2*x*x),
                     y*radial + p1*(r2+2*y*y) + 2*p2*x*y], axis=-1)


def undistort_normalized(measured, coefficients, iterations=30, tolerance=1e-10):
    """Fixed-point correction; return the final residual instead of hiding failure."""
    observed = np.asarray(measured, dtype=float)
    estimate = observed.copy()
    for _ in range(iterations):
        correction = observed - distort_normalized(estimate, coefficients)
        if not np.all(np.isfinite(correction)) or np.max(np.abs(correction)) > 1e4:
            break
        estimate += correction
        if np.max(np.abs(correction)) <= tolerance:
            break
    residual = np.linalg.norm(distort_normalized(estimate, coefficients)-observed, axis=-1)
    return estimate, residual


def project_camera(points, intrinsics, distortion=(0, 0, 0, 0, 0)):
    points = np.asarray(points, dtype=float)
    fx, fy, cx, cy = np.asarray(intrinsics, dtype=float)
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("Camera inputs must be finite")
    if fx <= 0 or fy <= 0 or np.any(points[..., 2] <= 0):
        raise ValueError("Focal lengths and all camera depths must be positive")
    normalized = points[..., :2]/points[..., 2, None]
    return distort_normalized(normalized, distortion)*[fx, fy]+[cx, cy]


def project_world(points, intrinsics, pose, distortion=(0, 0, 0, 0, 0)):
    pose = np.asarray(pose, dtype=float)
    camera = np.asarray(points, float) @ euler_matrix(pose[:3]).T + pose[3:]
    return project_camera(camera, intrinsics, distortion)


def crop_resize_intrinsics(intrinsics, crop_xy=(0, 0), scale_xy=(1, 1)):
    fx, fy, cx, cy = intrinsics; left, top = crop_xy; sx, sy = scale_xy
    if sx <= 0 or sy <= 0:
        raise ValueError("Resize scales must be positive")
    return np.array([fx*sx, fy*sy, (cx-left+.5)*sx-.5, (cy-top+.5)*sy-.5])


def residual_metrics(predicted, observed):
    residual = np.asarray(predicted, float)-np.asarray(observed, float)
    if residual.ndim != 2 or residual.shape[1] != 2 or len(residual) == 0:
        raise ValueError("Expected nonempty two-component pixel residuals")
    return {"sse": float(np.sum(residual**2)),
            "component_mae_px": float(np.mean(np.abs(residual))),
            "component_mse_px2": float(np.mean(residual**2)),
            "point_rms_px": float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
            "max_point_error_px": float(np.max(np.linalg.norm(residual, axis=1)))}


def fit_intrinsics(camera_points, observed):
    points, pixels = np.asarray(camera_points, float), np.asarray(observed, float)
    if np.any(points[:, 2] <= 0):
        raise ValueError("Depth must be positive")
    xy = points[:, :2]/points[:, 2, None]
    values, singular = [], []
    for axis in range(2):
        a = np.column_stack([xy[:, axis], np.ones(len(xy))])
        solution, _, rank, s = np.linalg.lstsq(a, pixels[:, axis], rcond=None)
        if rank < 2:
            raise ValueError("Repeated directions cannot separate focal length from principal point")
        values.append(solution); singular.append(s)
    return np.array([values[0][0], values[1][0], values[0][1], values[1][1]]), singular


def finite_jacobian(function, parameters, scales=None, epsilon=1e-5):
    """Derivative with respect to dimensionless increments q: p + scales*q."""
    p = np.asarray(parameters, float)
    scales = np.ones_like(p) if scales is None else np.asarray(scales, float)
    columns = []
    for index in range(len(p)):
        offset = np.zeros_like(p); offset[index] = epsilon*scales[index]
        columns.append((function(p+offset)-function(p-offset))/(2*epsilon))
    return np.column_stack(columns)


def lm_step(function, parameters, scales, damping=1.0):
    """One damped least-squares proposal with an actual-loss acceptance check."""
    p, scales = np.asarray(parameters, float), np.asarray(scales, float)
    if damping < 0 or not np.all(scales > 0):
        raise ValueError("Damping is nonnegative and parameter scales are positive")
    r = np.asarray(function(p), float).ravel()
    j = finite_jacobian(function, p, scales)
    augmented = np.vstack([j, np.sqrt(damping)*np.eye(len(p))])
    target = np.r_[-r, np.zeros(len(p))]
    delta = np.linalg.lstsq(augmented, target, rcond=None)[0]
    candidate = p + scales*delta
    cost = float(r @ r/2)
    try:
        next_r = np.asarray(function(candidate), float).ravel()
        next_cost = float(next_r @ next_r/2)
        if not np.isfinite(next_cost): next_cost = float("inf")
    except (ValueError, FloatingPointError):
        next_cost = float("inf")
    accepted = next_cost < cost
    return {"parameters": candidate if accepted else p.copy(), "candidate": candidate,
            "delta_scaled": delta, "jacobian_scaled": j, "residual": r,
            "cost_before": cost, "cost_candidate": next_cost, "accepted": accepted,
            "damping": float(damping), "next_damping": max(1e-10, damping/3) if accepted else max(1e-6, damping*10),
            "singular_values": np.linalg.svd(j, compute_uv=False)}


def refine(function, initial, scales, steps=35, damping=1):
    p = np.asarray(initial, float).copy(); trace = []
    for index in range(steps):
        state = lm_step(function, p, scales, damping)
        p, damping = state["parameters"], state["next_damping"]
        trace.append({key: state[key] for key in ("cost_before", "cost_candidate", "accepted", "damping")})
        trace[-1]["step"] = index+1
        if state["accepted"] and np.linalg.norm(state["delta_scaled"]) < 1e-9:
            break
    return p, trace


def _normalize_points(points):
    points = np.asarray(points, float)
    center = points.mean(axis=0)
    distance = np.linalg.norm(points-center, axis=1).mean()
    if distance < 1e-12: raise ValueError("Coincident points cannot define a homography")
    scale = np.sqrt(2)/distance
    transform = np.array([[scale, 0, -scale*center[0]], [0, scale, -scale*center[1]], [0, 0, 1]])
    return (points-center)*scale, transform


def fit_homography(board_xy, image_xy):
    """Normalized DLT, retaining singular values for a degeneracy diagnosis."""
    if len(board_xy) < 4: raise ValueError("A planar homography needs at least four point pairs")
    source, ts = _normalize_points(board_xy); target, tt = _normalize_points(image_xy)
    rows = []
    for (x, y), (u, v) in zip(source, target):
        rows.extend([[-x, -y, -1, 0, 0, 0, u*x, u*y, u],
                     [0, 0, 0, -x, -y, -1, v*x, v*y, v]])
    a = np.asarray(rows); _, singular, vt = np.linalg.svd(a, full_matrices=True)
    if np.linalg.matrix_rank(a) < 8:
        raise ValueError("Collinear or repeated points do not constrain a homography")
    h = np.linalg.inv(tt) @ vt[-1].reshape(3, 3) @ ts
    return h/h[2, 2], singular


def intrinsics_from_homographies(homographies):
    """Zhang's orthogonality constraints, with zero skew as an explicit model choice.

Unknown vector: [B11, B22, B13, B23, B33], B=K^-T K^-1.
Distortion is ignored only for this initialization, then refined in pixel space.
"""
    if len(homographies) < 3: raise ValueError("This experiment uses at least three tilted views")
    def v(a, b):
        return np.array([a[0]*b[0], a[1]*b[1], a[0]*b[2]+a[2]*b[0],
                         a[1]*b[2]+a[2]*b[1], a[2]*b[2]])
    rows = []
    for h in homographies:
        a, b = h[:, 0], h[:, 1]
        rows.extend([v(a, b), v(a, a)-v(b, b)])
    matrix = np.asarray(rows)
    norms = np.linalg.norm(matrix, axis=0)
    if np.any(norms < 1e-12): raise ValueError("Views lack independent board tilts")
    _, singular, vt = np.linalg.svd(matrix/norms, full_matrices=False)
    if singular[-2] < 1e-7*singular[0]: raise ValueError("Views do not determine camera intrinsics")
    b11, b22, b13, b23, b33 = vt[-1]/norms
    if b11 < 0: b11, b22, b13, b23, b33 = -np.array([b11, b22, b13, b23, b33])
    scale = b33-b13*b13/b11-b23*b23/b22
    if b22 <= 0 or scale <= 0: raise ValueError("Initialization is not a physical camera")
    return np.array([np.sqrt(scale/b11), np.sqrt(scale/b22), -b13/b11, -b23/b22]), matrix, singular


def pose_from_homography(h, intrinsics):
    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    columns = np.linalg.solve(k, h)
    scale = 2/(np.linalg.norm(columns[:, 0])+np.linalg.norm(columns[:, 1]))
    if columns[2, 2] < 0: scale = -scale
    r1, r2, translation = (columns*scale).T
    approximate = np.column_stack([r1, r2, np.cross(r1, r2)])
    u, _, vt = np.linalg.svd(approximate)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return np.r_[matrix_euler(rotation), translation]


def calibration_residual(parameters, board, observations, distortion_count=4):
    parameters = np.asarray(parameters, float)
    intrinsics = parameters[:4]
    distortion = parameters[4:4+distortion_count]
    poses = parameters[4+distortion_count:].reshape(-1, 6)
    return np.concatenate([(project_world(board, intrinsics, pose, distortion)-observed).ravel()
                           for pose, observed in zip(poses, observations)])


def synthetic_calibration(noise_px=.15):
    board = np.array([[(x-2)*.08, (y-1.5)*.08, 0] for y in range(4) for x in range(5)])
    intrinsics = np.array([650., 670., 319.5, 239.5])
    distortion = np.array([-.18, .035, .001, -.0015])
    poses = np.array([[-16, 18, 4, -.13, -.08, .85], [18, -22, -7, .10, -.04, .95],
                      [-12, -18, 8, -.08, .08, .72], [23, 10, -3, .09, .07, 1.05]])
    observations = []
    for index, pose in enumerate(poses):
        uv = project_world(board, intrinsics, pose, distortion)
        i = np.arange(len(board))
        noise = noise_px*np.column_stack([np.sin(i*1.7+index), np.cos(i*2.1-index)])
        observations.append(uv+noise)
    hs = [fit_homography(board[:, :2], uv)[0] for uv in observations]
    initial_k, constraints, singular = intrinsics_from_homographies(hs)
    initial_poses = np.array([pose_from_homography(h, initial_k) for h in hs])
    initial = np.r_[initial_k, np.zeros(4), initial_poses.ravel()]
    scales = np.r_[[600, 600, 320, 240], [.2, .05, .01, .01], np.tile([20, 20, 20, .2, .2, 1], len(poses))]
    return {"board": board, "intrinsics_true": intrinsics, "distortion_true": distortion,
            "poses_true": poses, "observations": np.asarray(observations), "initial": initial,
            "scales": scales, "homographies": np.asarray(hs), "constraints": constraints,
            "constraint_singular_values": singular,
            "test_pose": np.array([10, -8, 6, .02, -.01, .9])}
