"""Inspectable two-view geometry, tracks and a small bundle-adjustment solver.

Coordinates follow the course: right, down, forward; integer pixel centers.
Poses are world-to-camera [rx, ry, rz, tx, ty, tz], angles in degrees,
R = Rz @ Ry @ Rx. Intrinsics are [fx, fy, cx, cy] in pixels. Inputs to
these pinhole experiments have already been undistorted. No camera or point
from an evaluation view enters bundle_adjust unless explicitly supplied.
"""
from __future__ import annotations

import numpy as np
from calibration_math import euler_matrix, matrix_euler, finite_jacobian


def intrinsic_matrix(intrinsics):
    k = np.asarray(intrinsics, dtype=float)
    if k.shape == (3, 3):
        if not np.all(np.isfinite(k)) or abs(np.linalg.det(k)) < 1e-12:
            raise ValueError("Intrinsics must be finite and invertible")
        return k.copy()
    if k.shape != (4,) or not np.all(np.isfinite(k)) or np.any(k[:2] <= 0):
        raise ValueError("Expected positive focal lengths and four finite intrinsics")
    fx, fy, cx, cy = k
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def skew(vector):
    x, y, z = np.asarray(vector, dtype=float)
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def pose_matrix(pose):
    p = np.asarray(pose, dtype=float)
    if p.shape != (6,) or not np.all(np.isfinite(p)):
        raise ValueError("A pose contains six finite numbers")
    return np.column_stack([euler_matrix(p[:3]), p[3:]])


def camera_center(pose):
    p = pose_matrix(pose)
    return -p[:, :3].T @ p[:, 3]


def normalized_pixels(pixels, intrinsics):
    xy = np.asarray(pixels, dtype=float)
    homogeneous = np.column_stack([xy, np.ones(len(xy))])
    rays = homogeneous @ np.linalg.inv(intrinsic_matrix(intrinsics)).T
    return rays[:, :2] / rays[:, 2, None]


def essential_from_fundamental(fundamental, k1, k2):
    """K2.T F K1, projected onto the equal-two-singular-values constraint."""
    f = np.asarray(fundamental, dtype=float)
    if f.shape != (3, 3) or not np.all(np.isfinite(f)):
        raise ValueError("Fundamental matrix must be finite and 3 by 3")
    amplitude = np.max(np.abs(f))
    if amplitude == 0:
        raise ValueError("A zero fundamental matrix cannot determine an essential matrix")
    # F has the same arbitrary nonzero scale as E. Normalize before applying
    # calibration so an otherwise valid tiny matrix does not fail a rank test.
    raw = intrinsic_matrix(k2).T @ (f/amplitude) @ intrinsic_matrix(k1)
    u, singular, vt = np.linalg.svd(raw)
    if singular[0] < 1e-12:
        raise ValueError("A zero essential matrix cannot determine a translation direction")
    scale = (singular[0] + singular[1])/2
    return u @ np.diag([scale, scale, 0.]) @ vt


def decompose_essential(essential):
    """Return four {R,t} hypotheses, X2 = R X1 + t, with unit-length t."""
    e = np.asarray(essential, dtype=float)
    if e.shape != (3, 3) or not np.all(np.isfinite(e)):
        raise ValueError("Essential matrix must be finite and 3 by 3")
    amplitude = np.max(np.abs(e))
    if amplitude == 0:
        raise ValueError("A zero essential matrix cannot determine a translation direction")
    # Epipolar matrices have arbitrary nonzero scale. Normalizing by the
    # largest entry also avoids underflow for very small but valid matrices.
    e = e/amplitude
    u, singular, vt = np.linalg.svd(e)
    if singular[1] <= max(1e-12, singular[0]*1e-8):
        raise ValueError("An essential matrix needs two nonzero singular values")
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1
    w = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    result = []
    for r in (u @ w @ vt, u @ w.T @ vt):
        for sign in (1., -1.):
            result.append({"R": r.copy(), "t": sign*u[:, 2]})
    return result


def triangulate_linear(normalized, extrinsics):
    """Homogeneous DLT; one dimensionless ray observation per 3x4 extrinsic."""
    xy, projections = np.asarray(normalized, float), np.asarray(extrinsics, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or projections.shape != (len(xy), 3, 4):
        raise ValueError("Triangulation needs two or more matched rays and extrinsics")
    if not np.all(np.isfinite(xy)) or not np.all(np.isfinite(projections)):
        raise ValueError("Triangulation inputs must be finite")
    rows = [row for (x, y), p in zip(xy, projections)
            for row in (x*p[2]-p[0], y*p[2]-p[1])]
    a = np.array(rows)
    _, singular, vt = np.linalg.svd(a, full_matrices=True)
    homogeneous = vt[-1]
    if abs(homogeneous[3]) < 1e-10 or singular[-2] < 1e-10:
        raise ValueError("Parallel rays or coincident cameras do not determine a finite point")
    return homogeneous[:3]/homogeneous[3], singular


def _project(points, poses, intrinsics):
    """Projection with signed depths, used for diagnosing invalid hypotheses."""
    points, poses = np.asarray(points, float), np.asarray(poses, float)
    k = np.asarray(intrinsics, float)
    if k.shape == (4,):
        k = np.tile(k, (len(poses), 1))
    camera_points = np.array([points @ euler_matrix(p[:3]).T+p[3:] for p in poses])
    depth = camera_points[:, :, 2]
    if np.any(np.abs(depth) < 1e-10):
        raise ValueError("A point lies on a camera plane")
    uv = camera_points[:, :, :2]/depth[:, :, None]
    uv = uv*k[:, None, :2]+k[:, None, 2:]
    return uv, depth


def project_scene(points, poses, intrinsics):
    """Return pixels with shape (cameras, points, 2); require positive depths."""
    pixels, depth = _project(points, poses, intrinsics)
    if np.any(depth <= 0):
        raise ValueError("Visible scene points need positive camera depths")
    return pixels


def ray_angle_degrees(point, centers):
    """Largest acute angle between ray lines, treating 0 and 180 deg as weak.

    Opposite viewing directions can be almost collinear too. The useful
    triangulation angle for a pair is min(theta, 180-theta), in [0, 90].
    """
    rays = np.asarray(point, float)-np.asarray(centers, float)
    norm = np.linalg.norm(rays, axis=1)
    if np.any(norm < 1e-12):
        return 0.
    rays = rays/norm[:, None]
    cosine = np.clip(np.abs(rays @ rays.T), 0, 1)
    return float(np.rad2deg(np.arccos(np.min(cosine))))


def choose_relative_pose(essential, pixels1, pixels2, k1, k2, minimum_angle_deg=.5):
    """Cheirality and parallax diagnostics, not a blanket validity certificate.

    The result's accepted flag is only a depth/parallax check. Planarity,
    feature mistakes, calibration and sample coverage remain separate checks.
    """
    a, b = normalized_pixels(pixels1, k1), normalized_pixels(pixels2, k2)
    if len(a) != len(b) or len(a) < 1:
        raise ValueError("Matched observations must have equal nonzero length")
    first = np.column_stack([np.eye(3), np.zeros(3)])
    hypotheses = []
    for hypothesis in decompose_essential(essential):
        r, t = hypothesis["R"], hypothesis["t"]
        second = np.column_stack([r, t])
        points, positive, angles = [], [], []
        for x, y in zip(a, b):
            try:
                point, _ = triangulate_linear([x, y], [first, second])
                good = bool(point[2] > 1e-8 and (r @ point+t)[2] > 1e-8)
                angle = ray_angle_degrees(point, [[0, 0, 0], -r.T @ t])
            except ValueError:
                point, good, angle = np.full(3, np.nan), False, 0.
            points.append(point); positive.append(good); angles.append(angle)
        mask = np.asarray(positive)
        median = float(np.median(np.asarray(angles)[mask])) if mask.any() else 0.
        hypotheses.append({**hypothesis, "points": np.array(points), "positive": mask,
                           "positive_count": int(mask.sum()), "median_angle_deg": median})
    order = sorted(range(4), key=lambda i: hypotheses[i]["positive_count"], reverse=True)
    best = hypotheses[order[0]]
    unique = best["positive_count"] > hypotheses[order[1]]["positive_count"]
    accepted = bool(unique and best["positive_count"] >= .9*len(a)
                    and best["median_angle_deg"] >= minimum_angle_deg)
    return {**best, "hypotheses": hypotheses, "selected_index": order[0],
            "accepted": accepted, "unique_depth_choice": unique,
            "minimum_angle_deg": minimum_angle_deg}


def triangulate_multiview(pixels, poses, intrinsics, refine=True):
    """Fit one point; DLT start followed by unweighted pixel reprojection LM."""
    uv, poses = np.asarray(pixels, float), np.asarray(poses, float)
    k = np.asarray(intrinsics, float)
    if k.shape == (4,):
        k = np.tile(k, (len(poses), 1))
    rays = np.array([normalized_pixels([v], kk)[0] for v, kk in zip(uv, k)])
    point, singular = triangulate_linear(rays, [pose_matrix(p) for p in poses])
    linear = point.copy()
    damping = 1e-4
    def residual(p):
        prediction, depth = _project(np.asarray(p)[None], poses, k)
        if np.any(depth <= 0):
            raise ValueError("Triangulated point has nonpositive depth")
        return (prediction[:, 0]-uv).ravel()
    # A behind-camera DLT result is a failed track, not a point to repair blindly.
    residual(point)
    if refine:
        for _ in range(20):
            error = residual(point)
            jacobian = finite_jacobian(residual, point, epsilon=1e-6)
            delta = np.linalg.lstsq(np.vstack([jacobian, np.sqrt(damping)*np.eye(3)]),
                                    np.r_[-error, np.zeros(3)], rcond=None)[0]
            try:
                trial = residual(point+delta)
                accepted = trial @ trial < error @ error
            except ValueError:
                accepted = False
            if accepted:
                point += delta; damping = max(1e-12, damping/3)
            else:
                damping *= 10
            if np.linalg.norm(delta) < 1e-10:
                break
    prediction, depth = _project(point[None], poses, k)
    residuals = prediction[:, 0]-uv
    return {"point": point, "linear_point": linear, "singular_values": singular,
            "residuals_px": residuals, "rms_px": float(np.sqrt(np.mean(np.sum(residuals**2, axis=1)))),
            "depths": depth[:, 0],
            "angle_deg": ray_angle_degrees(point, [camera_center(p) for p in poses])}


def build_tracks(edges):
    """Merge trusted pair links deterministically, rejecting same-image conflicts.

    Edges contain two (image_id, feature_id) keys. Sorting makes track IDs
    independent of input ordering. This resolves bookkeeping, not descriptor
    ambiguity: a conflict rejects the whole proposed merge, it never guesses
    which measurement is physically correct.
    """
    edges = sorted({tuple(sorted((tuple(a), tuple(b)))) for a, b in edges})
    nodes = sorted({node for edge in edges for node in edge})
    groups = {node: {node} for node in nodes}
    owner = {node: node for node in nodes}
    rejected = []
    for a, b in edges:
        ga, gb = owner[a], owner[b]
        if ga == gb:
            continue
        merged = groups[ga] | groups[gb]
        images = [node[0] for node in merged]
        if len(images) != len(set(images)):
            rejected.append({"edge": [a, b], "reason": "two features from one image"})
            continue
        keep, drop = min(ga, gb), max(ga, gb)
        groups[keep] = merged; del groups[drop]
        for node in merged:
            owner[node] = keep
    members = sorted([sorted(v) for v in groups.values() if len(v) >= 2])
    return {"tracks": [{"id": i, "observations": group} for i, group in enumerate(members)],
            "rejected": rejected, "singletons": sorted(next(iter(v)) for v in groups.values() if len(v) == 1)}


def huber_cost(residuals, delta=2.):
    """Sum radial Huber costs, residual pairs and delta measured in pixels."""
    if delta <= 0:
        raise ValueError("Huber threshold must be positive")
    lengths = np.linalg.norm(np.asarray(residuals, float).reshape(-1, 2), axis=1)
    return float(np.sum(np.where(lengths <= delta, .5*lengths**2,
                                 delta*(lengths-.5*delta))))


def bundle_residuals(points, poses, intrinsics, observations):
    predicted, depths = _project(points, poses, intrinsics)
    camera_ids = np.array([o["camera"] for o in observations], dtype=int)
    point_ids = np.array([o["point"] for o in observations], dtype=int)
    if np.any(depths[camera_ids, point_ids] <= 0):
        raise ValueError("Observed points need positive depth")
    measured = np.array([o["uv"] for o in observations], dtype=float)
    return predicted[camera_ids, point_ids]-measured


def bundle_adjust(points, poses, intrinsics, observations, steps=25, huber_delta=2., damping=.1):
    """Small dense, inspectable IRLS/LM experiment with an explicit gauge.

    Pose 0 is fixed. The x translation of pose 1 is fixed and must be nonzero;
    it selects a scale in the first camera's frame when pose 0 is identity.
    A general production solver uses a suitable baseline constraint and sparse
    factorization. Here pose 0 must be identity, so this gauge is unambiguous.
    """
    points, poses = np.asarray(points, float).copy(), np.asarray(poses, float).copy()
    if points.ndim != 2 or points.shape[1] != 3 or poses.ndim != 2 or poses.shape[1] != 6:
        raise ValueError("Points must be N by 3 and poses M by 6")
    if len(poses) < 2 or not np.allclose(poses[0], 0, atol=1e-12) or abs(poses[1, 3]) < 1e-8:
        raise ValueError("This lesson fixes identity pose 0 and a nonzero pose-1 tx")
    if len(observations) == 0 or not np.all(np.isfinite(points)) or not np.all(np.isfinite(poses)) or huber_delta <= 0:
        raise ValueError("Finite points, observations and a positive Huber threshold are required")
    if int(steps) != steps or steps < 0 or damping <= 0:
        raise ValueError("Steps must be a nonnegative integer and damping positive")
    keys = set()
    for observation in observations:
        c, p, uv = observation['camera'], observation['point'], observation['uv']
        if not isinstance(c, (int, np.integer)) or not isinstance(p, (int, np.integer)) or not 0 <= c < len(poses) or not 0 <= p < len(points):
            raise ValueError("Observation indices must identify an existing camera and point")
        if np.asarray(uv).shape != (2,) or not np.all(np.isfinite(uv)) or (c, p) in keys:
            raise ValueError("Each camera-point observation needs one finite pixel pair")
        keys.add((c, p))
    counts = np.bincount([o["point"] for o in observations], minlength=len(points))
    if len(counts) != len(points) or np.any(counts < 2):
        raise ValueError("Each point needs at least two observations")
    # Every disconnected component otherwise keeps its own similarity gauge.
    cameras_seen, points_seen = {0}, set()
    for _ in range(len(poses)+len(points)):
        for c, p in keys:
            if c in cameras_seen: points_seen.add(p)
            if p in points_seen: cameras_seen.add(c)
    if len(cameras_seen) != len(poses) or len(points_seen) != len(points):
        raise ValueError("A single fixed gauge requires a connected camera-point graph")
    n_pose = 6*(len(poses)-1)
    full = np.r_[poses[1:].ravel(), points.ravel()]
    free = np.array([i for i in range(len(full)) if i != 3])
    q = full[free].copy()
    scales_full = np.r_[np.tile([1., 1., 1., .1, .1, .1], len(poses)-1), np.full(points.size, .1)]
    scales = scales_full[free]
    def unpack(values):
        p = full.copy(); p[free] = values
        return p[n_pose:].reshape(points.shape), np.vstack([poses[0], p[:n_pose].reshape(-1, 6)])
    def residual(values):
        pp, cc = unpack(values)
        return bundle_residuals(pp, cc, intrinsics, observations).ravel()
    trace = []
    for step in range(steps):
        r = residual(q)
        norms = np.linalg.norm(r.reshape(-1, 2), axis=1)
        weights = np.minimum(1., huber_delta/np.maximum(norms, 1e-15))
        sqrt_weights = np.repeat(np.sqrt(weights), 2)
        j = finite_jacobian(residual, q, scales, epsilon=1e-5)
        a = sqrt_weights[:, None]*j
        b = sqrt_weights*r
        delta = np.linalg.lstsq(np.vstack([a, np.sqrt(damping)*np.eye(len(q))]),
                                np.r_[-b, np.zeros(len(q))], rcond=None)[0]
        before = huber_cost(r, huber_delta)
        candidate = q+scales*delta
        try:
            after = huber_cost(residual(candidate), huber_delta)
        except ValueError:
            after = float("inf")
        accepted = bool(after < before)
        trace.append({"step": step+1, "cost_before": before, "cost_candidate": after,
                      "accepted": accepted, "damping": damping,
                      "rms_px": float(np.sqrt(np.mean(norms**2)))})
        if step == 0:
            first = {"jacobian_scaled": j, "weights": weights, "residual": r,
                     "delta_scaled": delta, "parameter_scales": scales,
                     "free_full_indices": free, "jacobian_rank": int(np.linalg.matrix_rank(j)),
                     "jacobian_singular_values": np.linalg.svd(j, compute_uv=False)}
        if accepted:
            q = candidate; damping = max(1e-10, damping/3)
        else:
            damping *= 10
        if np.linalg.norm(delta) < 1e-8:
            break
    refined_points, refined_poses = unpack(q)
    return {"points": refined_points, "poses": refined_poses, "trace": trace,
            "first_step": first if steps else None,
            "residuals_px": residual(q).reshape(-1, 2),
            "gauge": {"fixed_camera": 0, "fixed_camera1_tx": float(poses[1, 3])}}


def synthetic_bundle(noise_px=.05, outlier_px=0., seed=17, count=8):
    """Known 3-D answer, three fitting views, one independently scored view."""
    rng = np.random.default_rng(seed)
    if count < 6:
        raise ValueError("The scene needs at least six points spread in depth")
    points = np.column_stack([rng.uniform(-.7, .7, count), rng.uniform(-.45, .45, count), rng.uniform(3., 5., count)])
    poses = np.array([[0, 0, 0, 0, 0, 0], [0, 3, 0, -.6, .02, .01], [-2, -4, 1, .5, -.1, .06]], float)
    heldout_pose = np.array([2, 1, -1, .2, .25, -.05], float)
    k = np.array([800., 800., 319.5, 239.5])
    exact = project_scene(points, poses, k)
    measured = exact+rng.normal(0, noise_px, exact.shape)
    measured[2, 3] += [outlier_px, -.75*outlier_px]
    observations = [{"camera": c, "point": p, "uv": measured[c, p].tolist()}
                    for c in range(3) for p in range(len(points))]
    initial_points = points+rng.normal(0, .045, points.shape)
    initial_poses = poses.copy()
    initial_poses[1:] += [[.4, -.3, .2, 0, .025, -.035], [-.3, .4, -.2, -.03, .02, .04]]
    return {"points_true": points, "poses_true": poses, "points_initial": initial_points,
            "poses_initial": initial_poses, "intrinsics": k, "observations": observations,
            "heldout_pose": heldout_pose,
            "heldout_pixels": project_scene(points, [heldout_pose], k)[0],
            "noise_px": noise_px, "outlier_px": outlier_px, "seed": seed}


def scene_errors(points, poses, fixture):
    """Synthetic-only independent camera/shape errors, in the fixed true gauge."""
    points, poses = np.asarray(points), np.asarray(poses)
    shape_rmse = np.sqrt(np.mean(np.sum((points-fixture["points_true"])**2, axis=1)))
    centers = np.array([camera_center(p) for p in poses])
    true_centers = np.array([camera_center(p) for p in fixture["poses_true"]])
    camera_rmse = np.sqrt(np.mean(np.sum((centers-true_centers)**2, axis=1)))
    angles = []
    for estimate, truth in zip(poses, fixture["poses_true"]):
        relative = euler_matrix(estimate[:3]) @ euler_matrix(truth[:3]).T
        angles.append(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1))))
    prediction = project_scene(points, [fixture["heldout_pose"]], fixture["intrinsics"])[0]
    heldout_rms = np.sqrt(np.mean(np.sum((prediction-fixture["heldout_pixels"])**2, axis=1)))
    return {"shape_rmse_units": float(shape_rmse), "camera_center_rmse_units": float(camera_rmse),
            "rotation_rmse_deg": float(np.sqrt(np.mean(np.square(angles)))),
            "heldout_rms_px": float(heldout_rms)}


def browser_fixture():
    """JSON-ready shared measurements and numerical references for the web lab."""
    data = synthetic_bundle()
    fitted = bundle_adjust(data['points_initial'], data['poses_initial'], data['intrinsics'], data['observations'])
    payload = {**data, "reference": {"points": fitted['points'], "poses": fitted['poses'],
               "first_step": fitted['first_step'], "trace": fitted['trace'],
               "errors_before": scene_errors(data['points_initial'], data['poses_initial'], data),
               "errors_after": scene_errors(fitted['points'], fitted['poses'], data)}}
    def native(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, dict): return {key: native(v) for key, v in value.items()}
        if isinstance(value, list): return [native(v) for v in value]
        return value
    return native(payload)
