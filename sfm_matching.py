"""Transparent feature matching and eight-point experiments for R04–R05.

Image coordinates use integer pixel centres. F obeys x2.T @ F @ x1 = 0;
all image points used for F must have lens distortion removed first.
These small NumPy routines explain the operations, not replace COLMAP's SIFT
implementation or its robust model selection.
"""
from __future__ import annotations

import math
import numpy as np


def _rows(values, columns=None):
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or not len(a) or (columns is not None and a.shape[1] != columns):
        raise ValueError("Expected a nonempty matrix with the stated number of columns")
    if not np.all(np.isfinite(a)):
        raise ValueError("Values must be finite")
    return a


def image_gradients(gray):
    """Central differences inside an image; one-sided differences at its boundary.

Returns dI/du, dI/dv in intensity units per pixel, with v increasing downwards.
"""
    a = _rows(gray)
    if min(a.shape) < 2:
        raise ValueError("A gradient needs at least two rows and columns")
    gy, gx = np.gradient(a)
    return gx, gy


def structure_tensor(gx, gy, weights=None):
    """Sum w*[gx,gy]*[gx,gy].T over one patch, without hidden smoothing."""
    x, y = np.asarray(gx, float), np.asarray(gy, float)
    if x.shape != y.shape or not x.size or not np.all(np.isfinite([x, y])):
        raise ValueError("Gradient patches must have equal, finite, nonempty shapes")
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    if w.shape != x.shape or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Weights must match the patch and be finite and nonnegative")
    return np.array([[np.sum(w*x*x), np.sum(w*x*y)],
                     [np.sum(w*x*y), np.sum(w*y*y)]])


def normalize_descriptors(rows):
    """Subtract each patch mean and divide by its Euclidean norm.

Constant patches are rejected rather than turned into convincing false matches.
Positive affine brightness changes cancel, but clipping, blur, rotation and
nonuniform illumination do not cancel.
"""
    a = _rows(rows)
    centered = a-a.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("A constant patch has no contrast to normalize")
    return centered/norms


def match_descriptors(a, b, ratio=.8, mutual=True):
    """Nearest/second-nearest Euclidean-distance ratio, then mutual best match.

No normalization is implicit. The ratio applies to distances, not squared SSD.
Exact duplicate best candidates have ratio 1 and are rejected, including 0/0.
"""
    a, b = _rows(a), _rows(b)
    if a.shape[1] != b.shape[1] or len(b) < 2 or not 0 < ratio < 1:
        raise ValueError("Need equal descriptor widths, two target candidates, 0<ratio<1")
    distances = np.linalg.norm(a[:, None, :]-b[None, :, :], axis=2)
    ordered = np.argsort(distances, axis=1, kind="stable")
    first, second = ordered[:, 0], ordered[:, 1]
    row = np.arange(len(a)); d1 = distances[row, first]; d2 = distances[row, second]
    ratios = np.divide(d1, d2, out=np.ones_like(d1), where=d2 > 1e-12)
    is_mutual = np.argmin(distances, axis=0)[first] == row
    accepted = ratios < ratio
    if mutual:
        accepted &= is_mutual
    return {"pairs": np.column_stack([row[accepted], first[accepted]]),
            "distances": distances, "best": first, "second": second,
            "ratios": ratios, "mutual": is_mutual, "accepted": accepted}


def skew(vector):
    """Matrix whose multiplication gives vector cross product: [t]x @ v."""
    t = np.asarray(vector, float)
    if t.shape != (3,) or not np.all(np.isfinite(t)):
        raise ValueError("A finite three-component vector is required")
    x, y, z = t
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def fundamental_from_pose(k1, k2, rotation, translation):
    """F = K2^-T [t]x R K1^-1 for X2 = R X1 + t; arbitrary scale retained."""
    k1, k2, r = (np.asarray(x, float) for x in (k1, k2, rotation))
    if any(x.shape != (3, 3) or not np.all(np.isfinite(x)) for x in (k1, k2, r)):
        raise ValueError("Finite 3 by 3 matrices are required")
    if not np.allclose(r.T@r, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError("Rotation must be orthonormal with determinant +1")
    if np.linalg.norm(translation) <= 1e-12:
        raise ValueError("Pure rotation has no nonzero epipolar matrix")
    return np.linalg.inv(k2).T @ skew(translation) @ r @ np.linalg.inv(k1)


def homogeneous(xy):
    xy = _rows(xy, 2)
    return np.column_stack([xy, np.ones(len(xy))])


def normalize_image_points(xy):
    """Hartley conditioning: mean at zero and mean Euclidean radius sqrt(2).

This numerical normalization is distinct from K^-1 camera normalization.
"""
    xy = _rows(xy, 2)
    center = xy.mean(axis=0)
    radius = np.linalg.norm(xy-center, axis=1).mean()
    if radius <= 1e-12:
        raise ValueError("Coincident points cannot constrain a camera pair")
    scale = np.sqrt(2)/radius
    transform = np.array([[scale, 0, -scale*center[0]],
                          [0, scale, -scale*center[1]], [0, 0, 1]])
    return (xy-center)*scale, transform


def eight_point(xy1, xy2):
    """Fit normalized eight-point F; return F and exposed intermediate matrices.

At least eight pairs are required. Rank<8 is rejected: repeated, collinear or
exactly planar configurations can leave more than one null-space direction.
Noisy planar/pure-rotation samples can pass this check: model competition and
parallax/cheirality checks remain necessary before making a 3D reconstruction.
"""
    p, q = _rows(xy1, 2), _rows(xy2, 2)
    if p.shape != q.shape or len(p) < 8:
        raise ValueError("At least eight equally sized correspondence pairs are required")
    pn, t1 = normalize_image_points(p); qn, t2 = normalize_image_points(q)
    x, y = pn.T; u, v = qn.T
    a = np.column_stack([u*x, u*y, u, v*x, v*y, v, x, y, np.ones(len(p))])
    # Exactly eight rows need the ninth right singular vector. For larger
    # sets, reduced SVD keeps that vector without allocating an N by N U.
    _, singular, vt = np.linalg.svd(a, full_matrices=len(p) == 8)
    rank = int(np.sum(singular > singular[0]*1e-10))
    if rank < 8:
        raise ValueError("Degenerate matches: the design matrix has rank below eight")
    raw = vt[-1].reshape(3, 3)
    left, fs, right = np.linalg.svd(raw)
    fs_rank2 = fs.copy(); fs_rank2[-1] = 0
    rank2 = left @ np.diag(fs_rank2) @ right
    f = t2.T @ rank2 @ t1
    f /= np.linalg.norm(f)
    return f, {"normalized_first": pn, "normalized_second": qn,
               "T1": t1, "T2": t2, "design": a, "rank": rank,
               "singular_values": singular, "F_before_rank2": raw,
               "F_singular_values": fs, "F_normalized_rank2": rank2}


def sampson_distance(fundamental, xy1, xy2):
    """Square root of first-order joint reprojection error, in input pixel units.

A threshold in pixels is compared to this square root. Multiplying F by any
nonzero scalar leaves it unchanged. A zero denominator returns infinity.
"""
    x, y = homogeneous(xy1), homogeneous(xy2)
    f = np.asarray(fundamental, float)
    if x.shape != y.shape or f.shape != (3, 3) or not np.all(np.isfinite(f)):
        raise ValueError("F must be 3 by 3 and point arrays must have equal shapes")
    norm = np.linalg.norm(f)
    if norm <= 1e-300:
        return np.full(len(x), np.inf)
    f = f/norm
    line2, line1 = x @ f.T, y @ f
    error = np.sum(y*line2, axis=1)
    denominator = np.sum(line2[:, :2]**2+line1[:, :2]**2, axis=1)
    return np.sqrt(np.divide(error*error, denominator,
                            out=np.full(len(x), np.inf), where=denominator > 1e-30))


def point_line_distance(line, point):
    """Euclidean distance to a*x+b*y+c=0, in the point's coordinate units."""
    l, p = np.asarray(line, float), np.asarray(point, float)
    if l.shape != (3,) or p.shape != (2,) or not np.all(np.isfinite(l)) or not np.all(np.isfinite(p)):
        raise ValueError("Expected a finite line (a,b,c) and point (u,v)")
    normal = np.linalg.norm(l[:2])
    return float(abs(l[0]*p[0]+l[1]*p[1]+l[2])/normal) if normal > 0 else math.inf


def ransac_iterations(inlier_fraction, confidence=.99, sample_size=8):
    """Independent-draw approximation ceil(log(1-p)/log(1-w**s)).

w**s approximates sampling without replacement within each finite dataset.
An all-inlier sample need not be nondegenerate or numerically accurate.
"""
    w, p, s = float(inlier_fraction), float(confidence), int(sample_size)
    if not 0 <= w <= 1 or not 0 < p < 1 or s < 1 or s != sample_size:
        raise ValueError("Need 0<=w<=1, 0<p<1, and positive integer sample size")
    if w == 0:
        return math.inf
    if w == 1:
        return 1
    probability = w**s
    return math.ceil(math.log1p(-p)/math.log1p(-probability)) if probability else math.inf


def ransac_fundamental(xy1, xy2, threshold_px=1., confidence=.99, max_trials=3000, seed=7):
    """Seeded eight-point RANSAC, followed by an accepted all-inlier refit.

The capped run reports whether its adaptive target was reached. Consensus is
not evidence of a unique or accurate 3D solution; no homography competition is
performed by this educational routine.
"""
    p, q = _rows(xy1, 2), _rows(xy2, 2)
    if p.shape != q.shape or len(p) < 8 or threshold_px <= 0 or not np.isfinite(threshold_px):
        raise ValueError("At least eight pairs and a positive finite pixel threshold are required")
    if int(max_trials) != max_trials or max_trials < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid trial budget or confidence")
    rng = np.random.default_rng(seed)
    best = None; best_mask = np.zeros(len(p), bool); best_key = (-1, -np.inf)
    target = int(max_trials); rejected = 0; draws = 0; requested = math.inf
    while draws < target:
        sample = rng.choice(len(p), 8, replace=False); draws += 1
        try:
            f, _ = eight_point(p[sample], q[sample])
        except (ValueError, np.linalg.LinAlgError):
            rejected += 1
            continue
        errors = sampson_distance(f, p, q); mask = errors <= threshold_px
        count = int(mask.sum()); median = float(np.median(errors[mask])) if count else math.inf
        key = (count, -median)
        if key > best_key:
            best, best_mask, best_key = f, mask, key
            requested = ransac_iterations(count/len(p), confidence)
            target = min(target, int(requested)) if math.isfinite(requested) else target
    if best is None or best_mask.sum() < 8:
        raise ValueError("No nondegenerate consensus with at least eight pairs was found")
    refit = False
    for _ in range(3):
        try:
            candidate, _ = eight_point(p[best_mask], q[best_mask])
        except (ValueError, np.linalg.LinAlgError):
            break
        errors = sampson_distance(candidate, p, q); mask = errors <= threshold_px
        count = int(mask.sum()); key = (count, -float(np.median(errors[mask])) if count else -math.inf)
        if key < best_key:
            break
        unchanged = np.array_equal(mask, best_mask)
        best, best_mask, best_key = candidate, mask, key; refit = True
        if unchanged:
            break
    return best, best_mask, {"trials": draws, "degenerate_samples": rejected,
                            "estimated_target_trials": requested,
                            "adaptive_target_reached": draws >= requested,
                            "refit_accepted": refit,
                            "distances_px": sampson_distance(best, p, q)}


def synthetic_pair(seed=11, count=60, noise_px=.2, outlier_fraction=.25):
    """A known nonplanar scene; corruption flags are never passed to estimation."""
    if count < 8 or noise_px < 0 or not 0 <= outlier_fraction < 1:
        raise ValueError("Invalid synthetic experiment settings")
    rng = np.random.default_rng(seed)
    points = rng.uniform([-1.2, -.8, 3.], [1.2, .8, 7.], size=(count, 3))
    angle = np.deg2rad(5.)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    translation = np.array([-.6, .03, .01])
    k = np.array([[800., 0, 319.5], [0, 800., 239.5], [0, 0, 1]])
    def project(x):
        h = x @ k.T
        return h[:, :2]/h[:, 2, None]
    clean1, clean2 = project(points), project(points@rotation.T+translation)
    p = clean1+rng.normal(0, noise_px, clean1.shape)
    q = clean2+rng.normal(0, noise_px, clean2.shape)
    outliers = np.zeros(count, bool)
    indices = rng.choice(count, round(count*outlier_fraction), replace=False)
    outliers[indices] = True
    q[indices] = rng.uniform([0, 0], [639, 479], (len(indices), 2))
    return {"points": points, "xy1": p, "xy2": q, "clean1": clean1, "clean2": clean2,
            "outliers": outliers, "K": k, "R": rotation, "t": translation,
            "F": fundamental_from_pose(k, k, rotation, translation)}
