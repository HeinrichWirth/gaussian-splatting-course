"""Measured chessboard calibration with separate fitting, selection and test views.

The small derivations live in the lessons. This module makes the photographic
reference reproducible, and keeps observations used for a pose separate from
the points used to evaluate that pose with the frozen camera calibration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "calibration-example"
DISTORTION_ORDER = ["k1", "k2", "p1", "p2", "k3"]


def document_hash(document):
    """Content hash independent of JSON indentation and object key order."""
    content = json.dumps(document, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _opencv():
    import cv2
    # The reference runs on a CPU and does not need a GPU cache or display.
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    return cv2


def load_manifest(data_dir=DEFAULT_DATA):
    return json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))


def verify_assets(data_dir=DEFAULT_DATA):
    """Verify original bytes before deriving observations from them."""
    from PIL import Image

    data_dir = Path(data_dir)
    manifest = load_manifest(data_dir)
    for asset in manifest["assets"]:
        path = data_dir / asset["path"]
        content = path.read_bytes()
        if len(content) != asset["bytes"] or hashlib.sha256(content).hexdigest() != asset["sha256"]:
            raise ValueError(f"Image bytes differ from the manifest: {asset['id']}")
        with Image.open(path) as image:
            if list(image.size) != asset["image_size_px"]:
                raise ValueError(f"Image dimensions differ: {asset['id']}")
    license_bytes = (data_dir / manifest["source"]["license_file"]).read_bytes()
    if hashlib.sha256(license_bytes).hexdigest() != manifest["source"]["license_sha256"]:
        raise ValueError("The source license differs from its recorded hash")
    return manifest


def board_points(board):
    columns, rows = board["inner_corners"]
    spacing = float(board["square_size"])
    if columns < 2 or rows < 2 or spacing <= 0 or not np.isfinite(spacing):
        raise ValueError("The board needs at least two rows and columns and positive spacing")
    points = np.zeros((columns * rows, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * spacing
    return points


def validate_observations(observations):
    if observations.get("format") != "gs-course-corner-observations-v1":
        raise ValueError("Unsupported corner-observation format")
    points = board_points(observations["board"])
    pose_indices = observations["pose_indices"]
    score_indices = observations["score_indices"]
    if (len(pose_indices) < 6 or len(score_indices) < 1
            or len(set(pose_indices)) != len(pose_indices)
            or len(set(score_indices)) != len(score_indices)
            or set(pose_indices) & set(score_indices)
            or set(pose_indices) | set(score_indices) != set(range(len(points)))):
        raise ValueError("Pose and score indices must be disjoint and partition the board")
    if any(not isinstance(index, int) for index in pose_indices + score_indices):
        raise ValueError("Corner indices must be integers")
    if np.linalg.matrix_rank(points[pose_indices, :2] - points[pose_indices, :2].mean(axis=0)) != 2:
        raise ValueError("Pose observations must span both directions of the board")
    width, height = observations["image_size_px"]
    if width <= 0 or height <= 0:
        raise ValueError("Image size must be positive")
    seen = set()
    counts = {role: 0 for role in ("fit", "selection", "test")}
    for view in observations["views"]:
        if view["id"] in seen or view["role"] not in counts:
            raise ValueError("View identifiers and roles must be unambiguous")
        seen.add(view["id"])
        if not view["found"]:
            if view["corners_px"]:
                raise ValueError("A failed detection cannot carry accepted observations")
            continue
        pixels = np.asarray(view["corners_px"], dtype=np.float64)
        if pixels.shape != (len(points), 2) or not np.isfinite(pixels).all():
            raise ValueError(f"Wrong corner array in {view['id']}")
        if np.any(pixels < -.5) or np.any(pixels[:, 0] > width - .5) or np.any(pixels[:, 1] > height - .5):
            raise ValueError(f"An observed corner falls outside {view['id']}")
        counts[view["role"]] += 1
    if counts["fit"] < 3 or counts["selection"] < 1 or counts["test"] < 1:
        raise ValueError("The split needs at least three fit, one selection and one test view")
    return points


def detect_observations(data_dir=DEFAULT_DATA):
    cv = _opencv()
    data_dir = Path(data_dir)
    manifest = verify_assets(data_dir)
    if len({tuple(asset["image_size_px"]) for asset in manifest["assets"]}) != 1:
        raise ValueError("All images must share the same calibration image size")
    pattern = tuple(manifest["board"]["inner_corners"])
    subpixel_half_window = (11, 11)
    views = []
    for asset in manifest["assets"]:
        gray = cv.imdecode(np.fromfile(data_dir / asset["path"], dtype=np.uint8), cv.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot decode {asset['path']}")
        found, corners = cv.findChessboardCorners(
            gray, pattern, cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            corners = cv.cornerSubPix(gray, corners, subpixel_half_window, (-1, -1),
                                     (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 50, .0001))
        views.append({"id": asset["id"], "image": asset["path"], "image_sha256": asset["sha256"],
                      "role": asset["role"], "found": bool(found),
                      "corners_px": corners.reshape(-1, 2).astype(float).tolist() if found else []})
    result = {
        "format": "gs-course-corner-observations-v1",
        "source": manifest["source"], "manifest_content_sha256": document_hash(manifest),
        "image_size_px": manifest["assets"][0]["image_size_px"],
        "board": manifest["board"],
        "pose_indices": manifest["pose_indices"], "score_indices": manifest["score_indices"],
        "partition_rule": manifest["partition_rule"],
        "detector": {"library": "OpenCV", "version": cv.__version__,
                     "method": "findChessboardCorners + cornerSubPix",
                     "flags": ["CALIB_CB_ADAPTIVE_THRESH", "CALIB_CB_NORMALIZE_IMAGE"],
                     "subpixel_half_window": list(subpixel_half_window),
                     "subpixel_actual_window": [2 * size + 1 for size in subpixel_half_window],
                     "max_iterations": 50, "epsilon_px": .0001,
                     "execution": "CPU, one thread", "pixel_centers": "integer coordinates"},
        "views": views,
    }
    validate_observations(result)
    return result


def pose_record(rvec, tvec):
    cv = _opencv()
    rotation, _ = cv.Rodrigues(np.asarray(rvec, dtype=np.float64))
    translation = np.asarray(tvec, dtype=np.float64).reshape(3)
    camera_to_world = rotation.T
    center = -camera_to_world @ translation
    return {"rotation_vector_rad": np.asarray(rvec).reshape(3).tolist(),
            "world_to_camera": {"R": rotation.tolist(), "t": translation.tolist()},
            "camera_to_world": {"R": camera_to_world.tolist(), "C": center.tolist()}}


def project_points(points, camera, pose):
    """NumPy projection, independent of OpenCV's projectPoints implementation."""
    points = np.asarray(points, dtype=np.float64)
    rotation = np.asarray(pose["world_to_camera"]["R"], dtype=np.float64)
    translation = np.asarray(pose["world_to_camera"]["t"], dtype=np.float64)
    camera_points = points @ rotation.T + translation
    if not np.isfinite(camera_points).all() or np.any(camera_points[:, 2] <= 0):
        raise ValueError("All scored points must have positive finite camera depth")
    x, y = (camera_points[:, :2] / camera_points[:, 2:]).T
    k1, k2, p1, p2, k3 = [camera["distortion"][key] for key in DISTORTION_ORDER]
    radius2 = x*x + y*y
    radial = 1 + k1*radius2 + k2*radius2**2 + k3*radius2**3
    xd = x*radial + 2*p1*x*y + p2*(radius2 + 2*x*x)
    yd = y*radial + p1*(radius2 + 2*y*y) + 2*p2*x*y
    matrix = np.asarray(camera["K"], dtype=np.float64)
    return np.column_stack((matrix[0, 0]*xd + matrix[0, 2], matrix[1, 1]*yd + matrix[1, 2]))


def error_metrics(residuals):
    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.ndim != 2 or residuals.shape[1] != 2 or not len(residuals) or not np.isfinite(residuals).all():
        raise ValueError("Residuals must be a nonempty finite N by 2 array")
    distances = np.sqrt(np.sum(residuals**2, axis=1))
    return {"point_count": len(residuals), "rms_px": float(np.sqrt(np.mean(distances**2))),
            "mean_distance_px": float(distances.mean()), "max_distance_px": float(distances.max())}


def fit_model(observations, name):
    cv = _opencv()
    points = validate_observations(observations)
    views = [v for v in observations["views"] if v["role"] == "fit" and v["found"]]
    flags = 0
    if name == "pinhole":
        flags = (cv.CALIB_ZERO_TANGENT_DIST | cv.CALIB_FIX_K1 | cv.CALIB_FIX_K2 | cv.CALIB_FIX_K3)
    elif name != "brown5":
        raise ValueError("The reference compares pinhole and brown5")
    rms, matrix, coefficients, rvecs, tvecs = cv.calibrateCamera(
        [points.astype(np.float32) for _ in views],
        [np.asarray(v["corners_px"], np.float32) for v in views],
        tuple(observations["image_size_px"]), None, None, flags=flags,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 100, 1e-12))
    camera = {"model": name, "K": matrix.tolist(),
              "distortion": dict(zip(DISTORTION_ORDER, coefficients.reshape(-1).tolist()))}
    results = []
    residuals = []
    for view, rvec, tvec in zip(views, rvecs, tvecs):
        pose = pose_record(rvec, tvec)
        predicted = project_points(points, camera, pose)
        residual = predicted - np.asarray(view["corners_px"])
        residuals.append(residual)
        results.append({"id": view["id"], "pose": pose,
                        "predicted_px": predicted.tolist(), "metrics": error_metrics(residual)})
    return {"camera": camera, "opencv_fit_rms_px": float(rms),
            "fit_metrics": error_metrics(np.concatenate(residuals)), "fit_views": results}


def score_unseen_views(observations, camera, role):
    """Keep intrinsics fixed; use only pose_indices to locate each new board."""
    if role not in ("selection", "test"):
        raise ValueError("Only selection or test views use the separate pose/score partition")
    cv = _opencv()
    points = validate_observations(observations)
    pose_indices, score_indices = observations["pose_indices"], observations["score_indices"]
    matrix = np.asarray(camera["K"], dtype=np.float64)
    coefficients = np.asarray([camera["distortion"][key] for key in DISTORTION_ORDER], dtype=np.float64)
    results, residuals = [], []
    for view in observations["views"]:
        if view["role"] != role or not view["found"]:
            continue
        measured = np.asarray(view["corners_px"], dtype=np.float64)
        found, rvec, tvec = cv.solvePnP(points[pose_indices], measured[pose_indices], matrix, coefficients,
                                      flags=cv.SOLVEPNP_ITERATIVE)
        if not found:
            raise RuntimeError(f"Pose estimation failed for {view['id']}")
        pose = pose_record(rvec, tvec)
        predicted = project_points(points, camera, pose)
        residual = predicted - measured
        residuals.append(residual[score_indices])
        results.append({"id": view["id"], "pose": pose, "predicted_px": predicted.tolist(),
                        "pose_metrics": error_metrics(residual[pose_indices]),
                        "score_metrics": error_metrics(residual[score_indices])})
    return {"views": results, "metrics": error_metrics(np.concatenate(residuals))}


def select_model(observations):
    """No test-view scores are calculated while choosing the camera model."""
    candidates = []
    for name in ("pinhole", "brown5"):
        candidate = fit_model(observations, name)
        candidate["selection"] = score_unseen_views(observations, candidate["camera"], "selection")
        candidates.append(candidate)
    selected = min(candidates, key=lambda candidate: candidate["selection"]["metrics"]["rms_px"])
    return selected, candidates


def calibrate_photographs(observations):
    points = validate_observations(observations)
    selected, candidates = select_model(observations)
    test = score_unseen_views(observations, selected["camera"], "test")
    pixels = np.concatenate([np.asarray(v["corners_px"]) for v in observations["views"]
                             if v["role"] == "fit" and v["found"]])
    split = {role: [v["id"] for v in observations["views"] if v["role"] == role and v["found"]]
             for role in ("fit", "selection", "test")}
    width, height = observations["image_size_px"]
    cell_columns = np.minimum((pixels[:, 0] / width * 4).astype(int), 3)
    cell_rows = np.minimum((pixels[:, 1] / height * 3).astype(int), 2)
    coverage = np.zeros((3, 4), dtype=int)
    np.add.at(coverage, (cell_rows, cell_columns), 1)
    tilts = {}
    for view in selected["fit_views"]:
        normal = np.asarray(view["pose"]["world_to_camera"]["R"])[:, 2]
        tilts[view["id"]] = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))
    return {
        "format": "gs-course-calibration-v1",
        "inputs": {
            "source": observations.get("source"),
            "manifest_content_sha256": observations.get("manifest_content_sha256"),
            "observations_content_sha256": document_hash(observations),
            "hash_serialization": "UTF-8 JSON: sorted keys, no spaces, ensure_ascii=False, allow_nan=False",
            "images": [{"id": view["id"], "sha256": view.get("image_sha256")}
                       for view in observations["views"]],
        },
        "image_size_px": observations["image_size_px"], "board": observations["board"],
        "conventions": {
            "camera_axes": "x right, y down, z forward", "pixel_centers": "integer coordinates",
            "world_coordinates": "board-local: first detected corner is [0,0,0]; column then row; z=0",
            "world_to_camera": "p_camera = R @ p_world + t",
            "camera_to_world": "p_world = Rcw @ p_camera + C; Rcw=R.T; C=-R.T@t",
            "length_unit": observations["board"]["length_unit"],
            "distortion": "Brown polynomial on normalized coordinates; order k1,k2,p1,p2,k3",
            "residual": "predicted pixel minus measured pixel",
            "rms": "sqrt(mean(dx^2 + dy^2)), pixels per 2D point",
        },
        "method": {"library": "OpenCV", "version": _opencv().__version__,
                   "intrinsics": "calibrateCamera, fit views only, zero skew, 100 iterations or 1e-12",
                   "unseen_pose": "solvePnP iterative, only the fixed pose_indices",
                   "selection": "smaller RMS on selection score_indices; candidate order breaks exact ties",
                   "refit_after_selection": False},
        "split": split,
        "pose_indices": observations["pose_indices"], "score_indices": observations["score_indices"],
        "camera": selected["camera"], "fit_metrics": selected["fit_metrics"],
        "fit_views": selected["fit_views"], "selection": selected["selection"], "test": test,
        "candidates": candidates,
        "diagnostics": {
            "fit_corner_bounds_px": [pixels.min(axis=0).tolist(), pixels.max(axis=0).tolist()],
            "fit_coverage_grid_counts": coverage.tolist(),
            "fit_coverage_grid_shape": [4, 3],
            "fit_board_tilt_from_frontoparallel_deg": tilts,
            "object_point_count": len(points),
            "failed_detections": [v["id"] for v in observations["views"] if not v["found"]],
            "limitations": [
                "Photographs are an OpenCV reference series, not a new capture by the course author.",
                "Physical square spacing, lens, focus setting and exposure metadata are not supplied.",
                "Board symmetry leaves a per-image 180-degree indexing ambiguity; no global scene tracks are claimed.",
                "The test evaluates unused corners after pose estimation from 12 other corners; it is not pose-free prediction.",
                "The model assumes constant intrinsics, a flat regular board and one Brown lens model.",
                "Errors on this small series do not certify unseen lenses, focus settings or image borders.",
                "A frontoparallel-only series cannot constrain planar calibration reliably; board tilt and position must vary.",
            ],
        },
    }


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_calibration(path):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if result.get("format") != "gs-course-calibration-v1":
        raise ValueError("Unsupported calibration format")
    camera = result["camera"]
    matrix = np.asarray(camera["K"], dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1]) or matrix[0, 1] != 0 or matrix[1, 0] != 0):
        raise ValueError("Unsupported or invalid zero-skew camera matrix")
    if not np.isfinite([camera["distortion"][key] for key in DISTORTION_ORDER]).all():
        raise ValueError("Distortion coefficients must be finite")
    return result
