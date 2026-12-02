"""Reconstruct a photographic capture with COLMAP, preserving its measurements.

The learning code in sfm_matching.py and sfm_geometry.py exposes the small
calculations. This module runs the production implementation on photographs.
No input camera poses or point cloud are accepted by this pipeline.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

DEFAULTS = {
    "camera_model": "SIMPLE_RADIAL", "shared_camera": True,
    "default_focal_length_factor": 1.2, "max_image_size": 1600,
    "max_num_features": 8192, "matching_ratio": 0.8,
    "geometric_error_px": 4.0, "min_pair_inliers": 15,
    "init_min_angle_deg": 8.0, "init_min_inliers": 100,
    "min_model_size": 3, "min_registered_fraction": 1.0,
    "min_points": 50, "threads": 4, "seed": 42,
    "held_out": [], "excluded": [], "evaluate_held_out": True,
    "undistort": True, "bundle_loss_px": 2.0,
}
STAGES = ("features", "matching", "mapping", "undistortion", "export")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def document_hash(document):
    value = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def options_from_document(document=None):
    supplied = dict(document or {})
    if supplied.pop("format", "gs-course-sfm-options-v1") != "gs-course-sfm-options-v1":
        raise ValueError("Unsupported SfM options format")
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown SfM options: {sorted(unknown)}")
    opts = {**DEFAULTS, **supplied}
    if opts["camera_model"] not in {"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"}:
        raise ValueError("Unsupported camera model")
    for name in ("shared_camera", "evaluate_held_out", "undistort"):
        if not isinstance(opts[name], bool):
            raise ValueError(f"{name} must be a boolean")
    for name in ("max_image_size", "max_num_features", "min_pair_inliers", "init_min_inliers", "min_model_size", "min_points", "threads"):
        if type(opts[name]) is not int or opts[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(opts["seed"]) is not int or not 0 <= opts["seed"] < 2**31:
        raise ValueError("seed must be an integer between 0 and 2**31-1")
    for name in ("default_focal_length_factor", "geometric_error_px", "init_min_angle_deg", "bundle_loss_px"):
        if not np.isfinite(opts[name]) or opts[name] <= 0:
            raise ValueError(f"{name} must be positive and finite")
    for name in ("matching_ratio", "min_registered_fraction"):
        if not np.isfinite(opts[name]) or not 0 < opts[name] <= 1:
            raise ValueError(f"{name} must be in (0,1]")
    if opts["init_min_angle_deg"] >= 90:
        raise ValueError("init_min_angle_deg must be less than 90")
    for name in ("held_out", "excluded"):
        if not isinstance(opts[name], list) or any(not isinstance(v, str) for v in opts[name]):
            raise ValueError(f"{name} must be a list of relative image filenames")
        if len(set(opts[name])) != len(opts[name]):
            raise ValueError(f"Duplicate names in {name}")
    if set(opts["held_out"]) & set(opts["excluded"]):
        raise ValueError("An image cannot be both held out and excluded")
    return opts


def image_inventory(image_dir, opts):
    """Validate decoded files, hash bytes and assign ASCII COLMAP filenames."""
    folder = Path(image_dir).resolve()
    if not folder.is_dir():
        raise ValueError(f"Image directory does not exist: {folder}")
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    names = {p.relative_to(folder).as_posix() for p in paths}
    unknown = (set(opts["held_out"]) | set(opts["excluded"])) - names
    if unknown:
        raise ValueError(f"Unknown split filenames: {sorted(unknown)}")
    inventory = []
    for path in paths:
        name = path.relative_to(folder).as_posix()
        if name in opts["excluded"]:
            continue
        with Image.open(path) as image:
            image.load()
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"{name}: EXIF rotation must first be applied to image pixels and calibration")
            width, height = image.size
        if min(width, height) < 32:
            raise ValueError(f"{name}: images smaller than 32 pixels cannot support this experiment")
        inventory.append({"name": name, "colmap_name": f"frame-{len(inventory):06}{path.suffix.lower()}",
                          "sha256": file_hash(path), "image_size_px": [width, height],
                          "role": "evaluation" if name in opts["held_out"] else "reconstruction"})
    train = [v for v in inventory if v["role"] == "reconstruction"]
    if len(train) < 3:
        raise ValueError("At least three reconstruction photographs are required")
    if opts["shared_camera"] and len({tuple(v["image_size_px"]) for v in inventory}) != 1:
        raise ValueError("A shared camera requires identical image dimensions; separate resized/cropped cameras explicitly")
    return inventory


def camera_from_calibration(document, inventory):
    """Translate course integer pixel centres to COLMAP image-corner units."""
    if document.get("format") != "gs-course-calibration-v1":
        raise ValueError("Unsupported calibration format")
    if document.get("conventions", {}).get("pixel_centers") != "integer coordinates":
        raise ValueError("Calibration must state integer pixel centres")
    k = np.asarray(document["camera"]["K"], dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] != 0 or k[1, 0] != 0):
        raise ValueError("A finite, positive, zero-skew calibration matrix is required")
    if any(v["image_size_px"] != document["image_size_px"] for v in inventory):
        raise ValueError("Calibration dimensions differ from photographs; transform K before reconstruction")
    d = document["camera"]["distortion"]
    distortion = [float(d[key]) for key in ("k1", "k2", "p1", "p2", "k3")]
    if not np.isfinite(distortion).all():
        raise ValueError("Distortion must be finite")
    return "FULL_OPENCV", [k[0, 0], k[1, 1], k[0, 2] + .5, k[1, 2] + .5, *distortion, 0., 0., 0.]


def validate_capture_plan(document):
    if document.get("format") != "gs-course-capture-plan-v1":
        raise ValueError("Unsupported capture plan format")
    # A plan is provenance, never proof that its planned observations were taken.
    return {"sha256": document_hash(document), "status": document.get("status", "unspecified"),
            "used_as_measurements": False}


def connected_components(names, edges):
    neighbours = {name: set() for name in names}
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    remaining, groups = set(names), []
    while remaining:
        pending = [min(remaining)]
        component = set()
        while pending:
            name = pending.pop()
            if name in component:
                continue
            component.add(name)
            pending.extend(neighbours[name] - component)
        remaining -= component
        groups.append(sorted(component))
    return sorted(groups, key=lambda group: (-len(group), group))


def error_statistics(errors):
    errors = np.asarray(errors, dtype=float)
    if not len(errors):
        return {"count": 0, "rms_px": None, "median_px": None, "p90_px": None}
    if not np.isfinite(errors).all():
        raise ValueError("Non-finite reprojection errors")
    return {"count": len(errors), "rms_px": float(np.sqrt(np.mean(errors**2))),
            "median_px": float(np.median(errors)), "p90_px": float(np.quantile(errors, .9))}


def project_sfm(camera, view, points):
    """Project saved scene points independently of COLMAP, in integer pixels."""
    xyz = np.asarray(points, dtype=float)
    pose = view["world_to_camera"]
    pc = xyz @ np.asarray(pose["R"], dtype=float).T + np.asarray(pose["t"], dtype=float)
    if np.any(pc[..., 2] <= 0):
        raise ValueError("Projection requires positive camera depth")
    x, y = pc[..., 0] / pc[..., 2], pc[..., 1] / pc[..., 2]
    r2 = x*x+y*y
    d = camera["distortion"]
    numerator = 1+d["k1"]*r2+d["k2"]*r2*r2+d["k3"]*r2*r2*r2
    denominator = 1+d["k4"]*r2+d["k5"]*r2*r2+d["k6"]*r2*r2*r2
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("Rational distortion denominator is singular")
    radial = numerator/denominator
    xd = x*radial + 2*d["p1"]*x*y+d["p2"]*(r2+2*x*x)
    yd = y*radial + d["p1"]*(r2+2*y*y)+2*d["p2"]*x*y
    k = np.asarray(camera["K"], dtype=float)
    return np.stack((k[0, 0]*xd+k[0, 2], k[1, 1]*yd+k[1, 2]), axis=-1)


def _colmap():
    try:
        import pycolmap
    except ImportError as error:
        raise RuntimeError("PyCOLMAP is missing; install requirements-sfm.txt") from error
    return pycolmap


def _camera_document(camera):
    matrix = np.asarray(camera.calibration_matrix()).copy()
    matrix[:2, 2] -= .5
    coefficients = dict.fromkeys(("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"), 0.)
    model, params = camera.model_name, camera.params
    if model == "SIMPLE_RADIAL":
        coefficients["k1"] = float(params[3])
    elif model == "RADIAL":
        coefficients.update(k1=float(params[3]), k2=float(params[4]))
    elif model in {"OPENCV", "FULL_OPENCV"}:
        names = ("k1", "k2", "p1", "p2") if model == "OPENCV" else tuple(coefficients)
        coefficients.update(zip(names, map(float, params[4:])))
    return {"id": int(camera.camera_id), "model": camera.model_name,
            "image_size_px": [int(camera.width), int(camera.height)], "K": matrix.tolist(),
            "distortion": {"model": "Brown rational on normalized x/z,y/z", **coefficients},
            "colmap_params": camera.params.tolist(),
            "colmap_params_pixel_origin": "image corner; subtract 0.5 from cx,cy for course coordinates"}


def export_scene(reconstruction, inventory):
    """Export every measured track, with consistently shifted pixel origins."""
    names = {v["colmap_name"]: v for v in inventory}
    views, points, errors, negative = [], [], [], 0
    for image_id, image in sorted(reconstruction.images.items()):
        if not image.has_pose:
            continue
        pose = image.cam_from_world()
        r, t = pose.rotation.matrix(), pose.translation
        c = -r.T @ t
        entry = names[image.name]
        views.append({"id": int(image_id), "name": entry["name"], "colmap_name": image.name,
                      "camera_id": int(image.camera_id), "image_sha256": entry["sha256"],
                      "world_to_camera": {"R": r.tolist(), "t": t.tolist()},
                      "camera_to_world": {"R": r.T.tolist(), "C": c.tolist()}})
    for point_id, point in sorted(reconstruction.points3D.items()):
        observations = []
        for element in point.track.elements:
            image = reconstruction.image(element.image_id)
            pixel = image.point2D(element.point2D_idx).xy
            pc = image.cam_from_world() * point.xyz
            negative += int(pc[2] <= 0)
            projected = reconstruction.camera(image.camera_id).img_from_cam(pc, check_cheirality=False)
            residual = np.asarray(projected) - pixel
            error = float(np.linalg.norm(residual))
            errors.append(error)
            observations.append({"view_id": int(element.image_id), "feature_id": int(element.point2D_idx),
                                 "xy": (pixel - .5).tolist(), "reprojection_xy": (np.asarray(projected) - .5).tolist(),
                                 "residual_px": residual.tolist(), "depth": float(pc[2])})
        points.append({"id": int(point_id), "xyz": point.xyz.tolist(), "rgb": point.color.tolist(),
                       "mean_error_px": float(point.error), "observations": observations})
    return {"format": "gs-course-sfm-v1", "conventions": {
        "camera_axes": "x right, y down, z forward", "pixel_centers": "integer coordinates",
        "world_to_camera": "p_camera = R @ p_world + t", "camera_center": "C = -R.T @ t",
        "length_unit": "arbitrary scene unit; no metric scale has been measured",
        "gauge": "COLMAP similarity gauge; scale is not identified by monocular photographs",
        "residual": "predicted pixel minus measured pixel"},
        "cameras": [_camera_document(c) for _, c in sorted(reconstruction.cameras.items())],
        "views": views, "points": points, "reprojection": error_statistics(errors),
        "nonpositive_depth_observations": negative}


def database_report(database_path, inventory, threshold):
    col = _colmap()
    database = col.Database.open(database_path)
    try:
        original = {v["colmap_name"]: v["name"] for v in inventory}
        images = {int(im.image_id): im for im in database.read_all_images()}
        features = [{"name": original[im.name], "count": int(database.num_keypoints_for_image(i))}
                    for i, im in sorted(images.items())]
        pair_ids, geometries = database.read_two_view_geometries()
        pairs, edges = [], []
        for pair_id, geometry in zip(pair_ids, geometries):
            a, b = col.pair_id_to_image_pair(pair_id)
            nraw = len(database.read_matches(a, b))
            nverified = len(geometry.inlier_matches)
            pair = {"a": original[images[a].name], "b": original[images[b].name],
                    "candidate_matches": nraw, "verified_matches": nverified,
                    "configuration": int(geometry.config)}
            pairs.append(pair)
            if nverified >= threshold:
                edges.append((pair["a"], pair["b"]))
        return {"features": features, "pairs": sorted(pairs, key=lambda p: (p["a"], p["b"])),
                "components": connected_components([v["name"] for v in features], edges),
                "edge_min_inliers": threshold}
    finally:
        database.close()


def export_match_example(database_path, inventory, pair_names=None, limit=180):
    """Raw descriptor candidates and the independent geometric inlier flag."""
    col = _colmap()
    database = col.Database.open(database_path)
    try:
        originals = {v["colmap_name"]: v for v in inventory}
        images = {int(v.image_id): v for v in database.read_all_images()}
        candidates = []
        pair_ids, geometries = database.read_two_view_geometries()
        for pid, geometry in zip(pair_ids, geometries):
            a, b = col.pair_id_to_image_pair(pid)
            names = [originals[images[a].name]["name"], originals[images[b].name]["name"]]
            if pair_names is not None and set(names) != set(pair_names):
                continue
            candidates.append((len(geometry.inlier_matches), a, b, geometry))
        if not candidates:
            return {"format": "gs-course-matches-v1", "images": [], "matches": []}
        _, a, b, geometry = max(candidates, key=lambda x: x[0])
        pairs = database.read_matches(a, b)
        key_a, key_b = database.read_keypoints(a), database.read_keypoints(b)
        desc_a, desc_b = database.read_descriptors(a).data, database.read_descriptors(b).data
        inliers = {tuple(v) for v in geometry.inlier_matches.tolist()}
        # Spread the display sample through descriptor order; totals stay exact.
        indices = np.unique(np.linspace(0, max(0, len(pairs) - 1), min(limit, len(pairs)), dtype=int))
        rows = []
        for index in indices:
            fa, fb = pairs[index]
            rows.append({"feature_a": int(fa), "feature_b": int(fb),
                         "xy_a": (key_a[fa, :2] - .5).tolist(), "xy_b": (key_b[fb, :2] - .5).tolist(),
                         "descriptor_l2": float(np.linalg.norm(desc_a[fa].astype(float)-desc_b[fb].astype(float))),
                         "verified": (int(fa), int(fb)) in inliers})
        # x_corner = H @ x_integer, so F_integer = H.T @ F_corner @ H.
        h = np.array([[1., 0, .5], [0, 1., .5], [0, 0, 1.]])
        return {"format": "gs-course-matches-v1", "pixel_centers": "integer coordinates",
                "images": [originals[images[i].name] for i in (a, b)],
                "candidate_count": len(pairs), "verified_count": len(inliers),
                "display_count": len(rows), "F": (h.T @ geometry.F @ h).tolist(), "matches": rows,
                "descriptor_units": "Euclidean distance between COLMAP quantized SIFT descriptor vectors"}
    finally:
        database.close()


def _artifact_hashes(folder, paths):
    hashes = {}
    for value in paths:
        path = folder / value
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for file in files:
            if file.is_file():
                hashes[file.relative_to(folder).as_posix()] = file_hash(file)
    return hashes


def _verify_stage(folder, stage):
    hashes = stage.get("artifacts", {})
    if not hashes:
        raise ValueError("Cached stage has no integrity hashes")
    for name, expected in hashes.items():
        path = folder / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Cached artifact changed or missing: {name}; use a new output folder")


@contextmanager
def ascii_workspace():
    """COLMAP's Windows database backend cannot open some Unicode paths."""
    parent = Path(tempfile.gettempdir())
    if not str(parent).isascii():
        raise ValueError("The temporary directory must have an ASCII path for this COLMAP build; set TMP/TEMP accordingly")
    with tempfile.TemporaryDirectory(prefix="gs-sfm-", dir=parent) as folder:
        yield Path(folder)


def _extraction_options(col, opts):
    result = col.FeatureExtractionOptions()
    result.num_threads = opts["threads"]
    result.max_image_size = opts["max_image_size"]
    result.sift.max_num_features = opts["max_num_features"]
    return result


def _matching_options(col, opts):
    result = col.FeatureMatchingOptions()
    result.num_threads = opts["threads"]
    result.sift.max_ratio = opts["matching_ratio"]
    return result


def _evaluation(reconstruction, database_path, image_path, inventory, opts):
    """Estimate each held-out pose from one subset, then score unused matches.

    The reconstruction, intrinsics and point positions remain fixed. Descriptor
    matching proposes associations; scoring matches never enter pose RANSAC.
    """
    col = _colmap()
    held = [v for v in inventory if v["role"] == "evaluation"]
    if not held:
        return []
    if len(reconstruction.cameras) != 1:
        return [{"name": v["name"], "status": "unsupported", "reason": "Pose-only evaluation requires a shared calibrated camera"} for v in held]
    eval_db = database_path.with_name("evaluation.db")
    shutil.copy2(database_path, eval_db)
    camera = next(iter(reconstruction.cameras.values()))
    database = col.Database.open(eval_db)
    database.update_camera(camera)
    database.close()
    reader = col.ImageReaderOptions()
    reader.existing_camera_id = camera.camera_id
    col.extract_features(eval_db, image_path, image_names=[v["colmap_name"] for v in held],
                         reader_options=reader, extraction_options=_extraction_options(col, opts), device=col.Device.cpu)
    pair_file = database_path.with_name("evaluation-pairs.txt")
    pair_file.write_text("\n".join(f"{h['colmap_name']} {v.name}" for h in held for v in reconstruction.images.values()) + "\n", encoding="ascii")
    pairing = col.ImportedPairingOptions()
    pairing.match_list_path = pair_file
    matching = _matching_options(col, opts)
    matching.skip_geometric_verification = True
    col.match_image_pairs(eval_db, matching_options=matching, pairing_options=pairing, device=col.Device.cpu)
    database = col.Database.open(eval_db)
    outputs = []
    try:
        db_images = {im.name: im for im in database.read_all_images()}
        for entry in held:
            query = db_images[entry["colmap_name"]]
            votes = defaultdict(Counter)
            for image in reconstruction.images.values():
                pairs = database.read_matches(query.image_id, image.image_id)
                for qi, ti in pairs:
                    point = image.point2D(ti)
                    if point.has_point3D():
                        votes[int(qi)][int(point.point3D_id)] += 1
            # A conflicting track is rejected before any geometry is examined.
            associations = [(qi, next(iter(v))) for qi, v in sorted(votes.items()) if len(v) == 1]
            multiplicities = Counter(pid for _, pid in associations)
            associations = [(qi, pid) for qi, pid in associations if multiplicities[pid] == 1]
            keypoints = database.read_keypoints(query.image_id)
            # SIFT may describe one location with several orientations. Keeping
            # one candidate per pixel cell prevents the same measurement from
            # entering both pose fitting and scoring under two feature IDs.
            by_location = {}
            for qi, pid in associations:
                location = tuple(np.rint(keypoints[qi, :2]).astype(int))
                previous = by_location.get(location)
                if previous is None or votes[qi][pid] > votes[previous[0]][previous[1]]:
                    by_location[location] = (qi, pid)
            locations = sorted(by_location)
            associations = [by_location[key] for key in locations]
            xy = np.array([keypoints[qi, :2] for qi, _ in associations])
            xyz = np.array([reconstruction.point3D(pid).xyz for _, pid in associations])
            scoring = np.array([int(hashlib.sha256(f"{entry['name']}:{x}:{y}".encode()).hexdigest()[:8], 16) % 4 == 0 for x, y in locations], dtype=bool)
            fitting = ~scoring
            item = {"name": entry["name"], "associations": len(associations), "pose_fit_count": int(sum(fitting)),
                    "score_count": int(sum(scoring)), "split_rule": "One descriptor association per rounded integer pixel location; SHA256(name:x:y) first 32 bits modulo 4; zero is scoring",
                    "cloud_updated": False, "intrinsics_updated": False}
            if sum(fitting) < 8 or sum(scoring) < 4:
                outputs.append({**item, "status": "insufficient_matches"})
                continue
            estimation = col.AbsolutePoseEstimationOptions()
            estimation.ransac.max_error = opts["geometric_error_px"]
            estimation.ransac.random_seed = opts["seed"]
            refinement = col.AbsolutePoseRefinementOptions()
            refinement.refine_focal_length = False
            refinement.refine_extra_params = False
            pose_result = col.estimate_and_refine_absolute_pose(xy[fitting], xyz[fitting], camera,
                                                               estimation_options=estimation, refinement_options=refinement)
            if pose_result is None:
                outputs.append({**item, "status": "pose_failed"})
                continue
            pose = pose_result["cam_from_world"]
            pc = pose * xyz[scoring]
            projected = camera.img_from_cam(pc, check_cheirality=False)
            errors = np.linalg.norm(projected - xy[scoring], axis=1)
            score = error_statistics(errors)
            score["within_threshold_fraction"] = float(np.mean(errors <= opts["geometric_error_px"]))
            score["threshold_px"] = opts["geometric_error_px"]
            score["positive_depth_fraction"] = float(np.mean(pc[:, 2] > 0))
            outputs.append({**item, "status": "evaluated", "pose_inliers": int(pose_result["num_inliers"]),
                            "world_to_camera": {"R": pose.rotation.matrix().tolist(), "t": pose.translation.tolist()},
                            "score": score,
                            "pose_fit_observations": [{"feature_id": qi, "point_id": pid, "xy": (xy[j]-.5).tolist()}
                                                      for j in np.flatnonzero(fitting) for qi, pid in [associations[j]]],
                            "scoring_observations": [{"feature_id": qi, "point_id": pid,
                                                      "xy": (xy[j]-.5).tolist(), "error_px": float(errors[k])}
                                                     for k, j in enumerate(np.flatnonzero(scoring))
                                                     for qi, pid in [associations[j]]],
                            "interpretation": "Pose is fitted on other pixel locations. All unused descriptor matches are scored, including false associations. Nearby features can still be correlated. This is not pose-free evaluation."})
    finally:
        database.close()
    return outputs


def reconstruct(image_dir, output_dir, config=None, calibration=None, capture_plan=None, stop_after="export"):
    col = _colmap()
    opts = options_from_document(config)
    if stop_after not in STAGES:
        raise ValueError(f"Unknown stage: {stop_after}")
    inventory = image_inventory(image_dir, opts)
    calibrated = camera_from_calibration(calibration, inventory) if calibration is not None else None
    if calibrated and not opts["shared_camera"]:
        raise ValueError("One supplied calibration requires shared_camera=true")
    plan_info = validate_capture_plan(capture_plan) if capture_plan is not None else None
    inputs = {"images": inventory, "options": opts, "pycolmap_version": col.__version__,
              "pipeline_sha256": file_hash(__file__), "calibration_sha256": document_hash(calibration) if calibration else None,
              "capture_plan": plan_info}
    fingerprint = document_hash(inputs)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_file = output / "state.json"
    if state_file.exists():
        state = read_json(state_file)
        if state.get("fingerprint") != fingerprint:
            raise ValueError("Inputs, settings or pipeline version changed; use a new output folder to preserve the earlier experiment")
        for stage in state["stages"].values():
            _verify_stage(output, stage)
    else:
        if any(output.iterdir()):
            raise ValueError("Output folder must be empty or contain a matching SfM state.json")
        state = {"format": "gs-course-sfm-run-v1", "fingerprint": fingerprint, "inputs": inputs, "stages": {}}
        write_json(state_file, state)
    with ascii_workspace() as work:
        images = work / "images"
        images.mkdir()
        for entry in inventory:
            shutil.copy2(Path(image_dir) / entry["name"], images / entry["colmap_name"])
        database = work / "database.db"
        stages = state["stages"]

        def finish(name, files, started, extra=None):
            for relative in files:
                source, destination = work / relative, output / relative
                if source.is_dir():
                    shutil.copytree(source, destination, dirs_exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
            stages[name] = {"seconds": time.perf_counter()-started, "artifacts": _artifact_hashes(output, files), **(extra or {})}
            write_json(state_file, state)
            print(f"{name}: complete", flush=True)

        if "features" not in stages:
            started = time.perf_counter()
            reader = col.ImageReaderOptions()
            reader.camera_model = calibrated[0] if calibrated else opts["camera_model"]
            reader.default_focal_length_factor = opts["default_focal_length_factor"]
            if calibrated:
                reader.camera_params = ",".join(str(v) for v in calibrated[1])
            col.extract_features(database, images, image_names=[v["colmap_name"] for v in inventory if v["role"] == "reconstruction"],
                                 camera_mode=col.CameraMode.SINGLE if opts["shared_camera"] else col.CameraMode.PER_IMAGE,
                                 reader_options=reader, extraction_options=_extraction_options(col, opts), device=col.Device.cpu)
            shutil.copy2(database, work / "features.db")
            finish("features", ["features.db"], started)
        else:
            shutil.copy2(output / "features.db", database)
        if stop_after == "features":
            return {"status": "stopped", "stage": "features", "fingerprint": fingerprint}
        if "matching" not in stages:
            started = time.perf_counter()
            verify = col.TwoViewGeometryOptions()
            verify.min_num_inliers = opts["min_pair_inliers"]
            verify.ransac.max_error = opts["geometric_error_px"]
            verify.ransac.random_seed = opts["seed"]
            col.match_exhaustive(database, matching_options=_matching_options(col, opts), verification_options=verify, device=col.Device.cpu)
            shutil.copy2(database, work / "matching.db")
            write_json(work / "matching.json", database_report(database, inventory, opts["min_pair_inliers"]))
            write_json(work / "matches.json", export_match_example(database, inventory))
            finish("matching", ["matching.db", "matching.json", "matches.json"], started)
        else:
            shutil.copy2(output / "matching.db", database)
        if stop_after == "matching":
            return {"status": "stopped", "stage": "matching", "fingerprint": fingerprint}
        if "mapping" not in stages:
            started = time.perf_counter()
            mapper = col.IncrementalPipelineOptions()
            mapper.num_threads = opts["threads"]
            mapper.random_seed = opts["seed"]
            mapper.min_model_size = opts["min_model_size"]
            mapper.mapper.init_min_tri_angle = opts["init_min_angle_deg"]
            mapper.mapper.init_min_num_inliers = opts["init_min_inliers"]
            mapper.ba_refine_focal_length = not bool(calibrated)
            mapper.ba_refine_principal_point = False
            mapper.ba_refine_extra_params = not bool(calibrated)
            mapper.mapper.abs_pose_refine_focal_length = not bool(calibrated)
            mapper.mapper.abs_pose_refine_extra_params = not bool(calibrated)
            model_root = work / "models"
            model_root.mkdir()
            models = col.incremental_mapping(database, images, model_root, options=mapper)
            if not models:
                report = {"status": "failed", "stage": "mapping", "fingerprint": fingerprint,
                          "reason": "No initial reconstruction survived geometric validation",
                          "matching": read_json(output/"matching.json"),
                          "checks": ["Disconnected match graph", "Blur or repeated texture", "Insufficient camera translation", "Wrong camera model or calibration"]}
                write_json(output / "report.json", report)
                return report
            best = max(models, key=lambda k: (models[k].num_reg_images(), models[k].num_points3D()))
            reconstruction = models[best]
            before = export_scene(reconstruction, inventory)["reprojection"]
            ba = col.BundleAdjustmentOptions()
            ba.refine_focal_length = not bool(calibrated)
            ba.refine_extra_params = not bool(calibrated)
            ba.refine_principal_point = False
            ba.ceres.solver_options.num_threads = opts["threads"]
            ba.ceres.loss_function_type = col.LossFunctionType.SOFT_L1
            ba.ceres.loss_function_scale = opts["bundle_loss_px"]
            col.bundle_adjustment(reconstruction, options=ba)
            after = export_scene(reconstruction, inventory)["reprojection"]
            target = work / "sparse" / "0"
            target.mkdir(parents=True)
            reconstruction.write(target)
            reconstruction.write_text(target)
            finish("mapping", ["sparse"], started, {"components": len(models), "selected_component": int(best),
                                                   "bundle_before": before, "bundle_after": after,
                                                   "bundle_loss": "Soft L1; scale in pixels"})
        else:
            shutil.copytree(output / "sparse", work / "sparse")
            reconstruction = col.Reconstruction(work / "sparse" / "0")
        if stop_after == "mapping":
            return {"status": "stopped", "stage": "mapping", "fingerprint": fingerprint}
        if opts["undistort"] and "undistortion" not in stages:
            started = time.perf_counter()
            col.undistort_images(work / "undistorted", work / "sparse" / "0", images, num_threads=opts["threads"])
            finish("undistortion", ["undistorted"], started)
        if stop_after == "undistortion":
            return {"status": "stopped", "stage": "undistortion", "fingerprint": fingerprint}
        if "export" in stages:
            return read_json(output / "report.json")
        started = time.perf_counter()
        scene = export_scene(reconstruction, inventory)
        scene["inputs"] = inputs
        scene["fingerprint"] = fingerprint
        registered = {v["name"] for v in scene["views"]}
        train = {v["name"] for v in inventory if v["role"] == "reconstruction"}
        unregistered = sorted(train-registered)
        fraction = len(registered)/len(train)
        matching = read_json(output/"matching.json")
        warnings = []
        if unregistered:
            warnings.append("Some photographs are unregistered; inspect their feature counts and verified connections")
        if len(matching["components"]) > 1:
            warnings.append("The verified match graph is disconnected")
        if scene["nonpositive_depth_observations"]:
            warnings.append("Some exported observations have non-positive depth")
        status = "complete" if (fraction >= opts["min_registered_fraction"] and len(scene["points"]) >= opts["min_points"] and not scene["nonpositive_depth_observations"]) else "partial"
        evaluation = _evaluation(reconstruction, database, images, inventory, opts) if opts["evaluate_held_out"] else []
        report = {"format": "gs-course-sfm-report-v1", "status": status, "fingerprint": fingerprint,
                  "library": {"name": "PyCOLMAP", "version": col.__version__, "device": "CPU"},
                  "input_poses_used": False, "input_cloud_used": False,
                  "intrinsics": "supplied calibration, fixed" if calibrated else "estimated from reconstruction photographs; centred principal point fixed",
                  "reconstruction_images": len(train), "registered_images": len(registered), "registered_fraction": fraction,
                  "unregistered": unregistered, "points": len(scene["points"]), "reprojection": scene["reprojection"],
                  "matching": matching, "evaluation": evaluation, "warnings": warnings,
                  "acceptance": {"min_registered_fraction": opts["min_registered_fraction"], "min_points": opts["min_points"]},
                  "mapping": {k: v for k,v in stages["mapping"].items() if k != "artifacts"},
                  "limitations": ["Low reprojection error alone does not prove correct shape or metric scale.",
                                  "Reflective surfaces, moving water and changing exposures violate the static feature model.",
                                  "Held-out pixels never update reconstructed cameras, intrinsics or points; their pose uses a disjoint subset of descriptor matches.",
                                  "COLMAP image names are ASCII aliases; scene.json and state.json retain the original filenames."]}
        write_json(work/"scene.json", scene)
        write_json(work/"report.json", report)
        finish("export", ["scene.json", "report.json"], started)
        return report
