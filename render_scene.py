"""Inspectable forward renderer: world Gaussians -> linear RGB -> sRGB.

This reference uses affine footprints and centre-depth ordering. No tile culling,
alpha cap, tail cutoff or early termination is hidden in the calculation.
"""
import copy
import json
import numpy as np

from camera_math import linear_to_srgb, srgb_to_linear
from render_foundations import composite_front_to_back, gaussian_2d_trace
from render_geometry import (covariance_from_scale_rotation, project_gaussian,
                             normalize_quaternion, intrinsics_tuple)
from render_appearance import evaluate_sh, filter_covariance

FORMAT = "gs-course-render-v1"


def _array(value, shape, name):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must have finite shape {shape}")
    return a


def _rgb(value, name):
    a = _array(value, (3,), name)
    if np.any((a < 0) | (a > 1)):
        raise ValueError(f"{name} must lie in [0,1]")
    return a.tolist()


def validate_scene(scene):
    """Return a normalized independent JSON-compatible scene, never mutate input."""
    if not isinstance(scene, dict) or scene.get("format") != FORMAT:
        raise ValueError("expected gs-course-render-v1")
    if scene.get("color_space") != "linear-srgb" or scene.get("camera_axes") != "right-down-forward":
        raise ValueError("explicit linear-srgb and right-down-forward conventions required")
    size = _array(scene["image_size_px"], (2,), "image size")
    if np.any((size < 1) | (size > 2048)) or np.any(size != np.floor(size)):
        raise ValueError("image dimensions must be integers in [1,2048]")
    camera = scene["camera"]
    K = intrinsics_tuple(camera["intrinsics"])
    C = _array(camera["center"], (3,), "camera center")
    R = _array(camera["world_to_camera"], (3, 3), "camera rotation")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(R), 1, atol=1e-8):
        raise ValueError("camera rotation must be proper orthogonal")
    near = float(camera.get("near", .05))
    if not np.isfinite(near) or near <= 0:
        raise ValueError("near must be positive")
    if not isinstance(scene["splats"], list) or len(scene["splats"]) > 4096:
        raise ValueError("at most 4096 splats supported in this reference")
    splats, ids = [], set()
    for s in scene["splats"]:
        name = s["id"]
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError("splat ids must be unique nonempty strings")
        ids.add(name)
        center = _array(s["center"], (3,), "splat center")
        scales = _array(s["scales"], (3,), "scales")
        q = normalize_quaternion(s["rotation_wxyz"])
        covariance_from_scale_rotation(scales, q)
        opacity = float(s["opacity"])
        if not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("opacity must lie in [0,1]")
        item = dict(id=name, center=center.tolist(), scales=scales.tolist(),
                    rotation_wxyz=q.tolist(), opacity=opacity,
                    color_linear=_rgb(s["color_linear"], "color"))
        if "sh_coefficients" in s:
            co = np.asarray(s["sh_coefficients"], dtype=float)
            if co.shape not in ((1, 3), (4, 3), (9, 3), (16, 3)) or not np.all(np.isfinite(co)):
                raise ValueError("SH coefficients must be finite K by 3, K=1,4,9,16")
            item["sh_coefficients"] = co.tolist()
        splats.append(item)
    result = dict(format=FORMAT, camera_axes="right-down-forward", color_space="linear-srgb",
                  image_size_px=size.astype(int).tolist(), background_linear=_rgb(scene["background_linear"], "background"),
                  camera=dict(intrinsics=list(K), center=C.tolist(), world_to_camera=R.tolist(), near=near),
                  splats=splats)
    if "provenance" in scene:
        result["provenance"] = copy.deepcopy(scene["provenance"])
    return result


def scene_dumps(scene):
    return json.dumps(validate_scene(scene), ensure_ascii=False, indent=2, allow_nan=False)


def scene_loads(text):
    return validate_scene(json.loads(text))


def manual_scene():
    return dict(format=FORMAT, camera_axes="right-down-forward", color_space="linear-srgb",
                image_size_px=[9, 7], background_linear=[1, 1, 1],
                camera=dict(intrinsics=[8, 8, 4, 3], center=[0, 0, 0], world_to_camera=np.eye(3).tolist(), near=.05),
                splats=[dict(id="red", center=[0, 0, 4], scales=[.5, .5, .25], rotation_wxyz=[1, 0, 0, 0],
                             opacity=.5, color_linear=[1, 0, 0]),
                        dict(id="blue", center=[0, 0, 6], scales=[.75, .75, .3], rotation_wxyz=[1, 0, 0, 0],
                             opacity=.5, color_linear=[0, 0, 1])])


def prepare_scene(scene, filter_mode="point"):
    """Project once, retain all positive-depth splats including off-screen tails."""
    scene = validate_scene(scene)
    if filter_mode not in ("point", "gaussian", "box"):
        raise ValueError("filter mode must be point, gaussian or box")
    camera, projected, clipped = scene["camera"], [], []
    for index, s in enumerate(scene["splats"]):
        cov = covariance_from_scale_rotation(s["scales"], s["rotation_wxyz"])
        p = project_gaussian(s["center"], cov, camera["world_to_camera"], camera["center"],
                             camera["intrinsics"], camera["near"], scene["image_size_px"])
        if not p["valid"]:
            clipped.append(dict(id=s["id"], depth=p["depth"], reason=p["reason"]))
            continue
        color = np.array(s["color_linear"])
        raw_color = color.copy()
        if "sh_coefficients" in s:
            direction = np.array(s["center"]) - camera["center"]
            raw_color = evaluate_sh(s["sh_coefficients"], direction)
            color = np.clip(raw_color, 0, 1)
        amplitude = 1.
        if filter_mode == "gaussian":
            filtered = filter_covariance(p["covariance"])
            p["covariance"] = filtered["covariance"]
            p["conic"] = np.linalg.inv(p["covariance"])
            amplitude = filtered["amplitude_scale"]
        projected.append(dict(**p, id=s["id"], index=index, opacity=s["opacity"],
                              color_linear=color, raw_color_linear=raw_color, amplitude=amplitude))
    projected.sort(key=lambda p: (p["depth"], p["index"]))
    return scene, projected, clipped


def _pixel(prepared, pixel):
    scene, projected, clipped = prepared
    pixel = _array(pixel, (2,), "pixel")
    weights, details = [], []
    for p in projected:
        trace = gaussian_2d_trace(pixel, p["center"], p["covariance"])
        weight = trace["weight"] * p["amplitude"]
        weights.append(p["opacity"] * weight)
        details.append(dict(id=p["id"], depth=p["depth"], center_px=p["center"].tolist(),
                            covariance_px2=p["covariance"].tolist(), **trace,
                            filtered_weight=weight, amplitude=p["amplitude"],
                            color_linear=p["color_linear"].tolist(),
                            raw_color_linear=p["raw_color_linear"].tolist(),
                            support_crosses_near=p["support_crosses_near"]))
    result = composite_front_to_back([p["color_linear"] for p in projected], weights, scene["background_linear"])
    result["layers"] = [{**d, **layer} for d, layer in zip(details, result["layers"])]
    result["color_srgb"] = linear_to_srgb(np.clip(result["color_linear"], 0, 1)).tolist()
    result["clipped"] = clipped
    return result


def pixel_ledger(scene, pixel, filter_mode="point"):
    """One explicit sample; box integration has many such ledgers, not one alpha."""
    if filter_mode == "box":
        raise ValueError("box integration requires render_image or pixel_average")
    return _pixel(prepare_scene(scene, filter_mode), pixel)


def _samples(samples):
    if isinstance(samples, bool) or int(samples) != samples or not 1 <= samples <= 64:
        raise ValueError("samples per axis must be an integer in [1,64]")
    return (np.arange(int(samples)) + .5) / samples - .5


def _render_coordinates(prepared, pixels):
    scene, projected, _ = prepared
    image = np.zeros((*pixels.shape[:-1], 3))
    transmittance = np.ones(pixels.shape[:-1])
    for p in projected:
        delta = pixels - p["center"]
        squared = np.einsum("...i,ij,...j->...", delta, p["conic"], delta)
        alpha = p["opacity"] * p["amplitude"] * np.exp(-.5 * np.maximum(squared, 0))
        image += (transmittance * alpha)[..., None] * p["color_linear"]
        transmittance *= 1 - alpha
    return image + transmittance[..., None] * scene["background_linear"]


def pixel_average(scene, pixel, samples=16):
    offsets = _samples(samples)
    dx, dy = np.meshgrid(offsets, offsets)
    positions = np.stack([dx, dy], axis=-1) + _array(pixel, (2,), "pixel")
    return _render_coordinates(prepare_scene(scene), positions).mean(axis=(0, 1))


def render_image(scene, filter_mode="point", samples=8):
    """Box mode averages completed linear colors before sRGB encoding."""
    prepared = prepare_scene(scene, filter_mode)
    width, height = prepared[0]["image_size_px"]
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    pixels = np.stack([x, y], axis=-1)
    if filter_mode == "box":
        offsets = _samples(samples)
        linear = sum(_render_coordinates(prepared, pixels + [dx, dy])
                     for dy in offsets for dx in offsets) / len(offsets)**2
    else:
        linear = _render_coordinates(prepared, pixels)
    return dict(linear=linear, srgb=linear_to_srgb(np.clip(linear, 0, 1)))


def scene_from_sfm(source, view_id=None, width=160, max_points=256, opacity=.6, radius_px=1.2):
    """Untrained, fixed-screen-width preview. Preserves world coordinates/poses.

    This is a transparent handoff, not a training initializer or reconstruction.
    The radius depends on the selected starting view and is frozen thereafter.
    """
    if source.get("format") != "gs-course-sfm-v1":
        raise ValueError("expected gs-course-sfm-v1")
    conventions = source.get("conventions", {})
    if conventions.get("camera_axes") != "x right, y down, z forward" or conventions.get("pixel_centers") != "integer coordinates":
        raise ValueError("unsupported SfM coordinate convention")
    if not isinstance(width, int) or not 1 <= width <= 2048 or not isinstance(max_points, int) or not 1 <= max_points <= 4096:
        raise ValueError("invalid preview dimensions/count")
    if not np.isfinite(radius_px) or radius_px <= 0:
        raise ValueError("radius must be positive")
    view = next((v for v in source["views"] if view_id is None or v["id"] == view_id), None)
    if view is None:
        raise ValueError("view not found")
    camera = next(c for c in source["cameras"] if c["id"] == view["camera_id"])
    distortion = camera.get("distortion", {})
    if camera["model"] not in ("PINHOLE", "SIMPLE_PINHOLE") or any(float(distortion.get(k, 0)) != 0 for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")):
        raise ValueError("preview needs an undistorted PINHOLE camera")
    old_w, old_h = camera["image_size_px"]
    height = max(1, int(np.floor(old_h * width / old_w + .5)))
    sx, sy = width / old_w, height / old_h
    fx, fy, cx, cy = intrinsics_tuple(camera["K"])
    K = [fx*sx, fy*sy, (cx+.5)*sx-.5, (cy+.5)*sy-.5]
    R, C = np.array(view["world_to_camera"]["R"]), np.array(view["camera_to_world"]["C"])
    candidates = []
    for p in sorted(source["points"], key=lambda p: p["id"]):
        z = (R @ (np.array(p["xyz"]) - C))[2]
        if z > 0:
            candidates.append((p, z))
    count = min(max_points, len(candidates))
    selected = [0 if count == 1 else int(i * (len(candidates)-1) / (count-1)) for i in range(count)]
    splats = []
    for index in selected:
        p, depth = candidates[index]
        scale = radius_px * depth / np.sqrt(K[0] * K[1])
        splats.append(dict(id=str(p["id"]), center=p["xyz"], scales=[scale]*3,
                           rotation_wxyz=[1,0,0,0], opacity=opacity,
                           color_linear=srgb_to_linear(np.array(p["rgb"])/255).tolist()))
    near = min(z for _, z in candidates)*.01 if candidates else .05
    return validate_scene(dict(format=FORMAT, camera_axes="right-down-forward", color_space="linear-srgb",
                               image_size_px=[width,height], background_linear=[1,1,1],
                               camera=dict(intrinsics=K, center=C.tolist(), world_to_camera=R.tolist(), near=near),
                               splats=splats, provenance=dict(kind="untrained-sfm-preview", source_view=view["name"],
                               world_scale="unknown", selection="evenly spaced point IDs", radius_px=radius_px,
                               source_points=len(source["points"]), rendered_points=len(splats))))
