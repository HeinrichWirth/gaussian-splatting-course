"""Load the R09 reconstruction as fixed cameras and linear-light RGB targets.

No provider poses or point cloud enter here. The reconstruction and its held-out
pose report are explicit inputs. Validation RGB can be withheld from fitting
even when its features participated in the preceding geometry reconstruction.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from camera_math import srgb_to_linear
from render_geometry import intrinsics_tuple
from render_scene import validate_scene


def document_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def linear_image(path, width):
    """Decode sRGB first, then average linear light, never gamma-coded samples."""
    with Image.open(path) as image:
        source = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    old_h, old_w = source.shape[:2]
    height = max(1, int(np.floor(old_h * width / old_w + .5)))
    linear = srgb_to_linear(source)
    if (width, height) != (old_w, old_h):
        channels = [np.asarray(Image.fromarray(linear[..., c].astype(np.float32))
                    .resize((width, height), Image.Resampling.BOX), dtype=np.float64)
                    for c in range(3)]
        linear = np.stack(channels, axis=-1)
    return linear, (old_w, old_h)


def scaled_camera(intrinsic_camera, R, C, width, near):
    if intrinsic_camera["model"] not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError("Training requires undistorted PINHOLE photographs")
    distortion = intrinsic_camera.get("distortion", {})
    if any(float(distortion.get(k, 0)) != 0 for k in ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")):
        raise ValueError("Undistort images before training; nonzero distortion is not ignored")
    old_w, old_h = intrinsic_camera["image_size_px"]
    height = max(1, int(np.floor(old_h * width / old_w + .5)))
    sx, sy = width / old_w, height / old_h
    fx, fy, cx, cy = intrinsics_tuple(intrinsic_camera["K"])
    return dict(intrinsics=[fx*sx, fy*sy, (cx+.5)*sx-.5, (cy+.5)*sy-.5],
                world_to_camera=np.asarray(R, dtype=float).tolist(),
                center=np.asarray(C, dtype=float).tolist(), near=float(near)), [width, height]


def neighbor_scales(points, neighbors=3, factor=1.0):
    """RMS distance to the nearest distinct points, in the unchanged world unit."""
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.all(np.isfinite(xyz)):
        raise ValueError("At least two finite 3D points are needed for neighbor scales")
    if not isinstance(neighbors, int) or neighbors < 1 or not np.isfinite(factor) or factor <= 0:
        raise ValueError("Positive neighbor count and scale factor required")
    result = []
    # One row at a time avoids a quadratic temporary for a larger capture.
    for point in xyz:
        distances2 = np.sum((xyz-point)**2, axis=1)
        positive = distances2[distances2 > 1e-20]
        if not len(positive):
            raise ValueError("Coincident points cannot define an initial length scale")
        k = min(neighbors, len(positive))
        nearest = np.partition(positive, k-1)[:k]
        result.append(factor*np.sqrt(np.mean(nearest)))
    return np.asarray(result)


def sample_bilinear(image, xy):
    """Sample a linear image at pixel-center coordinates, clamped at its border."""
    h, w = image.shape[:2]
    x, y = np.clip(np.asarray(xy, dtype=float), [0, 0], [w-1, h-1])
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    x1, y1 = min(x0+1, w-1), min(y0+1, h-1)
    a, b = x-x0, y-y0
    return ((1-b)*((1-a)*image[y0, x0]+a*image[y0, x1])
            + b*((1-a)*image[y1, x0]+a*image[y1, x1]))


@dataclass
class TrainingDataset:
    frames: list
    initial_scene: dict
    metadata: dict
    fingerprint: str

    def split(self, name):
        return [frame for frame in self.frames if frame["split"] == name]


def load_sfm_training_data(scene_path, images_dir, *, report_path=None, width=80,
                           max_points=192, validation_names=(), scale_factor=1.0,
                           opacity=.35, background=(1., 1., 1.)):
    if not isinstance(width, int) or not 4 <= width <= 2048:
        raise ValueError("Image width must be an integer in [4,2048]")
    if not isinstance(max_points, int) or not 1 <= max_points <= 4096:
        raise ValueError("Initial point count must be in [1,4096]")
    scene_path, images_dir = Path(scene_path), Path(images_dir)
    source = json.loads(scene_path.read_text(encoding="utf-8"))
    conventions = source.get("conventions", {})
    if source.get("format") != "gs-course-sfm-v1" or conventions.get("camera_axes") != "x right, y down, z forward" or conventions.get("pixel_centers") != "integer coordinates":
        raise ValueError("Expected R09 scene with the course camera and pixel conventions")
    views = sorted(source["views"], key=lambda v: v["name"])
    names = [v["name"] for v in views]
    validation = set(validation_names)
    if len(names) != len(set(names)) or not validation <= set(names) or len(validation) >= len(names):
        raise ValueError("Validation must name registered views and leave training views")
    cameras = {c["id"]: c for c in source["cameras"]}
    points = sorted(source["points"], key=lambda p: p["id"])
    xyz = np.array([p["xyz"] for p in points], dtype=float)
    scales = neighbor_scales(xyz, factor=scale_factor)
    input_images = {p["name"]: p for p in source["inputs"]["images"]}
    depths = np.concatenate([(xyz-np.asarray(v["camera_to_world"]["C"])) @ np.asarray(v["world_to_camera"]["R"])[2]
                             for v in views])
    positive = depths[depths > 0]
    if not len(positive):
        raise ValueError("No reconstructed point lies in front of any camera")
    near = float(np.min(positive)*.01)
    frame_specs = [(v["name"], "validation" if v["name"] in validation else "train",
                    cameras[v["camera_id"]], v["world_to_camera"]["R"], v["camera_to_world"]["C"])
                   for v in views]
    report_hash = None
    if report_path is not None:
        report_path = Path(report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("fingerprint") != source.get("fingerprint"):
            raise ValueError("The pose report and reconstruction have different input fingerprints")
        report_hash = file_hash(report_path)
        if len(cameras) != 1 and report.get("evaluation"):
            raise ValueError("Held-out poses need an explicit camera ID for a multi-camera capture")
        for item in report.get("evaluation", []):
            if item.get("status") != "evaluated":
                continue
            name = item["name"]
            if name in names:
                raise ValueError("A held-out image cannot also be a reconstruction image")
            R = np.array(item["world_to_camera"]["R"])
            C = -R.T @ np.array(item["world_to_camera"]["t"])
            frame_specs.append((name, "test", next(iter(cameras.values())), R, C))
    frames, inventory = [], []
    for name, split, intrinsic, R, C in frame_specs:
        path = (images_dir / name).resolve()
        if not path.is_relative_to(images_dir.resolve()):
            raise ValueError("Image name leaves the image directory")
        expected = input_images.get(name, {}).get("sha256")
        actual = file_hash(path)
        if not expected or expected != actual:
            raise ValueError(f"Image bytes differ from the reconstruction input: {name}")
        target, source_size = linear_image(path, width)
        if list(source_size) != intrinsic["image_size_px"]:
            raise ValueError(f"Image dimensions and intrinsics disagree: {name}")
        camera, size = scaled_camera(intrinsic, R, C, width, near)
        frames.append(dict(id=name, name=name, split=split, camera=camera,
                           image_size_px=size, target_linear=target))
        inventory.append(dict(name=name, split=split, sha256=actual, image_size_px=size))
    training_by_id = {v["id"]:(v, next(f for f in frames if f["name"] == v["name"]))
                      for v in views if v["name"] not in validation}
    eligible, initial_colors = [], {}
    for i, point in enumerate(points):
        samples, seen_views = [], set()
        for observation in point["observations"]:
            view_id = observation["view_id"]
            if view_id not in training_by_id or view_id in seen_views:
                continue
            seen_views.add(view_id)
            view, frame = training_by_id[view_id]
            old_size = np.asarray(cameras[view["camera_id"]]["image_size_px"])
            xy = (np.asarray(observation["xy"])+.5)*np.asarray(frame["image_size_px"])/old_size-.5
            samples.append(sample_bilinear(frame["target_linear"], xy))
        if samples:
            eligible.append(i)
            initial_colors[i] = np.mean(samples, axis=0)
    if not eligible:
        raise ValueError("No point has an observation in a training image")
    count = min(max_points, len(eligible))
    selected = [eligible[i] for i in np.linspace(0, len(eligible)-1, count, dtype=int)]
    splats = [dict(id=str(points[i]["id"]), center=points[i]["xyz"], scales=[float(scales[i])]*3,
                   rotation_wxyz=[1., 0., 0., 0.], opacity=float(opacity),
                   color_linear=initial_colors[i].tolist())
              for i in selected]
    initial = validate_scene(dict(format="gs-course-render-v1", color_space="linear-srgb",
                                  camera_axes="right-down-forward", image_size_px=frames[0]["image_size_px"],
                                  camera=frames[0]["camera"], background_linear=list(background), splats=splats))
    # Validate every fixed camera, including the independently estimated test pose.
    for frame in frames:
        validate_scene({**initial, "camera": frame["camera"], "image_size_px": frame["image_size_px"]})
    metadata = dict(format="gs-course-training-data-v1", source_scene_sha256=file_hash(scene_path),
                    source_fingerprint=source.get("fingerprint"), pose_report_sha256=report_hash,
                    images=inventory, width=width, initial_point_ids=[s["id"] for s in splats],
                    source_points=len(points), eligible_points=len(eligible), initial_splats=count,
                    initial_colors="mean of bilinear linear-RGB samples at distinct training-view feature observations; source point.rgb unused",
                    scale_rule="RMS distance to 3 nearest distinct full-cloud points", scale_factor=scale_factor,
                    opacity=opacity, background_linear=list(background),
                    resize="sRGB decode then linear-light BOX; half-up height; half-pixel intrinsics",
                    validation_scope="RGB withheld from training; its features participated in SfM",
                    test_scope="RGB withheld from SfM model and training; pose fitted to separate feature associations",
                    world_scale="unchanged arbitrary R09 unit")
    return TrainingDataset(frames, initial, metadata, document_hash(metadata))
