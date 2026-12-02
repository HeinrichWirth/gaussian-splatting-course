"""Train a complete static Gaussian scene or reproduce the controlled L07 study.

Configuration and data fingerprints travel with the numeric checkpoint. The
same command accepts another undistorted R09 reconstruction and photographs.
"""
from dataclasses import asdict
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from camera_math import linear_to_srgb
from static_training import GaussianModel, StaticTrainer, TrainingConfig, render
from static_training_data import load_sfm_training_data, document_hash, file_hash
from static_losses import ssim_map


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def code_hashes():
    return {name:hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in
            ("static_training.py", "static_losses.py", "static_training_data.py", "render_scene.py",
             "render_geometry.py", "render_appearance.py", "camera_math.py", "scripts/train_static.py")}


def load_config(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("format") != "gs-course-static-options-v1":
        raise ValueError("Expected gs-course-static-options-v1")
    allowed = {"format", "data", "steps", "save_every", "threads", "dtype", "training", "cases"}
    if set(document)-allowed:
        raise ValueError("Unknown configuration fields: "+str(sorted(set(document)-allowed)))
    if document.get("dtype", "float32") not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")
    for key, default in (("steps", 600), ("save_every", 100), ("threads", 2)):
        value = document.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(key+" must be a positive integer")
        document[key] = value
    return document


def load_data(config):
    d = copy.deepcopy(config["data"])
    for name in ("scene_path", "images_dir", "report_path"):
        if d.get(name) is not None:
            d[name] = ROOT/d[name]
    return load_sfm_training_data(**d)


def score_image(prediction, target):
    target = torch.as_tensor(target, dtype=prediction.dtype, device=prediction.device)
    residual = prediction-target
    mse = float(residual.square().mean())
    return dict(mse=mse, l1=float(residual.abs().mean()),
                ssim=float(ssim_map(prediction, target).mean()),
                psnr=None if mse == 0 else float(-10*np.log10(mse)))


def evaluate(model, frames):
    """All scores use the same dense point renderer and linear RGB convention."""
    views = []
    with torch.no_grad():
        for frame in frames:
            prediction = render(model, frame["camera"], frame["image_size_px"]).image
            views.append(dict(name=frame["name"], split=frame["split"], **score_image(prediction, frame["target_linear"])))
    metrics = {}
    for split in ("train", "validation", "test"):
        subset = [v for v in views if v["split"] == split]
        if subset:
            metrics[split] = {key:float(np.mean([v[key] for v in subset])) for key in ("mse", "l1", "ssim")}
            mse = metrics[split]["mse"]
            metrics[split]["psnr"] = None if mse == 0 else float(-10*np.log10(mse))
            metrics[split]["views"] = len(subset)
    return metrics, views


def save_png(path, image):
    rgb = np.asarray(image, dtype=float)
    pixels = np.floor(np.clip(linear_to_srgb(np.clip(rgb, 0, 1)), 0, 1)*255+.5).astype(np.uint8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def run_case(dataset, options, case, output, resume=None, stop_at=None):
    if stop_at is not None and (isinstance(stop_at, bool) or not isinstance(stop_at, int) or stop_at < 1):
        raise ValueError("stop_at must be a positive update number")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    training = {**options.get("training", {}), **case.get("training", {})}
    config = TrainingConfig(**training).validate()
    degree = case.get("sh_degree", 2)
    dtype = getattr(torch, options.get("dtype", "float32"))
    identity = dict(data_fingerprint=dataset.fingerprint, options=options, case=case, code=code_hashes(),
                    source_hash_normalization="CRLF-to-LF")
    fingerprint = document_hash(identity)
    elapsed, history, snapshots = 0., [], []
    if resume:
        saved = json.loads(Path(resume).read_text(encoding="utf-8"))
        if saved.get("format") != "gs-course-static-run-v1" or saved.get("fingerprint") != fingerprint:
            raise ValueError("Checkpoint differs from the data, code or complete run configuration")
        trainer = StaticTrainer.from_checkpoint(saved["trainer"])
        history, snapshots, elapsed = saved["history"], saved["snapshots"], saved["seconds"]
        original = Path(resume).resolve().parent
        for snapshot in snapshots:
            source = (original/snapshot["path"]).resolve()
            destination = (output/snapshot["path"]).resolve()
            if not source.is_relative_to(original) or not destination.is_relative_to(output.resolve()):
                raise ValueError("Snapshot path leaves its run directory")
            if not source.is_file() or file_hash(source) != snapshot.get("sha256"):
                raise ValueError("A checkpoint snapshot is missing or changed: "+snapshot["path"])
            if destination != source:
                if destination.exists() and file_hash(destination) != snapshot["sha256"]:
                    raise ValueError("Output contains a different snapshot: "+snapshot["path"])
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
    else:
        trainer = StaticTrainer(GaussianModel.from_scene(dataset.initial_scene, sh_degree=degree, dtype=dtype), config)
        initial_metrics, _ = evaluate(trainer.model, [f for f in dataset.frames if f["split"] != "test"])
        history.append(dict(step=0, metrics=initial_metrics, splats=trainer.model.count))
        write_json(output/"scene-0000.json", trainer.scene())
        snapshots.append(dict(step=0, path="scene-0000.json", sha256=file_hash(output/"scene-0000.json")))
    limit = options["steps"] if stop_at is None else min(int(stop_at), options["steps"])
    if limit < trainer.step_index:
        raise ValueError("Requested stop step precedes the checkpoint")
    started = time.perf_counter()
    for step in range(trainer.step_index, limit):
        record = trainer.step(dataset.frames)
        if record["events"]:
            print(case["id"], "topology", record["events"], flush=True)
        if trainer.step_index % options["save_every"] == 0 or trainer.step_index == limit:
            metrics, _ = evaluate(trainer.model, [f for f in dataset.frames if f["split"] != "test"])
            history.append(dict(step=trainer.step_index, metrics=metrics, splats=trainer.model.count,
                                minibatch_loss=record["loss"], frame_ids=record["frame_ids"],
                                rates=record["rates"], gradient_norms=record["gradient_norms"]))
            name = f"scene-{trainer.step_index:04}.json"
            write_json(output/name, trainer.scene())
            snapshots.append(dict(step=trainer.step_index, path=name, sha256=file_hash(output/name)))
            duration = elapsed+time.perf_counter()-started
            write_json(output/"checkpoint.json", dict(format="gs-course-static-run-v1", fingerprint=fingerprint,
                       identity=identity, trainer=trainer.checkpoint(), history=history, snapshots=snapshots, seconds=duration))
            print(case["id"], trainer.step_index, {s:round(m["mse"], 7) for s,m in metrics.items()}, trainer.model.count, flush=True)
    elapsed += time.perf_counter()-started
    write_json(output/"checkpoint.json", dict(format="gs-course-static-run-v1", fingerprint=fingerprint,
               identity=identity, trainer=trainer.checkpoint(), history=history, snapshots=snapshots, seconds=elapsed))
    complete = trainer.step_index == options["steps"]
    # Test RGB is scored only after the declared run is finished; intermediate
    # history, scheduling and topology never consult it.
    metrics, views = evaluate(trainer.model, dataset.frames if complete else [f for f in dataset.frames if f["split"] != "test"])
    result = dict(id=case["id"], label_ru=case.get("label_ru", case["id"]), label_en=case.get("label_en", case["id"]),
                  status="complete" if complete else "partial", trainable_groups=list(config.train_groups),
                  sh_degree=degree, loss_kind=config.loss, ssim_weight=config.ssim_weight,
                  density=bool(config.density_every), steps=trainer.step_index,
                  initial_splats=len(dataset.initial_scene["splats"]), final_splats=trainer.model.count,
                  metrics=metrics, views=views, seconds=elapsed, history=history, events=trainer.events,
                  snapshots=snapshots, scene_path="scene.json", checkpoint_path="checkpoint.json",
                  fingerprint=fingerprint, configuration=asdict(config))
    write_json(output/"scene.json", trainer.scene())
    write_json(output/"report.json", result)
    return trainer, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"data/static-training-example/config.json")
    parser.add_argument("--output", type=Path, default=Path("static-training-result"))
    parser.add_argument("--case", help="One declared comparison case; default is the last/full case")
    parser.add_argument("--study", action="store_true", help="Run every declared case from the same initialization")
    parser.add_argument("--resume", type=Path, help="Resume one numeric checkpoint with identical inputs")
    parser.add_argument("--stop-at", type=int, help="Stop and save at this update; total schedule remains unchanged")
    args = parser.parse_args()
    if args.stop_at is not None and args.stop_at < 1:
        parser.error("--stop-at must be a positive update number")
    if args.study and args.resume:
        parser.error("Resume selects one case, not the whole study")
    options = load_config(args.config)
    torch.set_num_threads(options["threads"])
    dataset = load_data(options)
    cases = options.get("cases", [dict(id="full", sh_degree=2)])
    if len({c["id"] for c in cases}) != len(cases) or any(not c["id"].replace("-", "").isalnum() for c in cases):
        raise ValueError("Case IDs must be distinct simple filenames")
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            parser.error("Unknown case")
    elif not args.study:
        cases = cases[-1:]
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for case in cases:
        destination = args.output/case["id"] if args.study else args.output
        if (destination/"checkpoint.json").exists() and not args.resume:
            raise FileExistsError("Output already contains a run; resume explicitly or use another output directory")
        trainer, result = run_case(dataset, options, case, destination, args.resume, args.stop_at)
        prefix = case["id"]+"/" if args.study else ""
        for key in ("scene_path", "checkpoint_path"):
            result[key] = prefix+result[key]
        for snap in result["snapshots"]:
            snap["path"] = prefix+snap["path"]
        reports.append(result)
        if args.study:
            write_json(args.output/"study.json", dict(format="gs-course-static-study-v1", dataset=dataset.metadata,
                       data_fingerprint=dataset.fingerprint, cases=reports, options=options, code=code_hashes(), source_hash_normalization="CRLF-to-LF",
                       runtime=dict(python=platform.python_version(), torch=torch.__version__,
                                    device="cpu", threads=torch.get_num_threads()),
                       comparison="fresh identical initial scene, fixed view order and equal update budget; wall time is measured, not equalized"))
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
