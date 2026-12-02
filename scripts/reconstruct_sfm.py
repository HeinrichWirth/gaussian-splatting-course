"""CPU SfM from photographs, with resumable stages and explicit evaluation splits."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfm_data import STAGES, read_json, reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--capture-plan", type=Path)
    parser.add_argument("--stop-after", choices=STAGES, default="export")
    args = parser.parse_args()
    try:
        report = reconstruct(args.images, args.output,
                             config=read_json(args.config) if args.config else None,
                             calibration=read_json(args.calibration) if args.calibration else None,
                             capture_plan=read_json(args.capture_plan) if args.capture_plan else None,
                             stop_after=args.stop_after)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"SfM: {error}", file=sys.stderr)
        return 1
    keys = ("status", "stage", "registered_images", "reconstruction_images", "points", "reprojection", "warnings")
    print(json.dumps({k: report[k] for k in keys if k in report}, ensure_ascii=False, indent=2))
    return 0 if report["status"] in {"complete", "stopped"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
