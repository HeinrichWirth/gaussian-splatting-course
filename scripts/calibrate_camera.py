"""Reproduce the photographic calibration from original images or saved corners."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration_data import DEFAULT_DATA, calibrate_photographs, detect_observations, read_calibration, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Directory containing the image manifest")
    parser.add_argument("--observations", type=Path, help="Reuse measured corners instead of running detection")
    parser.add_argument("--save-observations", type=Path, help="Save the detected corner arrays")
    parser.add_argument("--output", type=Path, default=Path("calibration-result.json"), help="Portable calibration JSON")
    args = parser.parse_args()
    observations = (json.loads(args.observations.read_text(encoding="utf-8")) if args.observations
                    else detect_observations(args.data))
    if args.save_observations:
        write_json(args.save_observations, observations)
    result = calibrate_photographs(observations)
    write_json(args.output, result)
    read_calibration(args.output)
    print("Camera model | fitting RMS (px) | selection RMS (px)")
    for candidate in result["candidates"]:
        print(f"{candidate['camera']['model']:12} | {candidate['fit_metrics']['rms_px']:16.6f} | "
              f"{candidate['selection']['metrics']['rms_px']:.6f}")
    print(f"Selected: {result['camera']['model']}; final unused-corner RMS: {result['test']['metrics']['rms_px']:.6f} px")
    print(f"Split: {len(result['split']['fit'])} fitting, {len(result['split']['selection'])} selection, "
          f"{len(result['split']['test'])} test images")
    print(f"Saved {args.output}; translations use {result['board']['length_unit']}, not meters.")


if __name__ == "__main__":
    main()
