"""Rebuild the synthetic planar-camera experiment and its browser reference."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibration_math import synthetic_calibration, calibration_residual, lm_step, refine, project_world


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (np.floating, np.integer)): return value.item()
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list): return [plain(v) for v in value]
    return value


def build():
    study = synthetic_calibration(.15)
    fn = lambda parameters: calibration_residual(parameters, study['board'], study['observations'])
    first = lm_step(fn, study['initial'], study['scales'])
    fitted, trace = refine(fn, study['initial'], study['scales'])
    study['first_step_reference'] = {k: first[k] for k in ('parameters', 'cost_before', 'cost_candidate', 'accepted')}
    study['fit_reference'] = fitted
    study['fit_trace'] = trace
    study['test_observations'] = project_world(study['board'], study['intrinsics_true'], study['test_pose'], study['distortion_true'])
    study['test_pose_indices'] = [0, 2, 4, 5, 9, 15, 17, 19]
    study['test_evaluation_indices'] = [i for i in range(20) if i not in study['test_pose_indices']]
    study['description'] = 'Synthetic board. Four fitting views; a fifth view is excluded from intrinsic/distortion fitting.'
    study['image_size'] = [640, 480]
    study['board_units'] = 'meters'
    target = ROOT/'site/dist/data/calibration-study.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plain(study), indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('Built synthetic calibration study; point RMS:', np.sqrt(np.mean(fn(fitted)**2)*2))


if __name__ == '__main__': build()
