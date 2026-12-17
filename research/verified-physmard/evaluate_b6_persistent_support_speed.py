#!/usr/bin/env python3
"""Add MAP-persistent sticking/sliding support speeds to the common panel."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / 'research/historical-physical-evaluation'
ARRAYS = Path('/disk4/jaehoon/physmard_verified_20261217/generated')
REFERENCE = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/validation_reference_panel_256.npz')
ENDPOINT = Path('/home/sogang/jaehoon/MARDM/endpoint_recon_workspace')
FATCAT = Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/fatcat_import/data/ssd0/jaehoon/physmard_b6_historical_replay_20261127/git_sources/afd61a4cd23ebefe4e0068048c6a0cdaeed8970f')
TEACHER = Path('/disk4/jaehoon/physmard_recovery_closeout_20261203/teacher_provenance')
UI_PATH = Path('/home/sogang/jaehoon/MARDM/private/physmard_source_review/unrestricted_support_height_inference.py')
B6_PATH = Path('/home/sogang/jaehoon/MARDM/models/foot_contact/checkpoints/humanml3d_best.pt')
ARMS = ('recorded_validation_reference', 'AE_reconstruction', 'Original_released', 'xstart_48k_ema',
        'Corrected_P0_EMA', 'Corrected_J3_EMA', 'Verified_P0_EMA', 'Verified_J3_EMA')
FPS = 20.0


def persistent_speeds(state, points):
    """Use B6 framewise MAP states; measure same-state transitions 1/3/5 and 2/4/6."""
    state = np.asarray(state, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if state.ndim != 3 or state.shape[0] != 2 or state.shape[-1] != 7:
        raise ValueError(f'expected B6 state [2,T,7], got {state.shape}')
    if points.shape != (state.shape[1], 2, 3, 3):
        raise ValueError(f'expected support points [T,2,3,3], got {points.shape}')
    if state.shape[1] < 2:
        return {name: None for name in ('map_persistent_sticking_speed_cm_s',
                                        'map_persistent_sliding_speed_cm_s',
                                        'map_sticking_self_transition_fraction')}
    map_state = state.argmax(axis=-1)
    prev, cur = map_state[:, :-1], map_state[:, 1:]
    pad_speed = np.linalg.norm(np.diff(points[:, :, 1, :][:, :, [0, 2]], axis=0), axis=-1) * FPS * 100.0
    tip_speed = np.linalg.norm(np.diff(points[:, :, 2, :][:, :, [0, 2]], axis=0), axis=-1) * FPS * 100.0
    is_stick = (prev == cur) & np.isin(cur, (1, 3, 5))
    is_slide = (prev == cur) & np.isin(cur, (2, 4, 6))
    def values(selected):
        vals = []
        for foot, ti in zip(*np.nonzero(selected)):
            state_id = int(cur[foot, ti])
            vals.append(float((tip_speed if state_id in (5, 6) else pad_speed)[ti, foot]))
        return vals
    stick = values(is_stick)
    slide = values(is_slide)
    count = int(is_stick.sum() + is_slide.sum())
    return {
        'map_persistent_sticking_speed_cm_s': float(np.mean(stick)) if stick else None,
        'map_persistent_sliding_speed_cm_s': float(np.mean(slide)) if slide else None,
        'map_sticking_self_transition_fraction': float(is_stick.sum() / count) if count else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable for B6 inference: {device}')
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    sys.path.insert(0, str(ENDPOINT)); sys.path.extend((str(FATCAT), str(TEACHER)))
    import experiments.from_scratch.scripts.run_mar_cfg_ablation as mar
    mar.DEVICE = device
    from original_raw_B6_source.inference import load_model
    spec = importlib.util.spec_from_file_location('persistent_speed_ui', UI_PATH)
    ui = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ui; spec.loader.exec_module(ui)
    b6 = load_model(str(device), checkpoint=str(B6_PATH)).eval().requires_grad_(False)
    cfg = ui.Config(name='historical_physical_evaluation', arm='unrestricted')
    panel = sorted(json.loads((HIST / 'dev_panel_256.json').read_text())['items'], key=lambda r: int(r['panel_index']))
    eval_mean = np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    reference = np.load(REFERENCE, allow_pickle=False)['normalized_motions'].astype(np.float32)
    for arm in ARMS:
        path = None if arm == 'recorded_validation_reference' else ARRAYS / arm / 'generated_dev_panel_256.npz'
        normalized = reference if path is None else np.load(path, allow_pickle=False)['normalized_motions'].astype(np.float32)
        per_motion = []
        with torch.no_grad():
            for row in panel:
                i, length = int(row['panel_index']), int(row['frames'])
                physical = normalized[i, :length] * eval_std + eval_mean
                joints = mar.recover_from_ric(physical)
                pot = ui.foot_potentials(b6, joints, samples=8, seed=734101 + i)
                post = ui.infer(pot, cfg)
                points = pot['mean_points'].transpose(1, 0, 2, 3).astype(np.float64)
                metrics = persistent_speeds(post['state'], points)
                per_motion.append((i, metrics))
                if (i + 1) % 32 == 0:
                    print(f'{arm}: {i + 1}/256', flush=True)
        result_path = ROOT / 'research/verified-physmard/results' / f'{arm}_per_motion.json'
        result = json.loads(result_path.read_text())
        lookup = dict(per_motion)
        for record in result['per_motion']:
            record.update(lookup[int(record['panel_index'])])
        result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(f'added B6 MAP persistent speeds: {arm}', flush=True)


if __name__ == '__main__':
    main()
