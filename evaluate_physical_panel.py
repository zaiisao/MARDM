"""Fixed-panel physical summaries for a saved vanilla MARDM checkpoint."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.motion_process import recover_from_ric


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_motion(feature, length):
    with torch.no_grad():
        joints = recover_from_ric(torch.from_numpy(feature[:length].astype(np.float32)), 22).numpy()
    dt = 1.0 / 20.0
    root = joints[:, 0]
    root_delta = np.diff(root, axis=0)
    root_speed = np.linalg.norm(root_delta[:, [0, 2]] / dt, axis=-1)
    root_path = np.linalg.norm(root_delta[:, [0, 2]], axis=-1).sum()
    joint_delta = np.diff(joints, axis=0) / dt
    joint_speed = np.linalg.norm(joint_delta, axis=-1)
    joint_accel = np.diff(joint_delta, axis=0) / dt
    joint_accel_mag = np.linalg.norm(joint_accel, axis=-1)
    joint_jerk = np.diff(joint_accel, axis=0) / dt
    joint_jerk_mag = np.linalg.norm(joint_jerk, axis=-1)

    # Reuse the existing geometric low-and-slow contact proxy definition.
    distal = joints[:, [10, 11]]
    distal_vel = np.diff(distal, axis=0) / dt
    low = distal[1:, :, 1] < 0.08
    slow_vertical = np.abs(distal_vel[:, :, 1]) < 0.10
    candidate = low & slow_vertical
    horizontal_speed = np.linalg.norm(distal_vel[:, :, [0, 2]], axis=-1)
    sliding = horizontal_speed[candidate]
    episode_frames = []
    for side in range(2):
        row = candidate[:, side]
        starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
        ends = np.flatnonzero(row & ~np.r_[row[1:], False])
        episode_frames.extend((ends - starts + 1).tolist())
    feet_y = joints[:, [7, 8, 10, 11], 1]
    return {
        'root_horizontal_speed_m_s': float(root_speed.mean()) if len(root_speed) else 0.0,
        'root_horizontal_path_m': float(root_path),
        'joint_velocity_mean_m_s': float(joint_speed.mean()) if joint_speed.size else 0.0,
        'joint_acceleration_mean_m_s2': float(joint_accel_mag.mean()) if joint_accel_mag.size else 0.0,
        'motion_jitter_jerk_rms_m_s3': float(np.sqrt(np.mean(joint_jerk_mag ** 2))) if joint_jerk_mag.size else 0.0,
        'foot_sliding_proxy_speed_m_s': float(sliding.mean()) if len(sliding) else 0.0,
        'foot_sliding_proxy_edges': int(candidate.sum()),
        'geometric_contact_proxy_fraction': float(candidate.mean()) if candidate.size else 0.0,
        'geometric_contact_proxy_duration_s_mean': float(np.mean(episode_frames) * dt) if episode_frames else 0.0,
        'geometric_contact_proxy_episode_count': int(len(episode_frames)),
        'joint_center_penetration_fraction': float(np.mean(feet_y < 0.0)),
        'ankle_height_m_mean': float(joints[:, [7, 8], 1].mean()),
        'distal_foot_height_m_mean': float(distal[:, :, 1].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints_dir', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--panel', default='/home/sogang/jaehoon/MARDM/endpoint_recon_workspace/experiments/from_scratch/manifests/dev_panel_256.json')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--checkpoint-path', default=None,
                        help='optional milestone checkpoint containing EMA inference weights')
    args = parser.parse_args()

    panel = json.loads(Path(args.panel).read_text())
    items = panel['items']
    data_root = Path(args.dataset_dir) / 'HumanML3D'
    mean = np.load(data_root / 'Mean.npy')
    std = np.load(data_root / 'Std.npy')
    device = torch.device(args.device)

    ae = AE_models['AE_Model'](input_width=67)
    ae_ckpt = torch.load(Path(args.checkpoints_dir) / 't2m/AE/model/latest.tar', map_location='cpu')
    ae.load_state_dict(ae_ckpt['ae'])
    model = MARDM_models['MARDM-SiT-XL'](ae_dim=ae.output_emb_width, cond_mode='text')
    model_path = (Path(args.checkpoint_path) if args.checkpoint_path else
                  Path(args.checkpoints_dir) / 't2m' / args.name / 'model/latest.tar')
    checkpoint = torch.load(model_path, map_location='cpu')
    missing, unexpected = model.load_state_dict(checkpoint['ema_mardm'], strict=False)
    if unexpected or any(not key.startswith('clip_model.') for key in missing):
        raise RuntimeError(f'checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    model.to(device).eval()
    ae.to(device).eval()

    rows = []
    motion_tensors = {}
    batch_ids = sorted({int(item['generation_batch']) for item in items})
    for batch_id in batch_ids:
        selected = [item for item in items if int(item['generation_batch']) == batch_id]
        captions = [item['caption'] for item in selected]
        frames = [int(item['frames']) for item in selected]
        seed = int(selected[0]['paired_generation_seed'])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        lengths = torch.tensor(frames, device=device, dtype=torch.long)
        with torch.no_grad():
            latent = model.generate(captions, lengths // 4, 18, 4.5, temperature=1.0)
            normalized = ae.decode(latent).cpu().numpy()
        features = normalized * std + mean
        for item, feature, length in zip(selected, features, frames):
            row = {'panel_index': int(item['panel_index']), 'motion_id': item['motion_id'],
                   'category': item['category'], 'frames': length, **summarize_motion(feature, length)}
            rows.append(row)
            motion_tensors[f"motion_{int(item['panel_index']):04d}"] = feature[:length].astype(np.float32)
        print(f'physical panel batch {batch_id + 1}/{len(batch_ids)} complete', flush=True)

    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    motion_tensor_path = output / 'generated_motion_tensors.npz'
    np.savez_compressed(motion_tensor_path, **motion_tensors)
    with (output / 'per_motion.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    numeric = [key for key in rows[0] if key not in {'panel_index', 'motion_id', 'category', 'frames'}]
    summary = {key: {'mean': float(np.mean([row[key] for row in rows])),
                     'median': float(np.median([row[key] for row in rows]))} for key in numeric}
    checkpoint_sha256 = file_sha256(model_path)
    result = {'checkpoint': str(model_path), 'checkpoint_sha256': checkpoint_sha256,
              'checkpoint_total_it': int(checkpoint['total_it']),
              'panel': str(args.panel), 'panel_count': len(rows),
              'motion_tensors': str(motion_tensor_path),
              'sampling': {'steps': 18, 'cfg': 4.5, 'temperature': 1.0},
              'contact_duration_definition': 'contiguous distal foot joint (10/11) intervals with y<0.08m and absolute vertical speed<0.10m/s; geometric proxy only',
              'metrics': summary}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
