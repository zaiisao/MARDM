"""Evaluate raw/EMA J3 on the existing teacher-conditioned panel."""
import csv
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import support_point_positions
from train_physmard import load_generator
from utils.eval_utils import calculate_activation_statistics, calculate_frechet_distance
from utils.motion_process import recover_from_ric


ROOT = Path('/disk4/jaehoon/physmard_scheme1_joint_training_20261216')
RUN = Path('/disk4/jaehoon/physmard_full_geometry_gradient_20261217/J3')
DETACHED_RUN = Path('/disk4/jaehoon/physmard_nelbo_inspired_20261217/J3')
BASE = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
P0 = Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
AE = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
CONDITIONS = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/evaluation_teacher_conditioned_dev256_v3/p3_conditions.npz')


def load_models(device, delta, variant):
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(AE, map_location='cpu', weights_only=False)['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text',
        prediction='xstart', use_kl=False, contact_conditioning=True,
        contact_attention_mode='aligned_local').to(device)
    load_generator(model, BASE, P0)
    model.load_state_dict(delta, strict=False)
    model.eval()
    return model, ae


@torch.no_grad()
def generate_fixed_panel(device, variants=('raw', 'ema')):
    template = np.load(ROOT / 'generation/J3/J3_ema_step1000_generated.npz', allow_pickle=True)
    data = {}
    for key in template.files:
        data[key] = template[key]
    captions = data['captions'].tolist()
    lengths = data['lengths'].astype(np.int64)
    train_mean = torch.from_numpy(np.load('/disk4/jaehoon/HumanML3D/Mean.npy').astype(np.float32)).to(device)
    train_std = torch.from_numpy(np.load('/disk4/jaehoon/HumanML3D/Std.npy').astype(np.float32)).to(device)
    out = {}
    for variant in variants:
        checkpoint = torch.load(RUN / 'checkpoint_001000.pt', map_location='cpu', weights_only=False)
        model, ae = load_models(device, checkpoint[f'{variant}_contact'], variant)
        generated = np.zeros((len(lengths), 196, 67), dtype=np.float32)
        for seed in sorted(np.unique(data['seed']).tolist()):
            indices = np.flatnonzero(data['seed'] == seed)
            torch.manual_seed(int(seed)); np.random.seed(int(seed)); random.seed(int(seed))
            idx = torch.as_tensor(indices, device=device)
            token_lengths = torch.as_tensor(lengths[indices] // 4, device=device)
            latent = model.generate(
                [captions[i] for i in indices], token_lengths, timesteps=18,
                cond_scale=4.5, temperature=1.0,
                geometry=torch.as_tensor(data['geometry'][indices], device=device),
                contact_states=torch.as_tensor(data['contact_states'][indices], device=device).long(),
            )
            decoded = model.decoder_time_major(ae.decode(latent)).float()
            physical = decoded * train_std[None, None] + train_mean[None, None]
            for local, original in enumerate(indices):
                frame_count = int(lengths[original])
                generated[original, :frame_count] = physical[local, :frame_count].cpu().numpy()
        data_out = dict(data)
        data_out['generated_physical'] = generated
        _, joints, supports = physical_metrics(data_out)
        data_out['world_joints'] = joints.astype(np.float32)
        data_out['support_points'] = supports.astype(np.float32)
        out[variant] = data_out
        np.savez_compressed(RUN / f'{variant}_step1000_generated.npz', **data_out)
        del model, ae, checkpoint
        torch.cuda.empty_cache()
    return out


def physical_metrics(data):
    generated = torch.as_tensor(data['generated_physical'], dtype=torch.float32)
    joints = recover_from_ric(generated, 22).numpy()
    geometry = torch.as_tensor(data['geometry'], dtype=torch.float32).reshape(-1, 2, 6)
    ankles = torch.as_tensor(joints[:, :, [7, 8]], dtype=torch.float32).transpose(1, 2).reshape(-1, 196, 3)
    toes = torch.as_tensor(joints[:, :, [10, 11]], dtype=torch.float32).transpose(1, 2).reshape(-1, 196, 3)
    supports = support_point_positions(ankles, toes, geometry.reshape(-1, 6)).reshape(-1, 2, 196, 3, 3).numpy()
    rows = []
    fps = 20.0
    for i, length in enumerate(data['lengths'].astype(int)):
        state = data['contact_states'][i, :, :length]
        pts = supports[i, :, :length]
        point_index = np.where(state >= 5, 2, 1)
        selected = pts[np.arange(2)[:, None], np.arange(length)[None], point_index]
        speed = np.linalg.norm(np.diff(selected[..., (0, 2)], axis=1), axis=-1) * fps
        current = state[:, 1:]
        valid_stick = np.isin(current, (1, 3, 5))
        valid_slide = np.isin(current, (2, 4, 6))
        sticking_speed = float(speed[valid_stick].mean()) if valid_stick.any() else 0.0
        sliding_speed = float(speed[valid_slide].mean()) if valid_slide.any() else 0.0
        contact = state > 0
        contact_height = float(np.abs(selected[..., 1][contact]).mean()) if contact.any() else 0.0
        air = state == 0
        air_height = float(selected[..., 1][air].mean()) if air.any() else 0.0
        foot_y = joints[i, :length, [7, 10, 8, 11], 1]
        depth = np.maximum(-foot_y, 0.0)
        root = joints[i, :length, 0][:, (0, 2)]
        root_path = float(np.linalg.norm(np.diff(root, axis=0), axis=-1).sum())
        accel = np.diff(joints[i, :length, 1:], n=2, axis=0) * fps * fps
        jitter = float(np.sqrt(np.square(accel).mean())) if accel.size else 0.0
        rows.append({
            'motion_id': str(data['motion_ids'][i]), 'plan': str(data['plan'][i]),
            'seed': int(data['seed'][i]), 'length': int(length),
            'sticking_support_speed_mps': sticking_speed,
            'sliding_support_speed_mps': sliding_speed,
            'absolute_contact_support_height_m': contact_height,
            'air_support_height_m': air_height,
            'foot_penetration_mean_m': float(depth.mean()),
            'foot_penetration_max_m': float(depth.max()),
            'foot_penetration_rate_gt_1mm': float((depth > .001).mean()),
            'root_path_m': root_path,
            'pose_jitter_rms_m_per_s2': jitter,
            'local_joint_path_m_per_joint': float(np.linalg.norm(
                np.diff(joints[i, :length, 1:] - joints[i, :length, 0:1], axis=0),
                axis=-1).sum(axis=0).mean()) if length > 1 else 0.0,
            'airborne_fraction': float(air.mean()),
        })
    return rows, joints, supports


def calculate_panel_fid(data, real_embeddings, wrapper, eval_mean, eval_std, device):
    """Motion-encoder FID for 80 panel generations against 256 real dev motions."""
    generated = data['generated_physical']
    lengths = torch.as_tensor(data['lengths'], device=device, dtype=torch.long)
    generated_eval = np.zeros_like(generated)
    for i, length in enumerate(lengths.tolist()):
        generated_eval[i, :length] = (generated[i, :length] - eval_mean) / eval_std
    gen_embeddings = []
    for start in range(0, len(generated_eval), 16):
        batch_len = lengths[start:start + 16]
        emb, _ = wrapper.get_motion_embeddings(
            torch.as_tensor(generated_eval[start:start + 16], device=device), batch_len
        )
        gen_embeddings.append(emb.cpu().numpy())

    gen_np = np.concatenate(gen_embeddings)
    gt_mu, gt_cov = calculate_activation_statistics(real_embeddings)
    gen_mu, gen_cov = calculate_activation_statistics(gen_np)
    return float(calculate_frechet_distance(gt_mu, gt_cov, gen_mu, gen_cov)), len(gen_np), len(real_embeddings)


def text_motion_metrics(data, wrapper, eval_mean, eval_std, device):
    """Reproduce paired CLIP alignment and text-motion matching distance."""
    from utils.glove import GloVe, POS_enumerator
    vectorizer = GloVe('/home/sogang/jaehoon/MARDM/glove', 'our_vab')
    n, max_tokens = len(data['captions']), 22
    word_embeddings = np.zeros((n, max_tokens, 300), dtype=np.float32)
    pos_onehots = np.zeros((n, max_tokens, len(POS_enumerator)), dtype=np.float32)
    caption_lengths = np.zeros(n, dtype=np.int64)
    text_root = Path('/disk4/jaehoon/HumanML3D/texts')
    for i, (motion_id, caption) in enumerate(zip(data['motion_ids'], data['captions'])):
        tokens = None
        for line in (text_root / f'{motion_id}.txt').read_text().splitlines():
            parts = line.split('#')
            if parts[0].strip() == str(caption):
                tokens = parts[1].split(' ')
                break
        if tokens is None:
            raise ValueError(f'could not match evaluation caption for {motion_id}: {caption}')
        if len(tokens) < 20:
            tokens = ['sos/OTHER'] + tokens + ['eos/OTHER']
            caption_lengths[i] = len(tokens)
            tokens += ['unk/OTHER'] * (max_tokens - len(tokens))
        else:
            tokens = ['sos/OTHER'] + tokens[:20] + ['eos/OTHER']
            caption_lengths[i] = len(tokens)
        for j, token in enumerate(tokens):
            word_embeddings[i, j], pos_onehots[i, j] = vectorizer[token]

    lengths = torch.as_tensor(data['lengths'], dtype=torch.long, device=device)
    physical = data['generated_physical']
    normalized = np.zeros_like(physical)
    for i, length in enumerate(lengths.tolist()):
        normalized[i, :length] = (physical[i, :length] - eval_mean) / eval_std
    captions = [str(value) for value in data['captions']]
    caption_order = np.argsort(caption_lengths)[::-1].copy()
    (et, em), (clip_et, clip_em) = wrapper.get_co_embeddings(
        torch.as_tensor(word_embeddings[caption_order], device=device),
        torch.as_tensor(pos_onehots[caption_order], device=device),
        torch.as_tensor(caption_lengths[caption_order], device=device),
        [captions[i] for i in caption_order],
        torch.as_tensor(normalized[caption_order], device=device), lengths[caption_order],
    )
    sorted_indices = np.argsort(lengths.cpu().numpy()[caption_order])[::-1].copy()
    matching_sorted = torch.linalg.vector_norm(et - em, dim=-1).cpu().numpy()
    matching = np.zeros(n, dtype=np.float32)
    matching[caption_order[sorted_indices]] = matching_sorted
    clip_alignment = np.zeros(n, dtype=np.float32)
    clip_alignment[caption_order] = (clip_et * clip_em).sum(dim=-1).cpu().numpy()
    return clip_alignment, matching


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generate-variant', choices=('raw', 'ema'))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('the fixed-panel generation evaluation requires CUDA')
    device = torch.device(args.device)
    if args.generate_variant:
        generate_fixed_panel(device, variants=(args.generate_variant,))
        return
    generated_files = {variant: RUN / f'{variant}_step1000_generated.npz' for variant in ('raw', 'ema')}
    if all(path.exists() for path in generated_files.values()):
        outputs = {variant: np.load(path, allow_pickle=True) for variant, path in generated_files.items()}
    else:
        outputs = generate_fixed_panel(device)
    real_ids = np.load(CONDITIONS, allow_pickle=True)['motion_ids'].tolist()
    os.chdir('/home/sogang/jaehoon/MARDM')
    from utils.evaluators import Evaluators
    eval_mean = np.load('/home/sogang/jaehoon/MARDM/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
    eval_std = np.load('/home/sogang/jaehoon/MARDM/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
    wrapper = Evaluators('t2m', device)
    real_root = Path('/disk4/jaehoon/HumanML3D/new_joint_vecs')
    real_motions, real_lengths = [], []
    for motion_id in real_ids:
        motion = np.load(real_root / f'{motion_id}.npy').astype(np.float32)
        length = min(len(motion), 196)
        normalized = np.zeros((196, 67), dtype=np.float32)
        normalized[:length] = (motion[:length, :67] - eval_mean) / eval_std
        real_motions.append(normalized); real_lengths.append(length)
    real_motions = np.stack(real_motions)
    real_lengths = torch.as_tensor(real_lengths, device=device, dtype=torch.long)
    real_batches = []
    for start in range(0, len(real_motions), 16):
        embedding, _ = wrapper.get_motion_embeddings(
            torch.as_tensor(real_motions[start:start + 16], device=device), real_lengths[start:start + 16])
        real_batches.append(embedding.cpu().numpy())
    real_embeddings = np.concatenate(real_batches)
    baseline = {variant: np.load(DETACHED_RUN / f'{variant}_step1000_generated.npz', allow_pickle=True)
                for variant in ('raw', 'ema')}
    summary = {'evaluation_protocol': 'existing J3 teacher-conditioned panel: 8 motions × 5 plans × 2 seeds; MAR=18, CFG=4.5, temperature=1. FID uses 80 panel generations against 256 real dev motions.', 'baseline': 'detached-geometry NELBO J3 raw/EMA step 1000', 'variants': {}}
    for variant, data in outputs.items():
        rows, joints, supports = physical_metrics(data)
        clip_alignment, matching = text_motion_metrics(data, wrapper, eval_mean, eval_std, device)
        for i, row in enumerate(rows):
            row['clip_alignment'] = float(clip_alignment[i])
            row['matching_distance'] = float(matching[i])
        fid, generated_count, real_count = calculate_panel_fid(
            data, real_embeddings, wrapper, eval_mean, eval_std, device)
        with (RUN / f'{variant}_step1000_metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        summary['variants'][variant] = {
            'motion_encoder_fid': fid,
            'fid_generated_samples': generated_count,
            'fid_real_samples': real_count,
            'metrics_mean': {key: float(np.mean([row[key] for row in rows]))
                             for key in rows[0] if key not in ('motion_id', 'plan', 'seed', 'length')},
        }
        summary['variants'][variant]['per_case_metrics'] = f'{variant}_step1000_metrics.csv'
        baseline_rows, _, _ = physical_metrics(baseline[variant])
        baseline_clip_alignment, baseline_matching = text_motion_metrics(
            baseline[variant], wrapper, eval_mean, eval_std, device)
        for i, row in enumerate(baseline_rows):
            row['clip_alignment'] = float(baseline_clip_alignment[i])
            row['matching_distance'] = float(baseline_matching[i])
        baseline_fid, baseline_count, _ = calculate_panel_fid(
            baseline[variant], real_embeddings, wrapper, eval_mean, eval_std, device)
        with (RUN / f'reference_{variant}_step1000_metrics.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(baseline_rows[0]))
            writer.writeheader(); writer.writerows(baseline_rows)
        summary['variants'][f'reference_{variant}'] = {
            'motion_encoder_fid': baseline_fid,
            'fid_generated_samples': baseline_count,
            'fid_real_samples': len(real_embeddings),
            'metrics_mean': {key: float(np.mean([row[key] for row in baseline_rows]))
                             for key in baseline_rows[0] if key not in ('motion_id', 'plan', 'seed', 'length')},
            'per_case_metrics': f'reference_{variant}_step1000_metrics.csv',
        }
        new_by_case = {(r['motion_id'], r['plan'], r['seed']): r for r in rows}
        baseline_by_case = {(r['motion_id'], r['plan'], r['seed']): r for r in baseline_rows}
        gt_root_path = {}
        gt_local_path = {}
        motion_root = Path('/disk4/jaehoon/HumanML3D/new_joint_vecs')
        for motion_id in {r['motion_id'] for r in rows}:
            gt_length = next(r['length'] for r in rows if r['motion_id'] == motion_id)
            gt = np.load(motion_root / f'{motion_id}.npy').astype(np.float32)[:gt_length, :67]
            gt_joints = recover_from_ric(torch.as_tensor(gt), 22).numpy()
            gt_root_path[motion_id] = float(np.linalg.norm(np.diff(gt_joints[:, 0, (0, 2)], axis=0), axis=-1).sum())
            gt_local_path[motion_id] = float(np.linalg.norm(
                np.diff(gt_joints[:, 1:] - gt_joints[:, 0:1], axis=0), axis=-1).sum(axis=0).mean())
        paired = []
        for key, current in new_by_case.items():
            previous = baseline_by_case[key]
            root_delta = current['root_path_m'] - previous['root_path_m']
            row = {'motion_id': key[0], 'plan': key[1], 'seed': key[2],
                   'baseline_sticking_speed_mps': previous['sticking_support_speed_mps'],
                   'new_sticking_speed_mps': current['sticking_support_speed_mps'],
                   'sticking_speed_delta_mps': current['sticking_support_speed_mps'] - previous['sticking_support_speed_mps'],
                   'baseline_root_path_m': previous['root_path_m'], 'new_root_path_m': current['root_path_m'],
                   'root_path_delta_m': root_delta, 'root_movement_decreased': root_delta < 0,
                   'root_movement_within_10_percent': abs(root_delta) <= 0.1 * max(previous['root_path_m'], 1e-8),
                   'ground_truth_root_path_m': gt_root_path[key[0]],
                   'baseline_local_joint_path_m_per_joint': previous['local_joint_path_m_per_joint'],
                   'new_local_joint_path_m_per_joint': current['local_joint_path_m_per_joint'],
                   'ground_truth_local_joint_path_m_per_joint': gt_local_path[key[0]]}
            paired.append(row)
        paired_path = RUN / f'{variant}_paired_motion_changes.csv'
        with paired_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(paired[0]))
            writer.writeheader(); writer.writerows(paired)
        for subset_name, subset in (
            ('all', paired),
            ('root_movement_decreased', [r for r in paired if r['root_movement_decreased']]),
            ('root_movement_within_10_percent', [r for r in paired if r['root_movement_within_10_percent']]),
        ):
            summary['variants'][variant].setdefault('paired_sticking_speed_delta', {})[subset_name] = {
                'count': len(subset),
                'mean_mps': float(np.mean([r['sticking_speed_delta_mps'] for r in subset])) if subset else None,
                'median_mps': float(np.median([r['sticking_speed_delta_mps'] for r in subset])) if subset else None}
        summary['variants'][variant]['paired_changes_csv'] = paired_path.name
        summary['variants'][variant]['movement_magnitudes'] = {
            'generated_root_path_mean_m': float(np.mean([r['root_path_m'] for r in rows])),
            'ground_truth_root_path_mean_m': float(np.mean([gt_root_path[r['motion_id']] for r in rows])),
            'generated_local_joint_path_mean_m_per_joint': float(np.mean([r['local_joint_path_m_per_joint'] for r in rows])),
            'ground_truth_local_joint_path_mean_m_per_joint': float(np.mean([gt_local_path[r['motion_id']] for r in rows]))}
    (RUN / 'evaluation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
