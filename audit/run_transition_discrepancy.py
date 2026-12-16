"""CPU-capable paired P3 posterior sensitivity audit for the stick transition rule."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

from models.foot_contact import load_posterior, exact_edge_marginals, ffbs_sample
from models.foot_contact.geometry import FPS, foot_frame, support_point_positions

P3 = Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
DATA = Path('/disk4/jaehoon/HumanML3D')


def corrected_compatibility(model, ankle, toe, geometry, lengths):
    frame, _ = model.compatibility(ankle, toe, geometry, lengths)
    batch, frames = ankle.shape[:2]
    points = support_point_positions(ankle, toe, geometry)
    velocity = (points[:, 1:] - points[:, :-1])[..., (0, 2)] * FPS
    support_id = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=ankle.device)
    selected = velocity[:, :, support_id, :].permute(0, 1, 2, 3)
    prev = torch.arange(7, device=ankle.device)[:, None]
    cur = torch.arange(7, device=ankle.device)[None, :]
    groups = torch.tensor([0, 1, 1, 2, 2, 3, 3], device=ankle.device)
    same_region = groups[:, None] == groups[None, :]
    stick = (prev == cur) & ((cur == 1) | (cur == 3) | (cur == 5))
    slide = same_region & ~stick & (prev != 0) & (cur != 0)
    scales = model.scales()
    sd = torch.where(stick, scales['stick_speed_sd'],
                     torch.where(slide, scales['slide_speed_sd'], scales['free_speed_sd']))
    # [B,T-1,state,xy], then broadcast across previous/current state pair.
    values = selected[:, :, None, :, :]
    edge = Normal(0., sd[None, None, :, :, None]).log_prob(values).sum(-1)
    edge = edge * (torch.arange(frames - 1, device=ankle.device)[None, :, None, None] + 1 < lengths[:, None, None, None])
    return frame, edge


def entropy(p):
    return -(p.clamp_min(1e-12).log() * p).sum(-1)


def runs(states, selected):
    values = states[selected]
    if values.numel() == 0:
        return 0, 0.0
    sliding_mask = (values == 2) | (values == 4) | (values == 6)
    changes = torch.ones_like(values, dtype=torch.bool)
    changes[1:] = sliding_mask[1:] != sliding_mask[:-1]
    starts = changes.nonzero().flatten()
    ends = torch.cat((starts[1:], torch.tensor([len(values)], device=values.device)))
    vals = sliding_mask[starts]
    lens = ends - starts
    return int(vals.sum()), float(lens[vals].float().mean()) if vals.any() else 0.0


def weighted_quantiles(values, weights):
    values = values.detach().cpu().numpy().reshape(-1)
    weights = weights.detach().cpu().numpy().reshape(-1)
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cdf = np.cumsum(weights) / max(np.sum(weights), 1e-12)
    return [float(np.interp(q, cdf, values)) for q in (.1, .5, .9)]


def one_summary(model, ankle, toe, lengths, text, geom_noise, path_seed):
    b, frames = lengths.shape[0], ankle.shape[2]
    sides = torch.arange(2).repeat(b)
    flat_len = lengths[:, None].expand(-1, 2).reshape(-1)
    flat_text = text.repeat_interleave(2, 0)
    a, t = ankle.reshape(b * 2, frames, 3), toe.reshape(b * 2, frames, 3)
    with torch.no_grad():
        mu, chol = model.geometry_encoder(a, t, flat_len, sides)
        geometry = mu + torch.matmul(chol, geom_noise.unsqueeze(-1)).squeeze(-1)
        old_frame, old_ll = model.compatibility(a, t, geometry, flat_len)
        new_frame, new_ll = corrected_compatibility(model, a, t, geometry, flat_len)
        init, prior_edge = model.contact_prior(flat_text, geometry, sides, frames)
        old_edge, new_edge = prior_edge + old_ll, prior_edge + new_ll
        old_marg, old_xi = exact_edge_marginals(init, old_frame, old_edge, flat_len)
        new_marg, new_xi = exact_edge_marginals(init, new_frame, new_edge, flat_len)
        old_z = model_chain_z(init, old_frame, old_edge, flat_len)
        new_z = model_chain_z(init, new_frame, new_edge, flat_len)
        gen1 = torch.Generator().manual_seed(path_seed)
        gen2 = torch.Generator().manual_seed(path_seed)
        old_path = ffbs_sample(init, old_frame, old_edge, flat_len, 1, gen1)[0]
        new_path = ffbs_sample(init, new_frame, new_edge, flat_len, 1, gen2)[0]
        valid = torch.arange(frames)[None] < flat_len[:, None]
        old_occ = (old_marg * valid[..., None]).sum((0, 1)) / valid.sum().clamp_min(1)
        new_occ = (new_marg * valid[..., None]).sum((0, 1)) / valid.sum().clamp_min(1)
        old_trans = (old_xi * (torch.arange(frames - 1)[None, :, None, None] + 1 < flat_len[:, None, None, None])).sum((0, 1))
        new_trans = (new_xi * (torch.arange(frames - 1)[None, :, None, None] + 1 < flat_len[:, None, None, None])).sum((0, 1))
        trans_den = (flat_len - 1).clamp_min(0).sum().clamp_min(1)
        old_trans, new_trans = old_trans / trans_den, new_trans / trans_den
        old_ent = (entropy(old_marg) * valid).sum() / valid.sum().clamp_min(1)
        new_ent = (entropy(new_marg) * valid).sum() / valid.sum().clamp_min(1)
        disagreement = ((old_path != new_path) & valid).sum() / valid.sum().clamp_min(1)
        points = support_point_positions(a, t, geometry)
        speed = torch.zeros((b * 2, frames, 3))
        if frames > 1:
            speed[:, 1:] = torch.linalg.vector_norm((points[:, 1:] - points[:, :-1])[..., (0, 2)] * FPS, dim=-1)
            speed[:, 0] = speed[:, 1]
        height = points[..., 1]
        _, _, _, pitch = foot_frame(a, t); pitch = pitch.squeeze(-1)
        # Per-state posterior-weighted physical observations and speed strata.
        by_state = {}
        for state in range(7):
            prob = old_marg[..., state] * valid
            corr_prob = new_marg[..., state] * valid
            denom = prob.sum().clamp_min(1e-12)
            cdenom = corr_prob.sum().clamp_min(1e-12)
            sid = 2 if state >= 5 else 1
            by_state[str(state)] = {
                'old_speed_mean_mps': float((speed[..., sid] * prob).sum() / denom),
                'new_speed_mean_mps': float((speed[..., sid] * corr_prob).sum() / cdenom),
                'old_height_mean_m': float((height[..., sid] * prob).sum() / denom),
                'new_height_mean_m': float((height[..., sid] * corr_prob).sum() / cdenom),
                'old_pitch_mean_rad': float((pitch * prob).sum() / denom),
                'new_pitch_mean_rad': float((pitch * corr_prob).sum() / cdenom),
                'old_speed_p10_p50_p90_mps': weighted_quantiles(speed[..., sid], prob),
                'new_speed_p10_p50_p90_mps': weighted_quantiles(speed[..., sid], corr_prob),
                'old_height_p10_p50_p90_m': weighted_quantiles(height[..., sid], prob),
                'new_height_p10_p50_p90_m': weighted_quantiles(height[..., sid], corr_prob),
                'old_pitch_p10_p50_p90_rad': weighted_quantiles(pitch, prob),
                'new_pitch_p10_p50_p90_rad': weighted_quantiles(pitch, corr_prob),
            }
        stratified = {}
        region_states = {'flat': (1, 2), 'forefoot': (3, 4), 'toe_tip': (5, 6)}
        for region, state_ids in region_states.items():
            sid = 2 if region == 'toe_tip' else 1
            region_mass_old = old_marg[..., list(state_ids)].sum(-1)
            region_mass_new = new_marg[..., list(state_ids)].sum(-1)
            stratified[region] = {}
            for bin_name, low, high in (('slow', 0., .12), ('moderate', .12, .35), ('fast', .35, float('inf'))):
                in_bin = (speed[..., sid] >= low) & (speed[..., sid] < high) & valid
                den_old = (region_mass_old * valid).sum().clamp_min(1e-12)
                den_new = (region_mass_new * valid).sum().clamp_min(1e-12)
                stratified[region][bin_name] = {
                    'old_region_posterior_mass_fraction': float((region_mass_old * in_bin).sum() / den_old),
                    'new_region_posterior_mass_fraction': float((region_mass_new * in_bin).sum() / den_new),
                }
        run_stats_old = [runs(old_path[i], torch.arange(frames) < flat_len[i]) for i in range(len(flat_len))]
        run_stats_new = [runs(new_path[i], torch.arange(frames) < flat_len[i]) for i in range(len(flat_len))]
        return {
            'geometry_sample': geometry.reshape(b, 2, 6).cpu().tolist(),
            'old_sampled_states': old_path.reshape(b, 2, frames).cpu().tolist(),
            'new_sampled_states': new_path.reshape(b, 2, frames).cpu().tolist(),
            'geometry_sample': geometry.reshape(b, 2, 6).cpu().tolist(),
            'old_sampled_states': old_path.reshape(b, 2, frames).cpu().tolist(),
            'new_sampled_states': new_path.reshape(b, 2, frames).cpu().tolist(),
            'old_state_occupancy': old_occ.tolist(), 'new_state_occupancy': new_occ.tolist(),
            'old_transition_occupancy': old_trans.flatten().tolist(), 'new_transition_occupancy': new_trans.flatten().tolist(),
            'old_entropy_nats': float(old_ent), 'new_entropy_nats': float(new_ent),
            'marginal_mean_abs_change': float((old_marg - new_marg).abs()[valid].mean()),
            'sampled_path_disagreement': float(disagreement),
            'old_log_partition_mean': float(old_z.mean()), 'new_log_partition_mean': float(new_z.mean()),
            'log_partition_delta': float((new_z - old_z).mean()),
            'state_observations': by_state,
            'speed_stratified_region_mass': stratified,
            'path_sliding_runs_old': int(sum(x[0] for x in run_stats_old)),
            'path_sliding_runs_new': int(sum(x[0] for x in run_stats_new)),
            'path_mean_sliding_episode_frames_old': float(np.mean([x[1] for x in run_stats_old if x[0]])) if any(x[0] for x in run_stats_old) else 0.,
            'path_mean_sliding_episode_frames_new': float(np.mean([x[1] for x in run_stats_new if x[0]])) if any(x[0] for x in run_stats_new) else 0.,
        }


def model_chain_z(init, frame, edge, lengths):
    from models.foot_contact.chain import chain_log_partition_forward
    return chain_log_partition_forward(init, frame, edge, lengths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='audit/results/transition_per_motion.jsonl')
    p.add_argument('--summary', default='audit/results/transition_summary.json')
    p.add_argument('--count', type=int, default=128)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    device = torch.device(a.device)
    model, _, sha = load_posterior(P3, device)
    ids = [s.strip() for s in (DATA / 'test.txt').read_text().splitlines() if s.strip()]
    examples = []
    for clip in ids:
        path = DATA / 'new_joints' / f'{clip}.npy'
        cap_path = DATA / 'texts' / f'{clip}.txt'
        if path.exists() and cap_path.exists():
            joints = np.load(path).astype('float32')
            cap = next((line.split('#')[0].strip() for line in cap_path.read_text().splitlines() if line.split('#')[0].strip()), None)
            if joints.ndim == 3 and joints.shape[1:] == (22, 3) and joints.shape[0] > 1 and cap:
                examples.append((clip, joints, cap))
        if len(examples) == a.count:
            break
    if len(examples) != a.count:
        raise RuntimeError(f'only found {len(examples)} complete held-out motions')
    import clip
    clip_model, _ = clip.load('ViT-B/32', device=str(device), jit=False)
    clip_model.eval().requires_grad_(False)
    outpath, sumpath = Path(a.output), Path(a.summary)
    outpath.parent.mkdir(parents=True, exist_ok=True); sumpath.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.no_grad():
        for start in range(0, len(examples), 8):
            batch = examples[start:start + 8]
            frames = max(len(x[1]) for x in batch)
            ankles, toes = [], []
            for _, joints, _ in batch:
                pad = np.repeat(joints[-1:], frames - len(joints), axis=0) if len(joints) < frames else joints[:0]
                joints = np.concatenate((joints, pad), 0) if len(pad) else joints
                ankles.append(joints[:, [7, 8]].transpose(1, 0, 2))
                toes.append(joints[:, [10, 11]].transpose(1, 0, 2))
            ankle = torch.tensor(np.stack(ankles), device=device)
            toe = torch.tensor(np.stack(toes), device=device)
            lengths = torch.tensor([len(x[1]) for x in batch], device=device)
            token = clip.tokenize([x[2] for x in batch], truncate=True).to(device)
            text = clip_model.encode_text(token).float()
            b = len(batch); flat = b * 2
            sides = torch.arange(2, device=device).repeat(b)
            mu, _ = model.geometry_encoder(ankle.reshape(flat, frames, 3), toe.reshape(flat, frames, 3), lengths[:, None].expand(-1, 2).reshape(-1), sides)
            for k, (clip_id, joints, caption) in enumerate(batch):
                noise = torch.randn((2, 6), generator=torch.Generator().manual_seed(918273 + start + k))
                result = one_summary(model, ankle[k:k+1], toe[k:k+1], lengths[k:k+1], text[k:k+1], noise, 62500 + start + k)
                result.update({'clip_id': clip_id, 'frames': int(lengths[k]), 'annotation_status': 'no independent contact annotation found'})
                rows.append(result)
    with outpath.open('w') as f:
        for row in rows: f.write(json.dumps(row) + '\n')
    old_occ = np.mean([r['old_state_occupancy'] for r in rows], axis=0)
    new_occ = np.mean([r['new_state_occupancy'] for r in rows], axis=0)
    summary = {'checkpoint': str(P3), 'checkpoint_sha256': sha, 'data_split': 'HumanML3D test.txt',
        'motion_count': len(rows), 'seed_geometry': 918273, 'seed_ffbs_base': 62500,
        'old_state_occupancy_mean': old_occ.tolist(), 'new_state_occupancy_mean': new_occ.tolist(),
        'mean_log_partition_delta': float(np.mean([r['log_partition_delta'] for r in rows])),
        'mean_posterior_entropy_old': float(np.mean([r['old_entropy_nats'] for r in rows])),
        'mean_posterior_entropy_new': float(np.mean([r['new_entropy_nats'] for r in rows])),
        'mean_marginal_abs_change': float(np.mean([r['marginal_mean_abs_change'] for r in rows])),
        'mean_sampled_path_disagreement': float(np.mean([r['sampled_path_disagreement'] for r in rows])),
        'independent_contact_annotations': 'not present in the located HumanML3D test assets; heuristic labels not scored as truth'}
    sumpath.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
