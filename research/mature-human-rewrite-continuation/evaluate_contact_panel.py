"""Audit prescribed and realized contacts on matched fixed-panel generations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from models.foot_contact import ContactModel
from models.foot_contact.chain import chain_marginals
from models.foot_contact.geometry import (
    STICK, classify_contact_transitions, foot_measurements, support_indices,
)
from models.foot_contact.prior import contact_prior_for_lengths


FPS = 20.0
METRICS = (
    'prescribed_ground_fraction', 'geometric_contact_coverage',
    'prescribed_support_height_compliance', 'ground_state_precision',
    'ground_state_recall', 'airborne_contact_incompatible_fraction',
    'grounded_contact_missing_fraction', 'sticking_transition_count',
    'sticking_geometric_compliance', 'sticking_support_speed_m_s',
    'sticking_speed_within_2sd', 'sticking_support_speed_conditioned_on_realized_contact_m_s',
    'sticking_interval_net_displacement_m',
    'contact_compliant_sticking_interval_net_displacement_m',
    'posterior_state_exact_agreement', 'posterior_grounded_agreement',
)


def _divide(num, den):
    return float(num / den) if den else None


def posterior_map(post, world, geometry, lengths, text_features, device):
    b, frames = world.shape[:2]
    w = torch.as_tensor(world, dtype=torch.float32, device=device)
    geom = torch.as_tensor(geometry, dtype=torch.float32, device=device).reshape(b * 2, 6)
    lens = torch.as_tensor(lengths, dtype=torch.long, device=device)
    foot_lens = lens.repeat_interleave(2)
    sides = torch.arange(2, device=device).repeat(b)
    text = torch.as_tensor(text_features, dtype=torch.float32, device=device).repeat_interleave(2, 0)
    ankle = w[:, :, [7, 8]].transpose(1, 2).reshape(b * 2, frames, 3)
    toe = w[:, :, [10, 11]].transpose(1, 2).reshape(b * 2, frames, 3)
    frame, edge_likelihood = post.observation_likelihood.compatibility(ankle, toe, geom, foot_lens)
    initial, edge = contact_prior_for_lengths(
        post.contact_prior, text, geom, sides, frames, foot_lens
    )
    marginals, _ = chain_marginals(initial, frame, edge + edge_likelihood, foot_lens)
    return marginals.argmax(-1).reshape(b, 2, frames).cpu().numpy()


def motion_metrics(world, states, geometry, lengths, posterior_states,
                   height_tol, stick_speed_tol):
    b, frames = world.shape[:2]
    device = torch.device('cpu')
    w = torch.as_tensor(world, dtype=torch.float32, device=device)
    st = torch.as_tensor(states, dtype=torch.long, device=device)
    lens = torch.as_tensor(lengths, dtype=torch.long, device=device)
    geom = torch.as_tensor(geometry, dtype=torch.float32, device=device).reshape(b * 2, 6)
    ankle = w[:, :, [7, 8]].transpose(1, 2).reshape(b * 2, frames, 3)
    toe = w[:, :, [10, 11]].transpose(1, 2).reshape(b * 2, frames, 3)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.reshape(b, 2, frames, 3, 3)
    support_id = support_indices(st)
    support = points.gather(3, support_id[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    support_y = support[..., 1]
    lowest_y = points[..., 1].amin(-1)
    valid = (torch.arange(frames)[None, None] < lens[:, None, None]).expand(-1, 2, -1)
    prescribed_ground = st != 0
    realized = (lowest_y.abs() <= height_tol) & valid
    support_compliant = (support_y.abs() <= height_tol) & valid
    stick_edges = (classify_contact_transitions(st[..., :-1], st[..., 1:]) == STICK)
    valid_edges = valid[..., :-1] & valid[..., 1:]
    stick_edges &= valid_edges
    stick_frames = torch.zeros_like(valid)
    stick_frames[..., :-1] |= stick_edges
    stick_frames[..., 1:] |= stick_edges
    support_vel = torch.diff(support, dim=2)[..., [0, 2]] * FPS
    speed = support_vel.norm(dim=-1)
    realized_edges = realized[..., :-1] & realized[..., 1:]

    posterior_states = np.asarray(posterior_states, dtype=np.int64)
    gt_states = torch.as_tensor(posterior_states, dtype=torch.long)
    exact = (st == gt_states) & valid
    binary = ((st != 0) == (gt_states != 0)) & valid
    per_motion = []
    for i in range(b):
        v = valid[i]
        g = prescribed_ground[i] & v
        r = realized[i] & v
        support_g = support_compliant[i] & g
        tp = int((g & r).sum())
        ground_count = int(g.sum())
        real_count = int(r.sum())
        stick = stick_edges[i]
        stick_actual = stick & realized_edges[i]
        svals = speed[i][stick]
        actual_svals = speed[i][stick_actual]
        interval_disp = []
        compliant_disp = []
        for side in range(2):
            mask = stick[side].numpy().astype(bool)
            edges = np.diff(np.r_[False, mask, False].astype(np.int8))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)
            for start, end in zip(starts, ends):
                d = (support[i, side, end, [0, 2]] - support[i, side, start, [0, 2]]).norm().item()
                interval_disp.append(d)
                if bool(realized[i, side, start:end + 1].all()):
                    compliant_disp.append(d)
        per_motion.append({
            'prescribed_ground_fraction': _divide(ground_count, int(v.sum())),
            'geometric_contact_coverage': _divide(real_count, int(v.sum())),
            'prescribed_support_height_compliance': _divide(int(support_g.sum()), ground_count),
            'ground_state_precision': _divide(tp, real_count),
            'ground_state_recall': _divide(tp, ground_count),
            'airborne_contact_incompatible_fraction': _divide(int((r & ~g).sum()), int((~g & v).sum())),
            'grounded_contact_missing_fraction': _divide(int((g & ~r).sum()), ground_count),
            'sticking_transition_count': int(stick.sum()),
            'sticking_geometric_compliance': _divide(int((support_compliant[i] & stick_frames[i]).sum()),
                int((valid[i] & stick_frames[i]).sum())),
            'sticking_support_speed_m_s': float(svals.mean()) if svals.numel() else None,
            'sticking_speed_within_2sd': float((svals <= stick_speed_tol).float().mean()) if svals.numel() else None,
            'sticking_support_speed_conditioned_on_realized_contact_m_s': float(actual_svals.mean()) if actual_svals.numel() else None,
            'sticking_interval_net_displacement_m': float(np.mean(interval_disp)) if interval_disp else None,
            'contact_compliant_sticking_interval_net_displacement_m': float(np.mean(compliant_disp)) if compliant_disp else None,
            'posterior_state_exact_agreement': _divide(int(exact[i].sum()), int(v.sum())),
            'posterior_grounded_agreement': _divide(int(binary[i].sum()), int(v.sum())),
        })
    return per_motion


def summarize(rows):
    out = {}
    for key in METRICS:
        vals = np.asarray([r[key] for r in rows if r.get(key) is not None], dtype=np.float64)
        out[key] = dict(mean=float(vals.mean()) if len(vals) else None,
                        median=float(np.median(vals)) if len(vals) else None,
                        p05=float(np.quantile(vals, .05)) if len(vals) else None,
                        p95=float(np.quantile(vals, .95)) if len(vals) else None,
                        motions=int(len(vals)))
    return out


def paired_ci(a_rows, b_rows, step):
    out = {}
    for key in METRICS:
        pair = [(a.get(key), b.get(key)) for a, b in zip(a_rows, b_rows)
                if a.get(key) is not None and b.get(key) is not None]
        if not pair:
            continue
        delta = np.asarray([b - a for a, b in pair], dtype=np.float64)
        rng = np.random.default_rng(7321 + step)
        bootstrap = delta[rng.integers(0, len(delta), (20000, len(delta)))].mean(1)
        out[key] = dict(n=len(delta), difference_B_minus_A=float(delta.mean()),
                        ci_low=float(np.quantile(bootstrap, .025)),
                        ci_high=float(np.quantile(bootstrap, .975)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--step', type=int, required=True)
    p.add_argument('--panel-a', type=Path, required=True)
    p.add_argument('--panel-b', type=Path, required=True)
    p.add_argument('--posterior', type=Path, default=Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    device = torch.device(a.device)
    post = ContactModel()
    post.load_state_dict(torch.load(a.posterior, map_location='cpu', weights_only=True)['state_dict'], strict=True)
    post.to(device).eval()
    scales = post.observation_likelihood.scales()
    height_sd = float(scales['contact_height_sd'].detach().cpu())
    speed_sd = float(scales['stick_speed_sd'].detach().cpu())

    panels = {}
    arrays = {}
    for name, path in (('A_reconstruction', a.panel_a), ('B_physics', a.panel_b)):
        with np.load(path, allow_pickle=False) as z:
            arrays[name] = {k: z[k].copy() for k in z.files}
        for key in ('world', 'gt_world', 'states', 'geometry', 'lengths', 'text_features', 'captions'):
            if key not in arrays[name]:
                raise RuntimeError(f'{path} missing {key}')
    A, B = arrays['A_reconstruction'], arrays['B_physics']
    for key in ('gt_world', 'states', 'geometry', 'lengths', 'text_features', 'captions'):
        if not np.array_equal(A[key], B[key]):
            raise RuntimeError(f'matched fixed-panel conditioning mismatch: {key}')

    for mult in (1.0, 2.0):
        tol = height_sd * mult
        for name, panel in arrays.items():
            inferred = posterior_map(post, panel['world'], panel['geometry'], panel['lengths'], panel['text_features'], device)
            rows = motion_metrics(panel['world'], panel['states'], panel['geometry'], panel['lengths'],
                                  inferred, tol, 2 * speed_sd)
            panels[f'{name}_height_tol_{mult:g}sd'] = rows
            panels[f'{name}_posterior_state_map_height_tol_{mult:g}sd'] = motion_metrics(
                panel['world'], inferred, panel['geometry'], panel['lengths'], inferred, tol, 2 * speed_sd)
        gt_map = posterior_map(post, A['gt_world'], A['geometry'], A['lengths'], A['text_features'], device)
        panels[f'ground_truth_posterior_labels_height_tol_{mult:g}sd'] = motion_metrics(
            A['gt_world'], gt_map, A['geometry'], A['lengths'], gt_map, tol, 2 * speed_sd)

    result = dict(step=a.step, panel='same 256 length-stratified test motions as generation-quality evaluation',
        height_tolerance_source='contact posterior ObservationLikelihood contact_height_sd; report both 1 SD and 2 SD',
        stick_speed_tolerance_source='contact posterior ObservationLikelihood stick_speed_sd; compliance uses 2 SD',
        inferred_label_source='exact contact-posterior frame marginals; per-frame MAP state',
        state_vs_geometry='prescribed-state geometric compliance is measured independently from posterior label agreement',
        contact_height_sd_m=height_sd, sticking_speed_sd_m_s=speed_sd,
        absolute={name:summarize(rows) for name, rows in panels.items()},
        paired_B_minus_A={f'height_tol_{mult:g}sd':paired_ci(
            panels[f'A_reconstruction_height_tol_{mult:g}sd'],
            panels[f'B_physics_height_tol_{mult:g}sd'],a.step) for mult in (1.0,2.0)},
        per_motion={name:rows for name,rows in panels.items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    csv_path = a.out.with_suffix('.csv')
    with csv_path.open('w', newline='') as f:
        fields=['panel','motion_index','caption',*METRICS]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for name,rows in panels.items():
            source=A if name.startswith('A_reconstruction') or name.startswith('ground_truth') else B
            for i,row in enumerate(rows): w.writerow(dict(panel=name,motion_index=i,caption=source['captions'][i],**row))
    print(json.dumps({'step':a.step,'out':str(a.out),'height_sd_m':height_sd,'speed_sd_m_s':speed_sd,
                      'motions':len(A['lengths'])},indent=2))


if __name__ == '__main__':
    main()
