"""Matched generated-motion contact-plan interventions on a historical 32-motion panel."""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.append('/disk3/anaconda3/envs/yoon_sd/lib/python3.10/site-packages')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/mature-human-rewrite-continuation'))
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import foot_measurements, support_indices, classify_contact_transitions, STICK, SLIDE
from utils.motion_process import recover_from_ric
from raw_ema_contact_sensitivity import intervention_states
import evaluate_contact_conditioning as audit

INDICES = [0, 2, 3, 5, 9, 10, 29, 42, 48, 63, 67, 72, 91, 96, 121, 128,
           131, 134, 140, 155, 157, 182, 183, 202, 216, 244, 250, 251, 252, 253, 254, 255]
SEEDS = (2026121501, 2026121502)
PLANS = ('posterior', 'shift_plus_one_token', 'left_right_swap', 'stick_slide_swap')


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def padded_world(pred_latents, ae, mean, std):
    pred = ae.decode(pred_latents).detach().cpu().numpy().astype(np.float32)
    ric = pred * std[None, None] + mean[None, None]
    world = recover_from_ric(torch.as_tensor(ric, dtype=torch.float32), 22).numpy()
    if world.shape[1] < 196:
        world = np.pad(world, ((0, 0), (0, 196-world.shape[1]), (0, 0), (0, 0)), mode='edge')
    return world[:, :196]


def foot_state_speeds(world, states, geometry, lengths):
    w = torch.as_tensor(world, dtype=torch.float32)
    st = torch.as_tensor(states, dtype=torch.long)
    geom = torch.as_tensor(geometry, dtype=torch.float32).reshape(len(world)*2, 6)
    ankle = w[:, :, [7, 8]].transpose(1, 2).reshape(len(world)*2, 196, 3)
    toe = w[:, :, [10, 11]].transpose(1, 2).reshape(len(world)*2, 196, 3)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.reshape(len(world), 2, 196, 3, 3)
    idx = support_indices(st)
    support = points.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    speed = torch.diff(support[..., [0, 2]], dim=2).norm(dim=-1) * 20.0
    edge_class = classify_contact_transitions(st[..., :-1], st[..., 1:])
    rows = []
    for i, length in enumerate(lengths):
        nedge = int(length)-1
        row = {}
        for side, side_name in enumerate(('left', 'right')):
            valid = edge_class[i, side, :nedge]
            for label, category in (('stick', STICK), ('slide', SLIDE)):
                mask = valid == category
                row[f'{side_name}_{label}_support_speed_m_s'] = (
                    float(speed[i, side, :nedge][mask].mean()) if mask.any() else None)
        rows.append(row)
    return rows, speed, edge_class


def bootstrap(values, seed):
    d = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if not len(d):
        return {'n': 0, 'mean': None, 'ci95': [None, None]}
    boot = d[np.random.default_rng(seed).integers(0, len(d), (20000, len(d)))].mean(1)
    return {'n': int(len(d)), 'mean': float(d.mean()),
            'ci95': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def audit_saved_interventions(panel_dir, motion_path, out_json):
    """Reclassify saved posterior/swap motions using exact edge transitions."""
    panel_dir = Path(panel_dir)
    panel_path = panel_dir / 'panel_A2_2000.npz'
    plans_path = panel_dir / 'posterior_plans_2000.npz'
    with np.load(panel_path, allow_pickle=False) as z:
        panel = {k: z[k].copy() for k in z.files}
    with np.load(plans_path, allow_pickle=False) as z:
        all_states, all_geometry = z['states'], z['geometry']
    with np.load(motion_path, allow_pickle=False) as z:
        saved = {k: z[k].copy() for k in z.files}
    indices = saved['indices'].astype(int)
    if not np.array_equal(indices, np.asarray(INDICES)):
        raise RuntimeError('saved controlled panel indices differ from the experiment definition')
    states = all_states[indices]
    geometry = all_geometry[indices]
    lengths = saved['lengths'].astype(int)
    if not np.array_equal(lengths, panel['lengths'][indices]):
        raise RuntimeError('saved controlled panel lengths differ from A2 panel')
    if not np.array_equal(states, panel['states'][indices]) or not np.array_equal(geometry, panel['geometry'][indices]):
        raise RuntimeError('posterior plan states/geometry do not match the saved A2 panel')
    swapped = intervention_states(torch.as_tensor(states), torch.as_tensor(lengths))['stick_slide_swap'].numpy()

    # Both sides of the pair must match the requested transition. This excludes
    # mixed same-region stick/slide edges, which the general classifier labels SLIDE.
    st = torch.as_tensor(states, dtype=torch.long)
    sw = torch.as_tensor(swapped, dtype=torch.long)
    before = classify_contact_transitions(st[..., :-1], st[..., 1:]).numpy()
    after = classify_contact_transitions(sw[..., :-1], sw[..., 1:]).numpy()
    masks = {
        'slide_to_stick': (before == SLIDE) & (after == STICK),
        'stick_to_slide': (before == STICK) & (after == SLIDE),
    }
    source_rows = []
    for arm in ('A', 'B'):
        for weight in ('raw', 'ema'):
            for seed in SEEDS:
                base_key = f'{arm}_{weight}_{seed}_posterior'
                swapped_key = f'{arm}_{weight}_{seed}_stick_slide_swap'
                base = saved[base_key]
                intervention = saved[swapped_key]
                _, base_speed, _ = foot_state_speeds(base, states, geometry, lengths)
                _, changed_speed, _ = foot_state_speeds(intervention, swapped, geometry, lengths)
                for transition, mask in masks.items():
                    for i, panel_index in enumerate(indices):
                        selected = mask[i]
                        nedge = int(selected.sum())
                        if not nedge:
                            continue
                        a = float(base_speed[i][selected].mean())
                        b = float(changed_speed[i][selected].mean())
                        source_rows.append({
                            'panel_index': int(panel_index), 'arm': arm, 'weights': weight,
                            'seed': int(seed), 'transition': transition,
                            'eligible_edges': nedge, 'original_support_speed_m_s': a,
                            'intervened_support_speed_m_s': b, 'paired_difference_m_s': b-a,
                        })

    summary_rows = []
    for arm in ('A', 'B'):
        for weight in ('raw', 'ema'):
            for transition in masks:
                group = [r for r in source_rows if r['arm'] == arm and r['weights'] == weight and r['transition'] == transition]
                per_source = {}
                for row in group:
                    per_source.setdefault(row['panel_index'], []).append(row)
                a_vals, b_vals, deltas = [], [], []
                edges_by_source = []
                for rows in per_source.values():
                    a_vals.append(float(np.mean([r['original_support_speed_m_s'] for r in rows])))
                    b_vals.append(float(np.mean([r['intervened_support_speed_m_s'] for r in rows])))
                    deltas.append(float(np.mean([r['paired_difference_m_s'] for r in rows])))
                    edges_by_source.append(int(sum(r['eligible_edges'] for r in rows) / len(SEEDS)))
                delta_bootstrap = bootstrap(deltas, 73000 + len(summary_rows))
                summary_rows.append({
                    'arm': arm, 'weights': weight, 'transition': transition,
                    'eligible_sources': len(per_source),
                    'eligible_edges_unique': int(sum(edges_by_source)),
                    'evaluated_edges_including_seeds': int(sum(int(r['eligible_edges']) for r in group)),
                    'original_support_speed_m_s': float(np.mean(a_vals)) if a_vals else None,
                    'intervened_support_speed_m_s': float(np.mean(b_vals)) if b_vals else None,
                    'paired_difference_m_s': delta_bootstrap['mean'],
                    'bootstrap_sources': delta_bootstrap['n'],
                    'ci95_low_m_s': delta_bootstrap['ci95'][0],
                    'ci95_high_m_s': delta_bootstrap['ci95'][1],
                })
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    result = {
        'source_panel': str(panel_path), 'source_plan': str(plans_path),
        'motion_arrays': str(motion_path), 'panel_indices': INDICES,
        'seeds': list(SEEDS), 'transition_rule': 'before/after edge classifications must both match exact requested class',
        'summary': summary_rows, 'per_source': source_rows,
    }
    out_json.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    with out_json.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader(); writer.writerows(summary_rows)
    with out_json.with_name(out_json.stem + '_per_source.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(source_rows[0].keys()))
        writer.writeheader(); writer.writerows(source_rows)
    return result


def choose_local_episodes(states, lengths, min_frames=4, max_frames=20):
    """Choose one persistent episode per motion, preferring sliding when present.

    If a source has any same-state sliding run of at least min_frames, choose
    its longest one; otherwise choose its longest sticking run. Keep a centered
    max_frames segment so the intervention remains temporally localized. Ties
    prefer the left foot and then the earliest interval.
    """
    selections = []
    changed = states.copy()
    for i, length in enumerate(lengths):
        candidates = {STICK: [], SLIDE: []}
        n = int(length)
        for side in range(2):
            row = states[i, side, :n]
            start = 0
            for end in range(1, n + 1):
                if end == n or row[end] != row[start]:
                    state = int(row[start]); frames = end - start
                    if state in (1, 2, 3, 4, 5, 6) and frames >= min_frames:
                        mode = STICK if state % 2 else SLIDE
                        candidates[mode].append((frames, -side, -start, side, start, end, state))
                    start = end
        eligible = candidates[SLIDE] if candidates[SLIDE] else candidates[STICK]
        if not eligible:
            continue
        run_frames, _, _, side, run_start, run_end, state = max(eligible)
        frames = min(run_frames, max_frames)
        start = run_start + (run_frames - frames) // 2
        end = start + frames
        after = state - 1 if state % 2 == 0 else state + 1
        changed[i, side, start:end] = after
        selections.append({
            'local_row': i, 'original_plan_index': int(INDICES[i]), 'side': side,
            'start_frame': start, 'end_frame_exclusive': end, 'frames': frames,
            'source_run_start': run_start, 'source_run_end_exclusive': run_end,
            'source_run_frames': run_frames,
            'original_state': state, 'intervened_state': after,
            'direction': 'slide_to_stick' if state % 2 == 0 else 'stick_to_slide',
            'region': ('flat', 'forefoot', 'toe_tip')[(state - 1) // 2],
        })
    return changed, selections


def localized_motion_metrics(world, states, geometry, lengths, episodes, location):
    """Existing foot geometry with unfiltered prescribed temporal masks."""
    w = np.asarray(world, dtype=np.float32)
    st = np.asarray(states, dtype=np.int64)
    geom = torch.as_tensor(geometry, dtype=torch.float32).reshape(len(w) * 2, 6)
    wt = torch.as_tensor(w, dtype=torch.float32)
    ankle = wt[:, :, [7, 8]].transpose(1, 2).reshape(len(w) * 2, 196, 3)
    toe = wt[:, :, [10, 11]].transpose(1, 2).reshape(len(w) * 2, 196, 3)
    points, _, _ = foot_measurements(ankle, toe, geom)
    points = points.reshape(len(w), 2, 196, 3, 3)
    idx = support_indices(torch.as_tensor(st, dtype=torch.long))
    support = points.gather(3, idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3).numpy()
    ankles = w[:, :, [7, 8], :]
    toes = w[:, :, [10, 11], :]
    out = []
    for i, n_value in enumerate(lengths):
        episode = episodes[i]
        n = int(n_value); start = int(episode['start_frame']); end = int(episode['end_frame_exclusive'])
        if location == 'target_interior':
            use_side = int(episode['side']); edge_mask = np.zeros(max(n - 1, 0), dtype=bool)
            edge_mask[start:max(start, end - 1)] = True
        elif location == 'target_boundary':
            use_side = int(episode['side']); edge_mask = np.zeros(max(n - 1, 0), dtype=bool)
            if start > 0: edge_mask[start - 1] = True
            if end < n: edge_mask[end - 1] = True
        elif location == 'target_outside':
            use_side = int(episode['side']); edge_mask = np.ones(max(n - 1, 0), dtype=bool)
            edge_mask[start:max(start, end - 1)] = False
            if start > 0: edge_mask[start - 1] = False
            if end < n: edge_mask[end - 1] = False
        elif location == 'opposite_interior':
            use_side = 1 - int(episode['side']); edge_mask = np.zeros(max(n - 1, 0), dtype=bool)
            edge_mask[start:max(start, end - 1)] = True
        elif location == 'root_interior':
            use_side = -1; edge_mask = np.zeros(max(n - 1, 0), dtype=bool)
            edge_mask[start:max(start, end - 1)] = True
        elif location == 'root_boundary':
            use_side = -1; edge_mask = np.zeros(max(n - 1, 0), dtype=bool)
            if start > 0: edge_mask[start - 1] = True
            if end < n: edge_mask[end - 1] = True
        elif location == 'root_outside':
            use_side = -1; edge_mask = np.ones(max(n - 1, 0), dtype=bool)
            edge_mask[start:max(start, end - 1)] = False
            if start > 0: edge_mask[start - 1] = False
            if end < n: edge_mask[end - 1] = False
        else:
            raise ValueError(location)
        selected_edges = np.flatnonzero(edge_mask)
        metric = {k: None for k in ('support_horizontal_speed_m_s', 'ankle_speed_m_s', 'toe_speed_m_s',
                                    'support_height_m', 'net_support_displacement_m', 'root_speed_m_s',
                                    'root_travel_m', 'edge_count', 'interval_count')}
        metric['edge_count'] = int(len(selected_edges))
        if len(selected_edges):
            if use_side >= 0:
                sv = np.diff(support[i, use_side, :n], axis=0)
                ah = np.diff(ankles[i, :n, use_side], axis=0)
                th = np.diff(toes[i, :n, use_side], axis=0)
                metric['support_horizontal_speed_m_s'] = float(np.linalg.norm(sv[selected_edges][:, [0, 2]], axis=-1).mean() * 20.0)
                metric['ankle_speed_m_s'] = float(np.linalg.norm(ah[selected_edges], axis=-1).mean() * 20.0)
                metric['toe_speed_m_s'] = float(np.linalg.norm(th[selected_edges], axis=-1).mean() * 20.0)
                metric['support_height_m'] = float(((support[i, use_side, :n-1, 1] + support[i, use_side, 1:n, 1]) / 2)[selected_edges].mean())
                changes = np.diff(np.r_[False, edge_mask, False].astype(np.int8))
                intervals = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
                displacements = [np.linalg.norm((support[i, use_side, b] - support[i, use_side, a])[[0, 2]]) for a, b in intervals]
                metric['interval_count'] = len(intervals)
                metric['net_support_displacement_m'] = float(np.mean(displacements)) if displacements else None
            else:
                root = w[i, :n, 0][:, [0, 2]]
                rv = np.diff(root, axis=0)[selected_edges] * 20.0
                metric['root_speed_m_s'] = float(np.linalg.norm(rv, axis=-1).mean())
                metric['root_travel_m'] = float(np.linalg.norm(rv, axis=-1).sum() / 20.0)
                metric['interval_count'] = int(np.sum(np.diff(np.r_[False, edge_mask, False].astype(np.int8)) == 1))
        out.append(metric)
    return out


def run_localized_current(a):
    os.chdir('/home/sogang/jaehoon/MARDM')
    device = torch.device(a.device); torch.cuda.set_device(device); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    panel_path = a.panel_dir / 'panel_A2_2000.npz'
    posterior_path = a.panel_dir / 'posterior_plans_2000.npz'
    with np.load(panel_path, allow_pickle=False) as z:
        panel = {k: z[k].copy() for k in z.files}
    with np.load(posterior_path, allow_pickle=False) as z:
        states_all, geometry_all = z['states'], z['geometry']
    idx = np.asarray(INDICES, dtype=int)
    captions = panel['captions'][idx].tolist()
    lengths = panel['lengths'][idx].astype(np.int64)
    original_states = states_all[idx].astype(np.int64)
    geometry = geometry_all[idx].astype(np.float32)
    if not np.array_equal(panel['states'][idx], original_states):
        raise RuntimeError('saved posterior plans differ from the selected A2 evaluation panel')
    if not np.array_equal(panel['geometry'][idx], geometry):
        raise RuntimeError('saved posterior geometry differs from the selected A2 evaluation panel')
    localized_states, episodes = choose_local_episodes(original_states, lengths)
    if len(episodes) != len(idx):
        raise RuntimeError(f'localized intervention has only {len(episodes)}/{len(idx)} eligible sources')

    normalizer = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')
    train_mean = np.load(normalizer / 'Mean.npy').astype(np.float32)
    train_std = np.load(normalizer / 'Std.npy').astype(np.float32)
    ae_path = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(str(ae_path), map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True); ae.to(device).eval()
    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text',
        temporal_stride=ae.temporal_stride, contact_model=ContactModel()).to(device).eval()
    generated = {}
    records = []
    checkpoint_hashes = {}
    locs = ('target_interior', 'target_boundary', 'target_outside', 'opposite_interior',
            'root_interior', 'root_boundary', 'root_outside')
    original_tensor = torch.as_tensor(original_states, device=device, dtype=torch.long)
    localized_tensor = torch.as_tensor(localized_states, device=device, dtype=torch.long)
    geometry_tensor = torch.as_tensor(geometry, device=device, dtype=torch.float32)
    m_lens = torch.as_tensor(lengths // 4, device=device, dtype=torch.long)
    for arm in ('A', 'B'):
        if (a.root / 'A_reconstruction').exists():
            subdir = 'A_reconstruction' if arm == 'A' else 'B_physics'
        else:
            subdir = 'reconstruction' if arm == 'A' else 'physics_c_0.0003890523122530724'
        checkpoint = a.root / subdir / 'step_2000.pt'
        checkpoint_hashes[arm] = sha256(checkpoint)
        ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False, mmap=True)
        for weight_name, state_key in (('raw', 'mardm'), ('ema', 'ema_mardm')):
            missing, unexpected = model.load_state_dict(ck[state_key], strict=False)
            if unexpected or any(not k.startswith('clip_model.') for k in missing):
                raise RuntimeError(f'checkpoint mismatch: {missing}, {unexpected}')
            model.eval()
            for seed in SEEDS:
                for condition, cond_states in (('original', original_tensor), ('localized', localized_tensor)):
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    with torch.no_grad():
                        pred_latents = model.generate(captions, m_lens, 18, 1.0,
                            geometry=geometry_tensor, contact_states=cond_states, temperature=1.0)
                        world = padded_world(pred_latents, ae, train_mean, train_std)
                    generated[(arm, weight_name, seed, condition)] = world
                    cond_np = original_states if condition == 'original' else localized_states
                    for loc in locs:
                        metrics = localized_motion_metrics(world, cond_np, geometry, lengths, episodes, loc)
                        # The helper evaluates all source rows; retain only their selected episode metadata.
                        for i, (episode, metric) in enumerate(zip(episodes, metrics)):
                            records.append({
                                'panel_index': int(idx[i]), 'caption': captions[i], 'length': int(lengths[i]),
                                'arm': arm, 'weights': weight_name, 'seed': int(seed),
                                'direction': episode['direction'], 'region': episode['region'],
                                'target_foot': ('left', 'right')[episode['side']],
                                'start_frame': episode['start_frame'], 'end_frame_exclusive': episode['end_frame_exclusive'],
                                'episode_frames': episode['frames'], 'location': loc, 'condition': condition,
                                **metric,
                            })
        del ck

    # Pair original/localized metrics, aggregate seeds within source, then bootstrap sources.
    record_index = {}
    for row in records:
        record_index[(row['arm'], row['weights'], row['seed'], row['panel_index'], row['location'], row['condition'])] = row
    paired_rows = []
    metric_names = ('support_horizontal_speed_m_s', 'ankle_speed_m_s', 'toe_speed_m_s',
                    'support_height_m', 'net_support_displacement_m', 'root_speed_m_s', 'root_travel_m')
    for arm in ('A', 'B'):
        for weight in ('raw', 'ema'):
            for seed in SEEDS:
                for i, episode in enumerate(episodes):
                    panel_index = int(idx[i])
                    for location in locs:
                        original = record_index[(arm, weight, seed, panel_index, location, 'original')]
                        changed = record_index[(arm, weight, seed, panel_index, location, 'localized')]
                        row = {k: original[k] for k in ('panel_index', 'caption', 'arm', 'weights', 'seed', 'direction',
                                                        'region', 'target_foot', 'start_frame', 'end_frame_exclusive',
                                                        'episode_frames', 'location', 'edge_count', 'interval_count')}
                        for metric in metric_names:
                            a_value, b_value = original.get(metric), changed.get(metric)
                            row['original_' + metric] = a_value
                            row['localized_' + metric] = b_value
                            row['delta_' + metric] = (float(b_value) - float(a_value)
                                if a_value is not None and b_value is not None else None)
                        paired_rows.append(row)

    summaries = []
    source_deltas = {}
    for arm in ('A', 'B'):
        for weight in ('raw', 'ema'):
            for direction in ('stick_to_slide', 'slide_to_stick'):
                for location in locs:
                    group = [r for r in paired_rows if r['arm'] == arm and r['weights'] == weight
                             and r['direction'] == direction and r['location'] == location]
                    for metric in metric_names:
                        by_source = {}
                        for row in group:
                            by_source.setdefault(row['panel_index'], []).append(row)
                        source_values = []
                        for source, source_rows in by_source.items():
                            def mean_key(key):
                                values = [r[key] for r in source_rows if r.get(key) is not None]
                                return float(np.mean(values)) if values else None
                            source_values.append((source, mean_key('original_' + metric),
                                                  mean_key('localized_' + metric), mean_key('delta_' + metric),
                                                  max((int(r['edge_count']) for r in source_rows), default=0)))
                        valid_delta = [x[3] for x in source_values if x[3] is not None]
                        boot = bootstrap(valid_delta, 74000 + len(summaries))
                        edges = sum(x[4] for x in source_values)
                        summaries.append({
                            'arm': arm, 'weights': weight, 'direction': direction, 'location': location, 'metric': metric,
                            'eligible_sources': len(source_values), 'eligible_edges_unique': edges,
                            'evaluated_edges_including_seeds': edges * len(SEEDS),
                            'original_mean': float(np.mean([x[1] for x in source_values if x[1] is not None])) if any(x[1] is not None for x in source_values) else None,
                            'localized_mean': float(np.mean([x[2] for x in source_values if x[2] is not None])) if any(x[2] is not None for x in source_values) else None,
                            'paired_delta_mean': boot['mean'], 'bootstrap_sources': boot['n'],
                            'ci95_low': boot['ci95'][0], 'ci95_high': boot['ci95'][1],
                        })
                        source_deltas[(arm, weight, direction, location, metric)] = {x[0]: x[3] for x in source_values}
    contrasts = []
    for weight in ('raw', 'ema'):
        for direction in ('stick_to_slide', 'slide_to_stick'):
            for location in locs:
                for metric in metric_names:
                    av = source_deltas.get(('A', weight, direction, location, metric), {})
                    bv = source_deltas.get(('B', weight, direction, location, metric), {})
                    common = [s for s in av.keys() & bv.keys() if av[s] is not None and bv[s] is not None]
                    d = [bv[s] - av[s] for s in common]
                    boot = bootstrap(d, 75000 + len(contrasts))
                    contrasts.append({'weights': weight, 'direction': direction, 'location': location, 'metric': metric,
                                      'paired_sources': boot['n'], 'B_minus_A_response': boot['mean'],
                                      'ci95_low': boot['ci95'][0], 'ci95_high': boot['ci95'][1]})

    a.motion_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.motion_out, indices=idx, captions=np.asarray(captions, dtype='U'), lengths=lengths,
        geometry=geometry, gt_world=panel['gt_world'][idx],
        original_states=original_states, localized_states=localized_states,
        episode_metadata=np.asarray(json.dumps(episodes), dtype='U'),
        **{f'{arm}_{weight}_{seed}_{condition}': arr for (arm, weight, seed, condition), arr in generated.items()})
    out = {'step': 2000, 'source_panel': str(panel_path), 'source_panel_sha256': sha256(panel_path),
           'posterior_plan_sha256': sha256(posterior_path), 'ae_sha256': sha256(ae_path),
           'checkpoint_sha256': checkpoint_hashes, 'indices': INDICES, 'seeds': list(SEEDS),
           'motion_arrays_sha256': sha256(a.motion_out),
           'selection': 'one centered segment (at most 20 frames) from the longest persistent run per source; prefer sliding run if any >=4 frames, otherwise sticking; ties left then earliest',
           'episode_metadata': episodes, 'device': str(device), 'conditions': ['original', 'localized'],
           'cfg': 1.0, 'mar_iterations': 18, 'ddpm_steps': 50, 'temperature': 1.0,
           'summaries': summaries, 'B_minus_A_response': contrasts, 'per_motion': paired_rows,
           'motion_arrays': str(a.motion_out)}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n')
    with a.out_json.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys())); writer.writeheader(); writer.writerows(summaries)
    with a.out_json.with_name(a.out_json.stem + '_per_motion.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys())); writer.writeheader(); writer.writerows(paired_rows)
    with a.out_json.with_name(a.out_json.stem + '_response_contrast.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0].keys())); writer.writeheader(); writer.writerows(contrasts)
    print(json.dumps({'eligible_sources': len(episodes), 'episode_directions': {
        'stick_to_slide': sum(e['direction'] == 'stick_to_slide' for e in episodes),
        'slide_to_stick': sum(e['direction'] == 'slide_to_stick' for e in episodes)},
        'arrays': str(a.motion_out), 'results': str(a.out_json)}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path)
    p.add_argument('--panel-dir', type=Path, required=True)
    p.add_argument('--out-json', type=Path, required=True)
    p.add_argument('--motion-out', type=Path)
    p.add_argument('--audit-existing', type=Path,
                   help='offline audit of an existing controlled_contact_generation_32.npz; does not generate motions')
    p.add_argument('--localized-current', action='store_true',
                   help='run matched localized interventions on current update-2000 A/B raw and EMA checkpoints')
    p.add_argument('--device', default='cuda:1')
    a = p.parse_args()
    if a.audit_existing is not None:
        result = audit_saved_interventions(a.panel_dir, a.audit_existing, a.out_json)
        print(json.dumps(result['summary'], indent=2))
        return
    if a.localized_current:
        if a.root is None or a.motion_out is None:
            p.error('--root and --motion-out are required with --localized-current')
        run_localized_current(a)
        return
    if a.root is None or a.motion_out is None:
        p.error('--root and --motion-out are required unless --audit-existing is used')
    os.chdir('/home/sogang/jaehoon/MARDM')
    device = torch.device(a.device); torch.cuda.set_device(device); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    panel_path = a.panel_dir / 'panel_A2_2000.npz'
    posterior_path = a.panel_dir / 'posterior_plans_2000.npz'
    with np.load(panel_path, allow_pickle=False) as z:
        panel = {k: z[k].copy() for k in z.files}
    with np.load(posterior_path, allow_pickle=False) as z:
        states_all = z['states']; geometry_all = z['geometry']
    idx = np.asarray(INDICES, dtype=int)
    captions = panel['captions'][idx].tolist()
    lengths = panel['lengths'][idx].astype(np.int64)
    geometry = torch.as_tensor(geometry_all[idx], device=device, dtype=torch.float32)
    original_states = torch.as_tensor(states_all[idx], device=device, dtype=torch.long)
    variants = intervention_states(original_states, torch.as_tensor(lengths, device=device))
    if not np.array_equal(panel['states'][idx], states_all[idx]):
        raise RuntimeError('saved posterior plans differ from the selected A2 evaluation panel')
    if not np.array_equal(panel['geometry'][idx], geometry_all[idx]):
        raise RuntimeError('saved posterior geometry differs from the selected A2 evaluation panel')
    ema_audit = json.loads((ROOT / 'research/mature-human-rewrite-continuation/results/prior_posterior_contact_step_2000.json').read_text())
    height_tol = 2 * float(ema_audit['contact_height_sd_m'])

    normalizer = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')
    train_mean = np.load(normalizer / 'Mean.npy').astype(np.float32)
    train_std = np.load(normalizer / 'Std.npy').astype(np.float32)
    ae_path = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(str(ae_path), map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True); ae.to(device).eval()
    model = MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width, cond_mode='text',
        temporal_stride=ae.temporal_stride, contact_model=ContactModel()).to(device).eval()
    generated = {}
    records = []
    ckpt_hashes = {}
    for arm in ('A', 'B'):
        subdir = 'reconstruction' if arm == 'A' else 'physics_c_0.0003890523122530724'
        checkpoint = a.root / subdir / 'step_2000.pt'
        ckpt_hashes[arm] = sha256(checkpoint)
        ck = torch.load(str(checkpoint), map_location='cpu', weights_only=False, mmap=True)
        for weight_name, state_key in (('raw', 'mardm'), ('ema', 'ema_mardm')):
            missing, unexpected = model.load_state_dict(ck[state_key], strict=False)
            if unexpected or any(not k.startswith('clip_model.') for k in missing):
                raise RuntimeError(f'checkpoint mismatch: {missing}, {unexpected}')
            model.eval()
            for seed in SEEDS:
                for plan in PLANS:
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                    m_lens = torch.as_tensor(lengths // 4, device=device, dtype=torch.long)
                    cond_states = variants[plan]
                    with torch.no_grad():
                        pred_latents = model.generate(captions, m_lens, 18, 1.0,
                            geometry=geometry, contact_states=cond_states, temperature=1.0)
                        world = padded_world(pred_latents, ae, train_mean, train_std)
                    generated[(arm, weight_name, seed, plan)] = world
                    raw_panel = {'world': world, 'gt_world': panel['gt_world'][idx], 'states': cond_states.cpu().numpy(),
                                 'geometry': geometry.cpu().numpy(), 'lengths': lengths}
                    indep = audit.independent_metrics(world, raw_panel['geometry'], lengths, height_tol)
                    plan_metrics = audit.extra_plan_metrics(world, raw_panel['states'], raw_panel['geometry'], lengths)
                    foot_rows, _, _ = foot_state_speeds(world, raw_panel['states'], raw_panel['geometry'], lengths)
                    for i in range(len(idx)):
                        records.append({'panel_index': int(idx[i]), 'caption': captions[i], 'length': int(lengths[i]),
                            'arm': arm, 'weights': weight_name, 'seed': seed, 'plan': plan,
                            **indep[i], **plan_metrics[i], **foot_rows[i]})
        del ck
    # Local SLIDE->STICK test on the same original-SLIDE edges, preserving support region.
    local = []
    for arm in ('A', 'B'):
        for weight_name in ('raw', 'ema'):
            for seed in SEEDS:
                base = generated[(arm, weight_name, seed, 'posterior')]
                swapped = generated[(arm, weight_name, seed, 'stick_slide_swap')]
                _, base_speed, base_class = foot_state_speeds(base, variants['posterior'].cpu().numpy(),
                                                               geometry.cpu().numpy(), lengths)
                _, swap_speed, swap_class = foot_state_speeds(swapped, variants['stick_slide_swap'].cpu().numpy(),
                                                               geometry.cpu().numpy(), lengths)
                for i in range(len(idx)):
                    for side in range(2):
                        nedge = int(lengths[i])-1
                        before = base_class[i, side, :nedge]
                        after = swap_class[i, side, :nedge]
                        slide_to_stick = (before == SLIDE) & (after == STICK)
                        stick_to_slide = (before == STICK) & (after == SLIDE)
                        for source, mask in (('slide_to_stick', slide_to_stick),
                                             ('stick_to_slide', stick_to_slide)):
                            if mask.any():
                                local.append({'panel_index': int(idx[i]), 'arm': arm, 'weights': weight_name,
                                    'seed': seed, 'side': ('left', 'right')[side], 'affected_edges': source,
                                    'original_plan_support_speed_m_s': float(base_speed[i, side, :nedge][mask].mean()),
                                    'swapped_plan_support_speed_m_s': float(swap_speed[i, side, :nedge][mask].mean()),
                                    'swapped_minus_original_m_s': float((swap_speed[i, side, :nedge][mask] - base_speed[i, side, :nedge][mask]).mean())})
    local_by = {}
    for arm in ('A', 'B'):
        for weight_name in ('raw', 'ema'):
            for source in ('original_slide_now_stick', 'original_stick_now_slide'):
                subset = [x for x in local if x['arm']==arm and x['weights']==weight_name and x['affected_edges']==source]
                per_source = {}
                for row in subset:
                    per_source.setdefault(row['panel_index'], []).append(row['swapped_minus_original_m_s'])
                local_by[f'{arm}_{weight_name}_{source}'] = bootstrap([float(np.mean(v)) for v in per_source.values()], 62000+len(local_by))
    summary = {}
    for arm in ('A','B'):
        for weight_name in ('raw','ema'):
            for plan in PLANS:
                subset = [x for x in records if x['arm']==arm and x['weights']==weight_name and x['plan']==plan]
                per_source = {}
                for row in subset:
                    per_source.setdefault(row['panel_index'], []).append(row)
                summary[f'{arm}_{weight_name}_{plan}'] = {k: bootstrap([float(np.mean([r[k] for r in v if r.get(k) is not None]))
                                                                        if any(r.get(k) is not None for r in v) else None
                                                                        for v in per_source.values()], 63000+len(summary))
                    for k in ('near_ground_support_speed_m_s','near_ground_low_frequency_speed_m_s',
                              'near_ground_high_frequency_jitter_rms_m_s',
                              'prescribed_stick_interval_mean_net_displacement_m','prescribed_stick_interval_mean_path_length_m',
                              'root_travel_m','sustained_root_speed_m_s',
                              'root_relative_joint_speed_m_s','root_relative_joint_rom_m','airborne_foot_speed_m_s',
                              'airborne_clearance_m','ground_penetration_mean_m','ground_contact_coverage',
                              'left_stick_support_speed_m_s','right_stick_support_speed_m_s',
                              'left_slide_support_speed_m_s','right_slide_support_speed_m_s')}
    a.motion_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.motion_out, indices=idx, captions=np.asarray(captions, dtype='U'), lengths=lengths,
        **{f'{arm}_{weight}_{seed}_{plan}': arr for (arm,weight,seed,plan),arr in generated.items()})
    result = {'step': 2000, 'source_panel': str(panel_path), 'source_panel_sha256': sha256(panel_path),
        'posterior_plan_sha256': sha256(posterior_path), 'ae_sha256': sha256(ae_path), 'checkpoint_sha256': ckpt_hashes,
        'panel_indices': INDICES, 'seeds': list(SEEDS), 'plans': list(PLANS), 'cfg': 1.0, 'mar_iterations': 18,
        'ddpm_steps': 50, 'temperature': 1.0, 'summary': summary,
        'local_stick_slide_switch': local_by, 'per_motion': records, 'local_per_motion': local,
        'motion_arrays': str(a.motion_out)}
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with a.out_json.with_suffix('.csv').open('w', newline='') as f:
        fields = list(records[0].keys()); w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(records)
    print(json.dumps({'motions': len(idx), 'seeds': list(SEEDS), 'records': len(records),
                      'arrays': str(a.motion_out), 'summary': str(a.out_json)}, indent=2))


if __name__ == '__main__':
    main()
