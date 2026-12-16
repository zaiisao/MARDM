"""Fit and validate the separate authoritative fixed-floor Scheme 2 posterior.

Never loads or writes the recovered B6 teacher. The default run is bounded to
512 official HumanML3D train clips and 128 official validation clips.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import clip
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from models.foot_contact.posterior import ManuscriptContactPosterior, weak_contact_states
from models.foot_contact.chain import exact_edge_marginals
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.training.dataset import (
    FOOT_JOINTS, collate, select_ids, load_rows, feature_statistics,
    encode_captions, text_embeddings_by_clip,
)


def captions_for(data_root: Path, clip_id: str) -> list[str]:
    path = data_root / 'texts' / f'{clip_id}.txt'
    if not path.exists():
        raise FileNotFoundError(f'missing HumanML3D captions for {clip_id}: {path}')
    captions = []
    for line in path.read_text().splitlines():
        fields = line.split('#')
        if fields and fields[0].strip():
            captions.append(fields[0].strip())
    return captions


def select_ids(data_root: Path, split: str, count: int, seed: int):
    ids = [x.strip() for x in (data_root / f'{split}.txt').read_text().splitlines() if x.strip()]
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    valid = []
    for clip_id in ids:
        path = data_root / 'new_joints' / f'{clip_id}.npy'
        if path.exists():
            a = np.load(path, mmap_mode='r')
            if a.ndim == 3 and a.shape[1:] == (22, 3) and len(a) >= 4:
                valid.append(clip_id)
        if len(valid) >= count:
            break
    if len(valid) != count:
        raise RuntimeError(f'{split}: requested {count} valid clips, found {len(valid)}')
    return valid


def load_rows(data_root: Path, ids: list[str]):
    rows, captions = [], []
    for cid in ids:
        joints = np.load(data_root / 'new_joints' / f'{cid}.npy').astype(np.float32)
        caption = captions_for(data_root, cid)[0]
        captions.append(caption)
        for side_id, (side, (ankle, toe)) in enumerate(FOOT_JOINTS.items()):
            rows.append({'clip': cid, 'side': side, 'side_id': side_id,
                         'ankle': joints[:, ankle], 'toe': joints[:, toe], 'caption': caption})
    return rows, captions


def batch_rows(rows, indices, text_embeddings, device):
    return collate(rows, indices, text_embeddings, device)


def feature_stats(rows):
    return feature_statistics(rows)


def encode_captions(captions: list[str], device: str):
    return __import__('models.foot_contact.training.dataset', fromlist=['encode_captions']).encode_captions(captions, device)


def init_markov_from_weak(model, rows, data_root, anatomical_mean, device):
    init_count = torch.ones(7, dtype=torch.float64)
    trans_count = torch.ones(7, 7, dtype=torch.float64)
    category_counts = {}
    for row in rows:
        points = np.load(data_root / 'new_joints' / f"{row['clip']}.npy").astype(np.float32)
        ai, ti = FOOT_JOINTS[row['side']]
        batch_ankle = torch.from_numpy(points[:, ai])[None].to(device)
        batch_toe = torch.from_numpy(points[:, ti])[None].to(device)
        lengths = torch.tensor([len(points)], device=device)
        side = row['side_id']
        geom = anatomical_mean[side:side+1].to(device)
        path = weak_contact_states(batch_ankle, batch_toe, lengths, geom)[0].cpu()
        init_count[path[0]] += 1
        for a, b in zip(path[:-1], path[1:]): trans_count[a, b] += 1
        category_counts[str(row['clip'])] = torch.bincount(path, minlength=7).tolist()
    model.contact_prior.init_head.weight.data.zero_()
    model.contact_prior.edge_head.weight.data.zero_()
    model.contact_prior.init_head.bias.data.copy_(init_count.log().float())
    model.contact_prior.edge_head.bias.data.copy_(trans_count.log().float().reshape(-1))
    return {'initial_counts_plus_one': init_count.tolist(),
            'transition_counts_plus_one': trans_count.tolist(),
            'per_foot_path_counts': category_counts}


def hash_file(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def evaluate(model, rows, embeddings, batch_size, device, geometry_samples=4, weak=False):
    model.eval()
    metric_sums = {'neg_logz': 0., 'geometry_kl': 0., 'weak_nll': 0.}
    state_counts = torch.zeros(7, dtype=torch.float64)
    edge_counts = torch.zeros(7, 7, dtype=torch.float64)
    weak_match = 0.0
    weak_probability = 0.0
    weak_frames = 0
    episode_lengths = {state: [] for state in range(7)}
    transition_denominator = 0
    geometry_means, geometry_sds = [], []
    population_means, population_sds = [], []
    count = 0
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            ix = list(range(start, min(start + batch_size, len(rows))))
            batch = batch_rows(rows, ix, embeddings, device)
            weak_path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                            model.geometry_population.anatomical_mean[batch['sides']])
            loss, details = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                                                  batch['sides'], batch['text'], weak_path, geometry_samples)
            for k in metric_sums:
                # Details are per-foot sequence vectors. Sum examples here and
                # divide once by the total number of rows below. Averaging each
                # mini-batch and dividing by the total count applies batch-size
                # normalization twice (and used to under-report these metrics
                # by a factor of 16 for the saved 16-foot batches).
                metric_sums[k] += float(details[k].sum())
            gamma_total = torch.zeros(len(ix), batch['ankle'].shape[1], 7, device=device)
            xi_total = torch.zeros(len(ix), max(0, batch['ankle'].shape[1]-1), 7, 7, device=device)
            for n in range(geometry_samples):
                frame, edge_ll = model.compatibility(batch['ankle'], batch['toe'], details['geometry'][n], batch['lengths'])
                init, edge = model.contact_prior(batch['text'], details['geometry'][n], batch['sides'], batch['ankle'].shape[1])
                gamma, xi = exact_edge_marginals(init, frame, edge + edge_ll, batch['lengths'])
                gamma_total += gamma / geometry_samples
                xi_total += xi / geometry_samples
            valid = torch.arange(gamma_total.shape[1], device=device)[None] < batch['lengths'][:, None]
            state_counts += (gamma_total * valid[..., None]).sum((0,1)).cpu().double()
            hard = gamma_total.argmax(-1)
            weak_match += float(((hard == weak_path) & valid).sum())
            batch_indices = torch.arange(len(ix), device=device)
            time_indices = torch.arange(gamma_total.shape[1], device=device)[None].expand(len(ix), -1)
            weak_probability += float((gamma_total[batch_indices[:, None], time_indices, weak_path] * valid).sum())
            weak_frames += int(valid.sum())
            for bi, length in enumerate(batch['lengths'].tolist()):
                seq = hard[bi, :length].tolist()
                current, run = seq[0], 1
                for nxt in seq[1:]:
                    if nxt == current:
                        run += 1
                    else:
                        episode_lengths[current].append(run)
                        current, run = nxt, 1
                episode_lengths[current].append(run)
            valid_steps = torch.arange(xi_total.shape[1], device=device)[None] + 1 < batch['lengths'][:, None]
            edge_counts += (xi_total * valid_steps[..., None, None]).sum((0,1)).cpu().double()
            transition_denominator += int(valid_steps.sum())
            geometry_means.append(details['q_mu'].cpu())
            geometry_sds.append(torch.diagonal(details['q_chol'] @ details['q_chol'].transpose(-1, -2), dim1=-2, dim2=-1).sqrt().cpu())
            population_means.append(details['p_mu'].cpu())
            population_sds.append(torch.diagonal(details['p_chol'] @ details['p_chol'].transpose(-1, -2), dim1=-2, dim2=-1).sqrt().cpu())
            count += len(ix)
    result = {k: v / max(1, count) for k, v in metric_sums.items()}
    qmu = torch.cat(geometry_means); qsd = torch.cat(geometry_sds)
    pmu = torch.cat(population_means); psd = torch.cat(population_sds)
    result['geometry_mean_mean'] = qmu.mean(0).tolist()
    result['geometry_sd_mean'] = qsd.mean(0).tolist()
    result['population_geometry_mean_mean'] = pmu.mean(0).tolist()
    result['population_geometry_sd_mean'] = psd.mean(0).tolist()
    result['state_occupancy'] = (state_counts / state_counts.sum().clamp_min(1)).tolist()
    result['transition_matrix'] = (edge_counts / edge_counts.sum(1, keepdim=True).clamp_min(1e-12)).tolist()
    result['transition_rate_per_frame'] = float((edge_counts.sum() - edge_counts.diag().sum()) / max(1, transition_denominator))
    result['weak_label_agreement'] = {
        'map_accuracy': weak_match / max(1, weak_frames),
        'posterior_probability_on_weak_state': weak_probability / max(1, weak_frames),
        'interpretation': 'diagnostic agreement with heuristic height/speed states, not ground truth',
    }
    result['contact_episode_duration_frames_by_state'] = {
        str(state): {'count': len(values), 'mean': float(np.mean(values)) if values else None,
                     'median': float(np.median(values)) if values else None}
        for state, values in episode_lengths.items() if state != 0
    }
    result['contact_episode_duration_estimator'] = 'consecutive runs in framewise posterior-argmax states'
    result['tolerance_scales'] = {k: float(v.detach().cpu()) for k, v in model.scales().items()}
    result['air_to_contact_separation'] = result['tolerance_scales']['air_height_mean'] / result['tolerance_scales']['contact_height_sd']
    result['finite'] = all(np.isfinite(v) for v in result['tolerance_scales'].values()) and torch.isfinite(qmu).all().item()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', default='/disk4/jaehoon/HumanML3D')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--train-clips', type=int, default=512)
    parser.add_argument('--validation-clips', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-feet', type=int, default=16)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--reference-manifest', default='/disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd/manifest.json')
    parser.add_argument('--adapt-updates', type=int, default=64)
    parser.add_argument('--evaluate-existing', action='store_true')
    parser.add_argument('--adapt-existing', action='store_true')
    args = parser.parse_args(argv)
    root, run = Path(args.dataset_root), Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
        torch.cuda.set_device(device)
    reference = json.loads(Path(args.reference_manifest).read_text())
    train_ids = reference['train_ids']
    val_ids = reference['validation_ids']
    if len(train_ids) != args.train_clips or len(val_ids) != args.validation_clips:
        raise ValueError('reference manifest clip counts do not match requested split sizes')
    train_rows, train_captions = load_rows(root, train_ids)
    val_rows, val_captions = load_rows(root, val_ids)
    feature_mean, feature_sd = feature_stats(train_rows)
    geometry = load_support_geometry()
    anatomical_mean = torch.tensor([geometry[s]['mean'] for s in ('left', 'right')])
    anatomical_cov = torch.tensor([geometry[s]['covariance'] for s in ('left', 'right')])

    # Frozen MARDM text encoder; cache only the selected official train/validation captions.
    unique_captions = list(dict.fromkeys(train_captions + val_captions))
    caption_vectors = encode_captions(unique_captions, str(device))
    text_by_clip = {cid: caption_vectors[caption] for cid, caption in zip(train_ids + val_ids, train_captions + val_captions)}
    model = ManuscriptContactPosterior(feature_mean, feature_sd, anatomical_mean, anatomical_cov).to(device)
    weak_manifest = init_markov_from_weak(model, train_rows, root, anatomical_mean, device)
    if args.adapt_existing:
        stage1 = torch.load(run / 'posterior_latest.pt', map_location=device, weights_only=False)
        model.load_state_dict(stage1['state_dict'], strict=True)
    if args.evaluate_existing:
        checkpoint_path = run / f'posterior_update_{args.adapt_updates}.pt'
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved['state_dict'], strict=True)
        evaluation = evaluate(model, val_rows, text_by_clip, args.batch_feet, device,
                              geometry_samples=4)
        (run / 'corrected_final_validation.json').write_text(json.dumps(evaluation, indent=2) + '\n')
        print(json.dumps({'checkpoint': str(checkpoint_path), 'validation': evaluation}), flush=True)
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    manifest = {
        'method': 'authoritative Eq86 Scheme2 posterior fit; separate from recovered B6 teacher',
        'seed': args.seed, 'train_split': 'HumanML3D/train.txt', 'validation_split': 'HumanML3D/val.txt',
        'train_ids': train_ids, 'validation_ids': val_ids, 'train_caption_sha256': hashlib.sha256('\n'.join(train_captions).encode()).hexdigest(),
        'validation_caption_sha256': hashlib.sha256('\n'.join(val_captions).encode()).hexdigest(),
        'split_file_sha256': {'train': hash_file(root/'train.txt'), 'val': hash_file(root/'val.txt')},
        'data_root': str(root), 'text_encoder': 'OpenAI CLIP ViT-B/32 frozen, 512D, L2-normalized',
        'geometry_draws': 4, 'omega_weak': 10., 'weak_h_threshold_m': .025, 'weak_v_threshold_m_s': .12,
        'initial_count_smoothing': 1, 'max_epochs': args.epochs, 'batch_feet': args.batch_feet,
        'learning_rate': 2e-4, 'optimizer': 'AdamW(weight_decay=1e-4)', 'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'anatomical_geometry': geometry, 'weak_train_counts': weak_manifest,
        'validation_weak_thresholds': {'h_m': .025, 'v_m_s': .12,
                                       'construction': 'diagnostic only; never used to initialize/fine-tune model'},
        'corrected_transition_semantics': 'stick self states 1,3,5; slide remaining same-region non-air transitions; free otherwise',
        'geometry_measurement_stop_gradient_in_B': True,
        'reference_manifest_sha256': hash_file(Path(args.reference_manifest)),
    }
    (run/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    first_run = run.parent / 'posterior_smoke'
    if first_run.exists() and args.train_clips == 8:
        old = first_run / 'manifest.json'
        if old.exists():
            note = json.loads(old.read_text())
            note['scientific_status'] = 'pipeline smoke only; prior count initialization included held-out validation weak labels; do not use as fitted result'
            old.write_text(json.dumps(note, indent=2)+'\n')
    torch.save({'clip_ids': train_ids + val_ids, 'captions': train_captions + val_captions,
                'embeddings': torch.stack([caption_vectors[c] for c in train_captions + val_captions])}, run/'text_features.pt')

    val_before = evaluate(model, val_rows, text_by_clip, args.batch_feet, device)
    history = [{'epoch': 0, 'validation': val_before}]
    step = 0
    epochs = 0 if args.adapt_existing else (min(args.epochs, 1) if args.smoke_only else args.epochs)
    row_rng = np.random.default_rng(args.seed)
    for epoch in range(epochs):
        order = row_rng.permutation(len(train_rows)).tolist()
        model.train()
        losses = []
        for start in range(0, len(order), args.batch_feet):
            ix = order[start:start + args.batch_feet]
            batch = batch_rows(train_rows, ix, text_by_clip, device)
            weak_path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                            model.geometry_population.anatomical_mean[batch['sides']])
            loss, details = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                                                  batch['sides'], batch['text'], weak_path, geometry_draws=4)
            if not torch.isfinite(loss): raise FloatingPointError(f'non-finite posterior loss at update {step}')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); step += 1; losses.append(float(loss.detach()))
        validation = evaluate(model, val_rows, text_by_clip, args.batch_feet, device)
        if not validation['finite']: raise FloatingPointError(f'non-finite validation at epoch {epoch+1}')
        history.append({'epoch': epoch + 1, 'updates': step, 'train_loss': float(np.mean(losses)), 'validation': validation})
        torch.save({'state_dict': model.state_dict(), 'epoch': epoch + 1, 'updates': step,
                    'manifest_sha256': hash_file(run/'manifest.json')}, run/'posterior_latest.pt')
        (run/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(json.dumps(history[-1]), flush=True)
    # Historical Eq. 86 P3 arm: adapt posterior/prior/tolerances for 64 updates
    # with the text population fixed and no weak-path likelihood.
    if not args.smoke_only:
        for parameter in model.geometry_population.parameters():
            parameter.requires_grad_(False)
        adapt_parameters = [p for p in model.parameters() if p.requires_grad]
        adapt_optimizer = torch.optim.AdamW(adapt_parameters, lr=2e-4, weight_decay=1e-4)
        adapt_order = np.random.default_rng(args.seed).permutation(len(train_rows)).tolist()
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model.train()
        adaptation = []
        for update in range(1, args.adapt_updates + 1):
            start = (update - 1) * args.batch_feet
            ix = adapt_order[start:start + args.batch_feet]
            batch = batch_rows(train_rows, ix, text_by_clip, device)
            weak_path = weak_contact_states(batch['ankle'], batch['toe'], batch['lengths'],
                                            model.geometry_population.anatomical_mean[batch['sides']])
            loss, details = model.posterior_terms(batch['ankle'], batch['toe'], batch['lengths'],
                batch['sides'], batch['text'], weak_path, geometry_draws=4, omega_weak=0.0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite P3 adaptation loss at update {update}')
            adapt_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_parameters, 5.0)
            adapt_optimizer.step()
            adaptation.append({'update': update, 'loss': float(loss.detach()),
                               'negative_log_partition': float(details['neg_logz'].mean().detach()),
                               'geometry_kl': float(details['geometry_kl'].mean().detach())})
            if update in (1, 8, 16, 32, args.adapt_updates):
                checkpoint = run / f'posterior_update_{update}.pt'
                torch.save({'state_dict': model.state_dict(), 'update': update,
                            'stage1_epoch': epochs,
                            'manifest_sha256': hash_file(run/'manifest.json')}, checkpoint)
                print(json.dumps({'adaptation_update': update, **adaptation[-1]}), flush=True)
        (run/'adaptation.json').write_text(json.dumps(adaptation, indent=2)+'\n')
        final_checkpoint = run / f'posterior_update_{args.adapt_updates}.pt'
        scales = {k: float(v.detach().cpu()) for k, v in model.scales().items()}
        config = {
            'posterior_identity': 'P3_label_free_anatomically_anchored_adaptation',
            'weak_path_likelihood_weight': 0.0,
            'posterior_checkpoint': str(final_checkpoint),
            'posterior_checkpoint_sha256': hash_file(final_checkpoint),
            'calibration_identity': 'corrected-contact-transition P3; refit from anatomical initialization',
            'physical_calibration': scales,
            'transition_semantics': 'stick self transitions 1,3,5; slide remaining same-region non-air transitions; free otherwise',
            'stage1_weak_supervision_weight': 10.0,
            'stage1_epochs': epochs,
            'stage2_updates': args.adapt_updates,
            'geometry_measurement_stop_gradient_in_B': True,
        }
        config_path = run / 'p3_corrected_config.json'
        config_path.write_text(json.dumps(config, indent=2)+'\n')
        history[-1]['adaptation_final'] = adaptation[-1]
        history[-1]['corrected_p3_config'] = str(config_path)
    print(json.dumps({'run_dir': str(run), 'updates': step, 'validation_before': val_before,
                      'validation_after': history[-1]['validation']}), flush=True)


if __name__ == '__main__':
    main()
