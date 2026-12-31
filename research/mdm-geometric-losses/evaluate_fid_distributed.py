"""One deterministic, sample-sharded MARDM evaluation on several GPUs.

The 32-example retrieval groups stay intact on one worker. Generated and
ground-truth motion embeddings are pooled before the single global FID.
"""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
import sys

import numpy as np
import torch
import torch.multiprocessing as mp

source_root = Path(os.environ.get('MARDM_EVAL_SOURCE_ROOT',
                                 str(Path(__file__).resolve().parents[2]))).resolve()
sys.path.insert(0, str(source_root))

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.datasets import Text2MotionDataset, collate_fn
from utils.eval_utils import (calculate_R_precision, calculate_activation_statistics,
                              calculate_diversity, calculate_frechet_distance,
                              euclidean_distance_matrix)
from utils.evaluators import Evaluators


class BatchTooLarge(Exception):
    """Requested fused inference batch exceeded free GPU memory."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build_dataset(args, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    root = Path(args.dataset_dir) / 'HumanML3D'
    eval_mean = np.load(f'utils/eval_mean_std/t2m/eval_mean.npy')
    eval_std = np.load(f'utils/eval_mean_std/t2m/eval_std.npy')
    dataset = Text2MotionDataset(
        eval_mean, eval_std, str(root / 'test.txt'), 't2m',
        str(root / 'new_joint_vecs'), str(root / 'texts'), 4, 196, 20,
        evaluation=True)
    return dataset, eval_mean, eval_std


def get_group(dataset, indices, seed):
    items = []
    for idx in indices:
        random.seed(seed + int(idx) * 104729)
        np.random.seed((seed + int(idx) * 130363) % (2**32 - 1))
        items.append((int(idx), dataset[int(idx)]))
    items.sort(key=lambda pair: pair[1][3], reverse=True)
    return [idx for idx, _ in items], collate_fn([item for _, item in items])


def concatenate_groups(groups):
    tensors = [torch.cat([g[2][i] for g in groups], dim=0)
               for i in (0, 1, 3, 4, 5)]
    captions = sum((list(g[2][2]) for g in groups), [])
    tokens = sum((list(g[2][6]) for g in groups), [])
    return tensors, captions, tokens


def save_worker(rank, out_dir, data):
    path = Path(out_dir) / f'rank_{rank:02d}.npz'
    arrays = {
        'dataset_indices': np.asarray(data['dataset_indices'], dtype=np.int64),
        'embedding_indices': np.asarray(data['embedding_indices'], dtype=np.int64),
        'clip_indices': np.asarray(data['clip_indices'], dtype=np.int64),
        'retrieval_group_ids': np.asarray(data['retrieval_group_ids'], dtype=np.int64),
        'text_embeddings': np.concatenate(data['text_embeddings']),
        'pred_motion_embeddings': np.concatenate(data['pred_motion_embeddings']),
        'real_motion_embeddings': np.concatenate(data['real_motion_embeddings']),
        'clip_text_embeddings': np.concatenate(data['clip_text_embeddings']),
        'clip_pred_embeddings': np.concatenate(data['clip_pred_embeddings']),
        'clip_real_embeddings': np.concatenate(data['clip_real_embeddings']),
        'r_real': np.asarray(data['r_real'], dtype=np.float64),
        'r_pred': np.asarray(data['r_pred'], dtype=np.float64),
        'matching_real': np.asarray(data['matching_real'], dtype=np.float64),
        'matching_pred': np.asarray(data['matching_pred'], dtype=np.float64),
        'clip_real_sum': np.asarray(data['clip_real_sum'], dtype=np.float64),
        'clip_pred_sum': np.asarray(data['clip_pred_sum'], dtype=np.float64),
    }
    arrays.update(data['motions'])
    np.savez_compressed(path, **arrays)
    return str(path)


def worker(rank, args_dict):
    args = argparse.Namespace(**args_dict)
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    total_start = time.perf_counter()
    ds, eval_mean, eval_std = build_dataset(args, args.seed)
    n = len(ds)
    order = np.random.default_rng(args.seed).permutation(n)
    groups = [order[i:i + 32].tolist() for i in range(0, n, 32)]
    assigned = [(gid, groups[gid]) for gid in range(len(groups)) if gid % args.world_size == rank]

    ae_ckpt = torch.load(Path(args.checkpoints_dir) / 't2m/AE/model/latest.tar',
                         map_location='cpu', weights_only=False)
    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(ae_ckpt['ae'])
    deployment_prior = None
    if args.contact_prior_checkpoint:
        from models.foot_contact import ContactModel
        contact_shape = ContactModel()
        model = MARDM_models[args.model_name](ae_dim=ae.output_emb_width,
                                              cond_mode='text',
                                              temporal_stride=ae.temporal_stride,
                                              contact_model=contact_shape)
        deployment_prior = ContactModel()
        prior_ckpt = torch.load(args.contact_prior_checkpoint, map_location='cpu', weights_only=False)
        deployment_prior.load_state_dict(prior_ckpt['state_dict'], strict=True)
        deployment_prior = deployment_prior.to(device).eval()
    else:
        model_kwargs = {'ae_dim': ae.output_emb_width, 'cond_mode': 'text'}
        if args.diffmlps_predict_xstart:
            model_kwargs['diffmlps_predict_xstart'] = True
        model = MARDM_models[args.model_name](**model_kwargs)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt[args.weights_key], strict=False)
    if unexpected or any(not k.startswith('clip_model.') for k in missing):
        raise RuntimeError(f'checkpoint mismatch: missing={missing}, unexpected={unexpected}')
    model = model.to(device).eval()

    ae = ae.to(device).eval()
    evaluator = Evaluators('t2m', device=device)

    timing = {'data_prepare_sec': 0.0, 'generation_total_sec': 0.0,
              'ode_sampling_sec': 0.0, 'ae_decode_sec': 0.0,
              'embedding_sec': 0.0, 'group_metric_sec': 0.0,
              'archive_sec': 0.0}
    ode_time = [0.0]
    original_sample = model.DiffMLPs.sample

    def timed_sample(*pargs, **kwargs):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = original_sample(*pargs, **kwargs)
        torch.cuda.synchronize(device)
        ode_time[0] += time.perf_counter() - t0
        return out

    model.DiffMLPs.sample = timed_sample
    data = {k: [] for k in ('dataset_indices', 'retrieval_group_ids',
                            'embedding_indices', 'clip_indices',
                            'text_embeddings', 'pred_motion_embeddings',
                            'real_motion_embeddings', 'clip_text_embeddings',
                            'clip_pred_embeddings', 'clip_real_embeddings')}
    data['motions'] = {}
    batch_sizes = []
    device_train_mean = torch.as_tensor(np.load(Path(args.dataset_dir) / 'HumanML3D/Mean.npy'),
                                        device=device, dtype=torch.float32).view(1, 1, -1)
    device_train_std = torch.as_tensor(np.load(Path(args.dataset_dir) / 'HumanML3D/Std.npy'),
                                       device=device, dtype=torch.float32).view(1, 1, -1)
    device_eval_mean = torch.as_tensor(eval_mean, device=device, dtype=torch.float32).view(1, 1, -1)
    device_eval_std = torch.as_tensor(eval_std, device=device, dtype=torch.float32).view(1, 1, -1)

    def run_chunk(chunk, chunk_no):
        nonlocal data
        chunk_indices = []
        chunk_motions = {}
        group_data = []
        t0 = time.perf_counter()
        for gid, indices in chunk:
            sorted_ids, batch = get_group(ds, indices, args.seed)
            group_data.append((gid, sorted_ids, batch))
        timing['data_prepare_sec'] += time.perf_counter() - t0
        tensors, captions, tokens = concatenate_groups(group_data)
        words, pos, sent_lens, pose, motion_lens = tensors
        lengths = motion_lens.to(device, dtype=torch.long)
        words = words.to(device)
        pos = pos.to(device)
        pose = pose.to(device)
        sent_lens = sent_lens.to(device)
        local_seed = args.seed + 1000003 * (chunk_no + 1)
        random.seed(local_seed)
        np.random.seed(local_seed % (2**32 - 1))
        torch.manual_seed(local_seed)
        torch.cuda.manual_seed_all(local_seed)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        try:
            if deployment_prior is None:
                pred_latents = model.generate(captions, lengths // 4, args.timesteps,
                                              args.cfg, temperature=args.temperature)
            else:
                text_condition = model.encode_text(captions)
                prior_generator = torch.Generator(device=device)
                prior_generator.manual_seed(local_seed + 7000001)
                geometry, contact_states = deployment_prior.sample_prior(
                    text_condition, lengths, pose.shape[1], generator=prior_generator)
                pred_latents = model.generate(captions, lengths // ae.temporal_stride,
                                              args.timesteps, args.cfg,
                                              geometry=geometry, contact_states=contact_states,
                                              temperature=args.temperature)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            if len(group_data) > 1:
                raise BatchTooLarge from exc
            raise
        torch.cuda.synchronize(device)
        timing['generation_total_sec'] += time.perf_counter() - t0

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        decoded = ae.decode(pred_latents)
        torch.cuda.synchronize(device)
        timing['ae_decode_sec'] += time.perf_counter() - t0
        world_features = decoded * device_train_std + device_train_mean
        pred_eval = (world_features - device_eval_mean) / device_eval_std

        offset = 0
        for gid, ids, batch in group_data:
            size = len(ids)
            sub_pred = pred_eval[offset:offset + size]
            sub_pose = pose[offset:offset + size]
            sub_words = words[offset:offset + size]
            sub_pos = pos[offset:offset + size]
            sub_sent_lens = sent_lens[offset:offset + size]
            sub_lens = lengths[offset:offset + size]
            sub_caps = captions[offset:offset + size]

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            (et, em_pred), (clip_et, clip_pred) = evaluator.get_co_embeddings(
                sub_words, sub_pos, sub_sent_lens, sub_caps, sub_pred, sub_lens)
            em_real, clip_real = evaluator.get_motion_embeddings(sub_pose, sub_lens)
            torch.cuda.synchronize(device)
            timing['embedding_sec'] += time.perf_counter() - t0

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            et_np, ep_np, er_np = et.cpu().numpy(), em_pred.cpu().numpy(), em_real.cpu().numpy()
            data['text_embeddings'].append(et_np)
            data['pred_motion_embeddings'].append(ep_np)
            data['real_motion_embeddings'].append(er_np)
            data['clip_text_embeddings'].append(clip_et.cpu().numpy())
            data['clip_pred_embeddings'].append(clip_pred.cpu().numpy())
            data['clip_real_embeddings'].append(clip_real.cpu().numpy())
            data['dataset_indices'].extend(ids)
            offset_order = np.argsort(sub_lens.detach().cpu().numpy())[::-1]
            data['embedding_indices'].extend(np.asarray(ids)[offset_order].tolist())
            data['clip_indices'].extend(ids)
            data['retrieval_group_ids'].extend([gid] * size)
            features = world_features[offset:offset + size].detach().float().cpu().numpy()
            for j, idx in enumerate(ids):
                length = int(sub_lens[j].item())
                data['motions'][f'motion_{idx:06d}'] = features[j, :length]
                chunk_indices.append(int(idx))
                chunk_motions[f'motion_{idx:06d}'] = features[j, :length]
            data['retrieval_group_ids'][-size:] = [gid] * size
            r_real = calculate_R_precision(et_np, er_np, top_k=3, sum_all=True)
            r_pred = calculate_R_precision(et_np, ep_np, top_k=3, sum_all=True)
            d_real = np.trace(euclidean_distance_matrix(et_np, er_np))
            d_pred = np.trace(euclidean_distance_matrix(et_np, ep_np))
            data.setdefault('r_real', np.zeros(3, dtype=np.float64))
            data.setdefault('r_pred', np.zeros(3, dtype=np.float64))
            data['r_real'] += r_real
            data['r_pred'] += r_pred
            data['matching_real'] = data.get('matching_real', 0.0) + float(d_real)
            data['matching_pred'] = data.get('matching_pred', 0.0) + float(d_pred)
            data['clip_real_sum'] = data.get('clip_real_sum', 0.0) + float((clip_et * clip_real).sum().item())
            data['clip_pred_sum'] = data.get('clip_pred_sum', 0.0) + float((clip_et * clip_pred).sum().item())
            timing['group_metric_sec'] += time.perf_counter() - t0
            offset += size
        batch_sizes.append(len(captions))

        # Keep completed generated batches recoverable if a later chunk fails.
        # The aggregate worker archive is still written at worker completion.
        partial_dir = Path(args.output_dir)
        partial_dir.mkdir(parents=True, exist_ok=True)
        partial_path = partial_dir / f'rank_{rank:02d}_chunk_{chunk_no:05d}.npz'
        partial_tmp = partial_path.with_suffix('.tmp')
        with partial_tmp.open('wb') as handle:
            np.savez_compressed(handle,
                                dataset_indices=np.asarray(chunk_indices, dtype=np.int64),
                                **chunk_motions)
        os.replace(partial_tmp, partial_path)

    for local_chunk, start in enumerate(range(0, len(assigned), args.groups_per_inference)):
        chunk = assigned[start:start + args.groups_per_inference]
        try:
            run_chunk(chunk, rank * 100000 + local_chunk)
        except BatchTooLarge:
            torch.cuda.empty_cache()
            mid = len(chunk) // 2
            run_chunk(chunk[:mid], rank * 100000 + local_chunk * 2 + 1)
            run_chunk(chunk[mid:], rank * 100000 + local_chunk * 2 + 2)

    timing['ode_sampling_sec'] = ode_time[0]
    timing['motion_generation_overhead_sec'] = max(0.0, timing['generation_total_sec'] - ode_time[0])
    timing['total_worker_sec'] = time.perf_counter() - total_start
    timing['peak_cuda_memory_bytes'] = int(torch.cuda.max_memory_allocated(device))
    timing['max_inference_batch'] = max(batch_sizes) if batch_sizes else 0
    timing['group_count'] = len(assigned)
    timing['sample_count'] = len(data['dataset_indices'])
    t0 = time.perf_counter()
    save_worker(rank, args.output_dir, data)
    timing['archive_sec'] = time.perf_counter() - t0
    Path(args.output_dir, f'profile_rank_{rank:02d}.json').write_text(json.dumps(timing, indent=2) + '\n')
    print(f'rank={rank} samples={timing["sample_count"]} groups={timing["group_count"]} '
          f'gen_batch={timing["max_inference_batch"]} total={timing["total_worker_sec"]:.1f}s', flush=True)


def aggregate(args, checkpoint):
    aggregation_start = time.perf_counter()
    shards = [np.load(Path(args.output_dir) / f'rank_{r:02d}.npz', allow_pickle=False)
              for r in range(args.world_size)]
    ids = np.concatenate([s['dataset_indices'] for s in shards])
    n = int(sum(len(s['dataset_indices']) for s in shards))
    if len(np.unique(ids)) != n or not np.array_equal(np.sort(ids), np.arange(n)):
        raise RuntimeError(f'partition coverage failure: samples={n}, unique={len(np.unique(ids))}, expected indices 0..{n-1}')

    def cat(key): return np.concatenate([s[key] for s in shards], axis=0)
    text = cat('text_embeddings')
    pred = cat('pred_motion_embeddings')
    real = cat('real_motion_embeddings')
    clip_text = cat('clip_text_embeddings')
    clip_pred = cat('clip_pred_embeddings')
    clip_real = cat('clip_real_embeddings')
    t_fid = time.perf_counter()
    gt_mu, gt_cov = calculate_activation_statistics(real)
    pred_mu, pred_cov = calculate_activation_statistics(pred)
    fid = float(calculate_frechet_distance(gt_mu, gt_cov, pred_mu, pred_cov))
    fid_sec = time.perf_counter() - t_fid
    np.random.seed(args.seed + 991)
    diversity = float(calculate_diversity(pred, 300 if n > 300 else 100))
    diversity_real = float(calculate_diversity(real, 300 if n > 300 else 100))
    r_pred = np.sum([s['r_pred'] for s in shards], axis=0) / n
    r_real = np.sum([s['r_real'] for s in shards], axis=0) / n
    matching_pred = float(sum(s['matching_pred'] for s in shards) / n)
    matching_real = float(sum(s['matching_real'] for s in shards) / n)
    clip_score = float(sum(s['clip_pred_sum'] for s in shards) / n)
    clip_score_real = float(sum(s['clip_real_sum'] for s in shards) / n)
    profiles = [json.loads(Path(args.output_dir, f'profile_rank_{r:02d}.json').read_text())
                for r in range(args.world_size)]
    profile = {'elapsed_total_wall_sec': args.total_wall_sec + time.perf_counter() - aggregation_start,
               'fid_calculation_sec': fid_sec,
               'rank_profiles': profiles,
               'generation_total_sec_sum': sum(x['generation_total_sec'] for x in profiles),
               'ode_sampling_sec_sum': sum(x['ode_sampling_sec'] for x in profiles),
               'ae_decode_sec_sum': sum(x['ae_decode_sec'] for x in profiles),
               'embedding_sec_sum': sum(x['embedding_sec'] for x in profiles),
               'data_prepare_sec_sum': sum(x['data_prepare_sec'] for x in profiles),
               'peak_cuda_memory_bytes_per_rank': [x['peak_cuda_memory_bytes'] for x in profiles]}
    summary = {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_total_it': int(torch.load(checkpoint, map_location='cpu', weights_only=False)['total_it']),
        'model_name': args.model_name, 'weights_key': args.weights_key,
        'inference_source_root': str(source_root),
        'deployment_contact_prior': args.contact_prior_checkpoint,
        'deployment_contact_prior_sha256': (sha256(args.contact_prior_checkpoint)
                                             if args.contact_prior_checkpoint else None),
        'dataset': 'HumanML3D test split', 'sample_count': n, 'unique_index_count': int(len(np.unique(ids))),
        'retrieval_group_size': 32, 'groups': int(np.ceil(n / 32)),
        'distributed_devices': args.world_size, 'inference_batch_groups_requested': args.groups_per_inference,
        'sampling': {'mar_iterations': args.timesteps, 'cfg': args.cfg, 'temperature': args.temperature,
                     'latent_sampler': ('native SiT transport ODE' if 'SiT' in args.model_name
                                        else 'native DDPM ancestral, 50 token steps'),
                     'direct_x0_prediction': bool(args.diffmlps_predict_xstart or args.contact_prior_checkpoint),
                     'contact_conditioned': bool(args.contact_prior_checkpoint),
                     'seed': args.seed, 'per_chunk_deterministic_seed': True,
                     'multimodality_enabled': False, 'ground_truth_test_examples_duplicated_or_omitted': False},
        'metrics': {'fid': fid, 'r_precision_real': r_real.tolist(), 'r_precision_pred': r_pred.tolist(),
                    'matching_distance_real': matching_real, 'matching_distance_pred': matching_pred,
                    'diversity_real': diversity_real, 'diversity_pred': diversity,
                    'clip_score_real': clip_score_real, 'clip_score_pred': clip_score},
        'artifacts': {'generated_motion_tensors': str(Path(args.output_dir) / 'generated_motion_tensors.npz'),
                      'embeddings': str(Path(args.output_dir) / 'embeddings.npz')},
        'profile': profile,
    }
    motion_arrays = {}
    for shard in shards:
        for key in shard.files:
            if key.startswith('motion_'):
                motion_arrays[key] = shard[key]
    np.savez_compressed(Path(args.output_dir) / 'generated_motion_tensors.npz', **motion_arrays)
    np.savez_compressed(Path(args.output_dir) / 'embeddings.npz', dataset_indices=ids,
                        embedding_indices=cat('embedding_indices'), clip_indices=cat('clip_indices'),
                        text=text, pred_motion=pred, real_motion=real,
                        clip_text=clip_text, clip_pred=clip_pred, clip_real=clip_real)
    Path(args.output_dir, 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    Path(args.output_dir, 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--checkpoints_dir', required=True)
    p.add_argument('--dataset_dir', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--model-name', default='MARDM-SiT-XL')
    p.add_argument('--weights-key', default='ema_mardm', choices=('ema_mardm', 'mardm'))
    p.add_argument('--contact-prior-checkpoint', default=None,
                   help='optional deployment prior for contact-conditioned PhysMARD checkpoints')
    p.add_argument('--diffmlps-predict-xstart', action='store_true',
                   help='instantiate native DDPM denoiser with direct clean-latent prediction')
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--timesteps', type=int, default=18)
    p.add_argument('--cfg', type=float, default=4.5)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--world_size', type=int, default=3)
    p.add_argument('--groups_per_inference', type=int, default=4)
    args = p.parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    mp.spawn(worker, args=(vars(args),), nprocs=args.world_size, join=True)
    args.total_wall_sec = time.perf_counter() - t0
    summary = aggregate(args, args.checkpoint)


if __name__ == '__main__':
    main()
