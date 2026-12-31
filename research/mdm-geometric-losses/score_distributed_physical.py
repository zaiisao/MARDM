"""Score completed sample-sharded FID motion archives on CPU, without inference."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluate_physical_panel import summarize_motion
from evaluate_fid_distributed import build_dataset, get_group


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--seed', type=int, default=3407)
    p.add_argument('--rank', type=int,
                   help='Score one finished rank archive; repeat for incremental, idempotent aggregation.')
    p.add_argument('--archive', help='Score a completed rank/chunk archive before global aggregation.')
    p.add_argument('--checkpoint', help='Checkpoint path used before evaluator summary exists.')
    p.add_argument('--checkpoint-sha256', help='Checkpoint digest used before evaluator summary exists.')
    a = p.parse_args()
    torch.set_num_threads(1)
    np.seterr(all='ignore')

    run_dir, out_dir = Path(a.run_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    ds, eval_mean, eval_std = build_dataset(argparse.Namespace(dataset_dir=a.dataset_dir), a.seed)
    if a.archive:
        rank_path = Path(a.archive)
    elif a.rank is not None:
        rank_path = run_dir / f'rank_{a.rank:02d}.npz'
    else:
        raise ValueError('provide --archive or --rank')
    shard = np.load(rank_path, allow_pickle=False)
    ids = shard['dataset_indices'].astype(np.int64)
    if len(np.unique(ids)) != len(ids):
        raise RuntimeError(f'duplicate indices inside {rank_path}')

    rows_path = out_dir / 'per_motion.csv'
    old = {}
    if rows_path.exists():
        with rows_path.open(newline='') as f:
            old = {int(r['dataset_index']): r for r in csv.DictReader(f)}
    fresh = []
    for n, idx in enumerate(ids):
        idx = int(idx)
        if idx in old:
            continue
        key = f'motion_{idx:06d}'
        if key not in shard.files:
            raise RuntimeError(f'{key} missing in {rank_path}')
        generated = shard[key]
        sorted_ids, batch = get_group(ds, [idx], a.seed)
        if sorted_ids != [idx]:
            raise RuntimeError('single-item dataset index changed unexpectedly')
        gt_norm = batch[4][0].numpy()
        length = int(batch[5][0])
        gt = gt_norm[:length] * eval_std + eval_mean
        if len(generated) != length:
            raise RuntimeError(f'length mismatch index={idx}: generated={len(generated)} gt={length}')
        gen_metrics = summarize_motion(generated, length)
        gt_metrics = summarize_motion(gt, length)
        row = {'dataset_index': idx, 'dataset_item': ds.name_list[ds.pointer + idx],
               'frames': length}
        row.update({f'generated_{k}': v for k, v in gen_metrics.items()})
        row.update({f'ground_truth_{k}': v for k, v in gt_metrics.items()})
        row.update({f'difference_{k}': float(gen_metrics[k]) - float(gt_metrics[k])
                    for k in gen_metrics})
        old[idx] = row
        fresh.append(idx)

    ordered = [old[i] for i in sorted(old)]
    if len(old) != len(set(old)):
        raise RuntimeError('duplicate sample aggregation')
    fieldnames = list(ordered[0]) if ordered else ['dataset_index']
    with rows_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ordered)

    metric_keys = [k for k in fieldnames if k.startswith(('generated_', 'ground_truth_', 'difference_'))]
    metrics = {k: {'mean': float(np.mean([float(r[k]) for r in ordered])),
                   'median': float(np.median([float(r[k]) for r in ordered]))}
               for k in metric_keys}
    total = int(summary.get('sample_count', len(ds)))
    checkpoint_path = summary.get('checkpoint', a.checkpoint)
    checkpoint_digest = summary.get('checkpoint_sha256', a.checkpoint_sha256)
    checkpoint_step = summary.get('checkpoint_total_it')
    if checkpoint_path and Path(checkpoint_path).is_file() and not checkpoint_digest:
        checkpoint_digest = sha256(checkpoint_path)
    if checkpoint_path and Path(checkpoint_path).is_file() and checkpoint_step is None:
        checkpoint_step = int(torch.load(checkpoint_path, map_location='cpu', weights_only=False)['total_it'])
    result = {
        'created_at_local': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'checkpoint': checkpoint_path,
        'checkpoint_sha256': checkpoint_digest,
        'checkpoint_total_it': checkpoint_step,
        'dataset': summary.get('dataset', 'HumanML3D test split'), 'evaluated_motion_count': len(ordered),
        'full_dataset_count': total, 'coverage_percent': 100.0 * len(ordered) / total,
        'newly_scored_rank': a.rank, 'newly_scored_count': len(fresh),
        'rank_archive': str(rank_path), 'rank_archive_sha256': sha256(rank_path),
        'generated_tensor_archive': str(run_dir / 'generated_motion_tensors.npz'),
        'generated_tensor_archive_sha256': sha256(run_dir / 'generated_motion_tensors.npz') if (run_dir / 'generated_motion_tensors.npz').is_file() else None,
        'embedding_archive': str(run_dir / 'embeddings.npz'),
        'embedding_archive_sha256': sha256(run_dir / 'embeddings.npz') if (run_dir / 'embeddings.npz').is_file() else None,
        'fid_summary': summary.get('metrics'),
        'physical_metric_definitions': {
            'root_speed_path_joint_velocity_acceleration_jitter': 'existing evaluate_physical_panel.summarize_motion at 20 Hz',
            'foot_slide_and_geometric_contact': 'distal joints 10/11, y<0.08m and |vertical speed|<0.10m/s; geometric proxy, not contact labels',
            'penetration': 'fraction of ankle/distal foot joint centers 7,8,10,11 with y<0m'},
        'metrics': metrics,
        'per_motion_csv': str(rows_path), 'per_motion_csv_sha256': sha256(rows_path),
        'sample_identity': 'dataset indices; duplicate indices rejected and rows merged idempotently'}
    (out_dir / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('created_at_local', 'checkpoint_total_it',
          'evaluated_motion_count', 'coverage_percent', 'newly_scored_count', 'metrics')}, indent=2))


if __name__ == '__main__':
    main()
