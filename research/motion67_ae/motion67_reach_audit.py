"""Frozen 10k diagnostic for zaiisao/MARDM at 8aa2e1f.

From the intrinsic AE worktree, run python /path/to/motion67_reach_audit.py
with the experiment's Python environment. No training or repository edits.
Use --artifacts for a relocated intrinsic results directory or --data for
a HumanML3D root if the original evaluation archives have moved.

Every velocity score is per-clip RMSE in cm/s (horizontal vector or vertical).
The proposed and filtered pelvis are diagnostic intermediates that may be
infeasible. Reference substitutions use ground truth only to localize error.
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch


def lengths(x):
    return torch.linalg.vector_norm(x, dim=-1)


def velocity_errors(pos, ref):
    err = (pos - ref).diff(dim=0) * 2000
    return (float(err[:, [0, 2]].square().sum(-1).mean().sqrt()),
            float(err[:, 1].square().mean().sqrt()))


def diagnose(y, ref):
    import candidate, chain, fixed_lengths as f

    c, n = candidate.CONFIG, len(y)
    root, pad, direction, hints, _ = chain.unpack(y, c)
    L = y.new_tensor([0., *f.LENGTHS])
    ankles, vec, radii = chain.endpoints(pad, direction, L, c)
    # Compute attempted span BEFORE the cap. Post-cap span cannot show excess.
    uncapped = pad - chain.anchor(vec, c)
    excess = (lengths(uncapped[:, 1] - uncapped[:, 0]) - radii.sum()).clamp_min(0)
    pref = chain.preferred(root, hints, L, c, n)
    project = lambda pelvis, feet: chain.pelvis(pelvis, feet, radii, c, n)
    final = project(pref, ankles)
    world = candidate.world(y)
    torch.testing.assert_close(world[:, 0], final, rtol=0, atol=1e-9)
    # The pad channels are centered on the clip mean root in x,z.
    # Align the two clip origins once, without removing any velocity error.
    offset = (root - ref[:, 0]).mean(0) * y.new_tensor([1., 0., 1.])
    gt = ref[:, 0] + offset
    gt_feet = ref[:, [7, 8]] + offset
    paths = dict(proposed=root, filtered=pref, final=final,
                 no_filter_projected=project(root, ankles),
                 reference_ankles=project(pref, gt_feet),
                 reference_pelvis=project(gt, ankles),
                 reference_both=project(gt, gt_feet))
    result = {}
    for name, pos in paths.items():
        result[name+'_xz'], result[name+'_y'] = velocity_errors(pos, gt)
    for axis in ('xz', 'y'):
        result['filter_delta_'+axis] = result['filtered_'+axis] - result['proposed_'+axis]
        result['reach_delta_'+axis] = result['final_'+axis] - result['filtered_'+axis]
    shift = lengths(final - pref)
    active = shift > 1e-6
    edge = active[1:] | active[:-1]
    dv = (final - pref).diff(dim=0) * 2000
    # Squared velocity error increase = correction energy + alignment term.
    err = (pref - gt).diff(dim=0) * 2000
    for axis, ix in [('xz', [0, 2]), ('y', [1])]:
        energy = float(dv[:, ix].square().sum(-1).mean())
        alignment = float(2 * (dv[:, ix] * err[:, ix]).sum(-1).mean())
        np.testing.assert_allclose(energy + alignment,
            result['final_'+axis]**2 - result['filtered_'+axis]**2, atol=1e-7)
        result['reach_energy_'+axis] = energy
        result['reach_cross_term_'+axis] = alignment
    penetration = lambda v: float((-v[..., 1]).clamp_min(0).mean() * 1000)
    result.update(reach_frames=int(active.sum()), reach_edges=int(edge.sum()),
                  max_shift_mm=float(shift.max()*1000), cap_frames=int((excess > 1e-9).sum()),
                  max_span_excess_mm=float(excess.max()*1000),
                  proposed_pad_penetration_mm=penetration(pad),
                  rendered_pad_penetration_mm=penetration(f.support(world)))
    return result


def write(path, rows):
    with path.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, default=Path.cwd())
    cli.add_argument('--artifacts', type=Path)
    cli.add_argument('--data', type=Path)
    cli.add_argument('--device', default='cpu')
    cli.add_argument('--out', type=Path, default=Path('motion67_reach_results'))
    args = cli.parse_args()
    src = args.repo.resolve() / 'research/motion67_ae'
    sys.path[:0] = [str(src), str(args.repo.resolve())]
    import intrinsic_eval as ev
    import panel
    from models.AE import AE_models
    torch.set_num_threads(2)
    archive = src / 'results/intrinsic'
    run = args.artifacts or archive
    checkpoint = run / 'ae_step10000.pt'
    stats = run / 'normalizer.npz'
    manifest = {f: h for h, f in (s.split() for s in (archive/'artifact_sha256.txt').read_text().splitlines() if s.strip())}
    for file in [checkpoint, stats]:
        if hashlib.sha256(file.read_bytes()).hexdigest() != manifest[file.name]:
            raise ValueError('Artifact differs from 8aa2e1f manifest: ' + str(file))
    model = AE_models['AE_Model'](input_width=67).to(args.device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
    model.requires_grad_(False)
    with np.load(stats) as z:
        mu, sd = z['mean'], z['std']
    clips = {}
    if not args.data:
        for p, ids, refs, lengths0 in ev.arrays():
            for mid, raw, length in zip(ids, refs, lengths0):
                n = min(int(length), 196) // 4 * 4
                if n >= 64:
                    clips[p, str(mid)] = raw[:n, :67]
    rows = []
    with (archive/'per_motion.csv').open() as stream:
        records = [r for r in csv.DictReader(stream) if int(r['step']) == 10000]
    for r in records:
        p, mid, n = r['panel'], r['motion_id'], int(r['frames'])
        raw = (np.load(args.data/'new_joint_vecs'/(mid+'.npy'))[:n, :67]
               if args.data else clips[p, mid]).astype(np.float64)
        if raw.shape != (n, 67):
            raise ValueError('Unexpected clip length for ' + mid)
        x = ev.transform(raw, mu, sd, args.device)
        pred = model(x)[0].double().cpu()
        y = pred * torch.from_numpy(panel.levels(sd, n)) + torch.from_numpy(panel.levels(mu, n))
        metrics = diagnose(y, torch.from_numpy(panel.ric(raw)))
        # Group membership is fixed by the published data, including for CPU replay.
        shift = float(r['reach_max_pelvis_shift_mm'])
        rows.append(dict(panel=p, motion_id=mid, frames=n, published_max_shift_mm=shift,
                         ref_speed_m_s=float(r['gt_root_speed_m_s']),
                         replay_abs_diff_xz=abs(metrics['final_xz']-float(r['rootvel'])),
                         replay_abs_diff_y=abs(metrics['final_y']-float(r['rootvel_y_cm_s'])),
                         **metrics))
    by_group = []
    for p, expected in [('primary', 128), ('secondary', 45)]:
        sub = [r for r in rows if r['panel']==p]
        assert len(sub) == len({r['motion_id'] for r in sub}) == expected
        for name, a in [('all', sub), ('max_shift_le_5cm', [r for r in sub if r['published_max_shift_mm']<=50]),
                        ('max_shift_gt_5cm', [r for r in sub if r['published_max_shift_mm']>50])]:
            means = {k: float(np.mean([r[k] for r in a])) for k in a[0] if k not in ('panel','motion_id')}
            by_group.append(dict(panel=p, group=name, clips=len(a), **means))
            print(p, name, len(a), 'mean horizontal / vertical RMSE in cm/s')
            for key in ('proposed','filtered','final','no_filter_projected','reference_ankles','reference_pelvis','reference_both'):
                print(f"  {key:22s} {means[key+'_xz']:8.4f} {means[key+'_y']:8.4f}")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out/'per_clip.csv', rows)
    write(args.out/'group_means.csv', by_group)
    for axis in ['xz','y']:
        err = max(r['replay_abs_diff_'+axis] for r in rows)
        print('Maximum absolute replay discrepancy', axis, err, 'cm/s')
    print('Total frames with ankle span capped', sum(r['cap_frames'] for r in rows))
    print('Inspect replay discrepancies before interpreting differences. Output', args.out)


if __name__ == '__main__':
    main()
