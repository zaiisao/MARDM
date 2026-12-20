"""Train-only likelihood calibration, no neural-network updates.
Run from Arm C branch worktree: python research/likelihood_calibration_validation/calibrate_on_server.py --repo .
Requires exact cache and checkpoint specified below. Records fitted alternatives and
validation results with both frozen posterior and factor-withheld responsibilities.
Do not promote a candidate or access the official test split with this script.

Minimal runtime compatibility patches vs. attached script (math 100% identical):
  - hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() for Python 3.10 compatibility
  - data.get('sources') or sorted({m['src'] for m in data['motions']})
  - saves val_arrays_for_plots.npz for empirical density overlay & Q-Q plots
"""
import argparse, json, hashlib, math, sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
from scipy.stats import norm, t

NU = 3.0
S = {
    'air_height_mean': .12672114372253418,
    'air_height_sd': .07805517315864563,
    'contact_height_sd': .020287618041038513,
    'flat_pitch_sd': .0940244197845459,
    'other_pitch_mean': -.5634639263153076,
    'other_pitch_sd': .3225632309913635,
    'stick_speed_sd': .032643504440784454,
    'slide_speed_sd': .20922277867794037,
    'free_speed_sd': .6380796432495117,
}
MH = S['air_height_mean']; SH = S['air_height_sd']; SV = S['free_speed_sd']
CK_SHA = '726e699f5e23e5a8f82e4930884eb3e77be00cd4065241e2380e8c980c3ed51a'
L = math.sqrt(math.pi / 2)
R = math.sqrt(NU + 1) * math.sqrt(math.pi) * math.exp(gammaln(NU / 2) - gammaln((NU + 1) / 2)) / 2


def air_log(h, kind, par):
    if kind == 'gaussian':
        return norm.logpdf(h, par['mu'], par['sd'])
    z = (h - MH) / np.where(h <= MH, SH, par['right_local_sd'])
    return -np.where(z <= 0, .5 * z * z, (NU + 1) / 2 * np.log1p(z * z / (NU + 1))) - np.log(SH * L + par['right_local_sd'] * R)


def air_cdf(h, kind, par):
    if kind == 'gaussian':
        return norm.cdf(h, par['mu'], par['sd'])
    sr = par['right_local_sd']; Z = SH * L + sr * R; z = (h - MH) / np.where(h <= MH, SH, sr)
    return np.where(z <= 0, 2 * SH * L * norm.cdf(z) / Z, (SH * L + 2 * sr * R * (t.cdf(z / np.sqrt((NU + 1) / NU), NU) - .5)) / Z)


def free_log(r, kind, par):
    if kind == 'gaussian':
        s = par['sd']; return -.5 * (r / s) ** 2 - np.log(2 * np.pi * s * s)
    s = par['local_sd']; return -(NU + 2) / 2 * np.log1p((r / s) ** 2 / (NU + 2)) - np.log(2 * np.pi * s * s * (NU + 2) / NU)


def free_cdf(r, kind, par):
    if kind == 'gaussian':
        return -np.expm1(-.5 * (r / par['sd']) ** 2)
    return 1 - (1 + (r / par['local_sd']) ** 2 / (NU + 2)) ** (-NU / 2)


BASE = {'height': {'gaussian': {'mu': MH, 'sd': SH}}, 'free': {'gaussian': {'sd': SV}}}


def fit(x, w, which):
    w = w / w.sum()
    if which == 'height':
        mu = max(0., float(np.dot(w, x))); sd = max(.005, float(np.sqrt(np.dot(w, (x - mu) ** 2))))
        fn = lambda z: -np.dot(w, air_log(x, 'robust', {'right_local_sd': np.exp(z)}))
        res = minimize_scalar(fn, bounds=(np.log(.005), np.log(2.0)), method='bounded')
        assert res.success
        return {'gaussian': {'mu': mu, 'sd': sd}, 'robust': {'mu': MH, 'left_sd': SH, 'right_local_sd': float(np.exp(res.x)), 'df': NU}}
    sd = max(S['slide_speed_sd'], float(np.sqrt(np.dot(w, x * x) / 2)))
    fn = lambda z: -np.dot(w, free_log(x, 'robust', {'local_sd': np.exp(z)}))
    res = minimize_scalar(fn, bounds=(np.log(S['slide_speed_sd']), np.log(10.0)), method='bounded')
    assert res.success
    return {'gaussian': {'sd': sd}, 'robust': {'local_sd': float(np.exp(res.x)), 'df': NU}}


def evaluate(x, w, which, kind, par):
    w = w / w.sum()
    ll = (air_log if which == 'height' else free_log)(x, kind, par)
    cdf = (air_cdf if which == 'height' else free_cdf)(x, kind, par)
    inside = (cdf >= .022750132) & (cdf <= .977249868) if which == 'height' else cdf <= .954499736
    return {'nll': float(-np.dot(w, ll)), 'coverage95_45': float(w[inside].sum()), 'mean_observed': float(np.dot(w, x))}


def verify_math():
    from scipy.integrate import quad
    for s in [.02, .08, .2, .7, 1.5]:
        p = {'right_local_sd': s}
        assert abs(quad(lambda h: np.exp(air_log(h, 'robust', p)), -np.inf, MH)[0] + quad(lambda h: np.exp(air_log(h, 'robust', p)), MH, np.inf)[0] - 1) < 1e-7
        p = {'local_sd': s}
        assert abs(quad(lambda r: np.exp(free_log(r, 'robust', p)) * 2 * np.pi * r, 0, np.inf)[0] - 1) < 1e-7
    rng = np.random.default_rng(3407); x = rng.normal(MH, SH, 50000); r = np.linalg.norm(rng.normal(0, SV, (50000, 2)), axis=-1)
    for v, k in [(x, 'height'), (r, 'free')]:
        w = np.ones_like(v); a = fit(v, w, k); assert np.isfinite(evaluate(v, w, k, 'robust', a['robust'])['nll'])


def extraction(data, model, embs, device, batch_size):
    import torch
    from research.full_dataset_contact_training.train_full import build_length_buckets, collate_batch
    from research.region_balanced_contact_training.chain_fast import marginals
    from models.foot_contact.geometry import support_point_positions, foot_frame, flat_ankle_to_toe_angle, FPS
    from models.foot_contact.semantics import classify_contact_transitions, FREE
    from collections import Counter

    entries = []; source_counts = Counter(m['src'] for m in data['motions'])
    for mi, (m, pairs) in enumerate(zip(data['motions'], data['pairs'])):
        cid, a, b, _, _ = max(pairs, key=lambda p: p[2] - p[1])
        if b - a >= 2:
            entries.extend([(mi, side, cid, a, b, b - a) for side in (0, 1)])
    batches = build_length_buckets(entries, batch_size, seed=0)
    out = {k: [] for k in ['height_x', 'height_teacher', 'height_withheld', 'free_x', 'free_teacher', 'free_withheld']}
    ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=device)
    st = torch.arange(7, device=device)
    tc = classify_contact_transitions(st[:, None], st[None, :])
    free_mask = tc == FREE
    with torch.no_grad():
        for i, bidx in enumerate(batches):
            ank, toe, lens, side, txt = collate_batch(data['motions'], embs, entries, bidx, device)
            g = model.smpl_mean[side]; B, T = ank.shape[:2]
            valid = torch.arange(T, device=device)[None] < lens[:, None]; ve = valid[:, 1:]
            a = torch.where(valid[..., None], ank, 0); safe = torch.zeros_like(a); safe[..., 0] = 1
            to = torch.where(valid[..., None], toe, safe)
            pts = support_point_positions(a, to, g)
            h = pts[..., 1][:, :, ids]
            _, _, _, p = foot_frame(a, to); flat = flat_ankle_to_toe_angle(g)
            pmean = torch.where(((st == 1) | (st == 2))[None, None, :], flat[:, None, None], S['other_pitch_mean'])
            psd = torch.where((st == 1) | (st == 2), S['flat_pitch_sd'], S['other_pitch_sd'])
            pll = (-.5 * ((p - pmean) / psd) ** 2 - psd.log() - .5 * math.log(2 * math.pi)) * valid[..., None]
            frame, edge = model.compatibility(ank, toe, g, lens); pi, me = model.contact_prior(txt, g, side, T)
            gm, xi = marginals(pi, frame, me + edge, lens)
            gh, _ = marginals(pi, pll, me + edge, lens)
            _, xv = marginals(pi, frame, me, lens)
            ww = torch.tensor([1 / source_counts[data['motions'][entries[j][0]]['src']] for j in bidx], device=device)
            out['height_x'].append(h[..., 0][valid].cpu().numpy())
            out['height_teacher'].append((gm[..., 0] * ww[:, None])[valid].cpu().numpy())
            out['height_withheld'].append((gh[..., 0] * ww[:, None])[valid].cpu().numpy())
            sp = (pts[:, 1:] - pts[:, :-1])[..., [0, 2]].norm(dim=-1) * FPS
            wt = (xi * free_mask).sum(-2); wv = (xv * free_mask).sum(-2)
            out['free_x'].append(sp[..., 1:][ve].cpu().numpy().ravel())

            def combine(w):
                z = torch.stack((w[..., :5].sum(-1), w[..., 5:].sum(-1)), dim=-1) * ww[:, None, None]
                return z[ve].cpu().numpy().ravel()

            out['free_teacher'].append(combine(wt)); out['free_withheld'].append(combine(wv))
            if i % 100 == 0:
                print('batch', i, '/', len(batches), flush=True)
    return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}, len(entries)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--cache', type=Path, default=Path('/disk3/jaehoon/full_dataset_contact_20261221'))
    p.add_argument('--checkpoint', type=Path, default=Path('/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage1_best_3407.pt'))
    p.add_argument('--output', type=Path, default=Path('research/likelihood_calibration_validation/calibration_train_val'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    verify_math()
    if a.self_test:
        print('normalized densities and fitting self-test passed'); return
    sys.path.insert(0, str(a.repo.resolve()))
    import torch
    from research.full_dataset_contact_training.eval_compare import load_config_a
    from research.fixed_geometry_contact.models_abc import load_smpl_buffers

    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(); assert sha == CK_SHA, (sha, CK_SHA)
    mean, cov, _, _ = load_smpl_buffers(); model = load_config_a(a.checkpoint, mean, cov, a.device)
    for k, v in model.scales().items():
        assert abs(float(v) - S[k]) < 1e-7, (k, float(v), S[k])
    model.requires_grad_(False); a.output.mkdir(parents=True, exist_ok=True)
    emb = torch.load(a.cache / 'caption_embs.pt', map_location='cpu', weights_only=False)['text_embs_fp16']
    result = {
        'checkpoint_sha256': sha,
        'method': 'train-only weighted MLE; official val evaluation; no test or pressure data; teacher/withheld weights reported separately',
        'splits': {}, 'fit': {}, 'validation': {},
    }
    source_sets = {}
    for sp in ['train', 'val']:
        data = torch.load(a.cache / f'{sp}_data.pt', map_location='cpu', weights_only=False)
        srcs = data.get('sources')
        if srcs is None:
            srcs = sorted({m['src'] for m in data['motions']})
        source_sets[sp] = set(srcs)
        if sp == 'val':
            assert not (source_sets['train'] & source_sets['val'])
        xx, n = extraction(data, model, emb, a.device, a.batch_size)
        result['splits'][sp] = {
            'motion_entries': len(data['motions']), 'sources': len(srcs), 'foot_entries': n,
            'sum_weights': {k: float(v.sum()) for k, v in xx.items() if not k.endswith('_x')},
        }
        if sp == 'train':
            for which in ['height', 'free']:
                result['fit'][which] = {m: fit(xx[which + '_x'], xx[which + '_' + m], which) for m in ['teacher', 'withheld']}
            (a.output / 'fitted_train.json').write_text(json.dumps(result, indent=2))
        else:
            for which in ['height', 'free']:
                o = {}
                for scheme in ['teacher', 'withheld']:
                    x = xx[which + '_x']; w = xx[which + '_' + scheme]
                    o[scheme] = {'frozen': evaluate(x, w, which, 'gaussian', BASE[which]['gaussian'])}
                    for trained_on, params in result['fit'][which].items():
                        for kind, par in params.items():
                            o[scheme][trained_on + '_' + kind] = evaluate(x, w, which, kind, par)
                result['validation'][which] = o
            np.savez_compressed('/disk3/jaehoon/likelihood_calib_val_arrays.npz', **xx)
        del data, xx
        print(sp, result['splits'][sp], flush=True)
    (a.output / 'train_val_results.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
