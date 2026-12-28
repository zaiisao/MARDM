"""One-step counterfactual c_PIDM audit; all optimizer updates are discarded.

This imports the existing Arm C objective/sampler and the existing localized
contact intervention/evaluator. It does not launch a training loop or write a
model checkpoint. Output should live on the research server.
"""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research/mar-differentiable-feasibility'))
sys.path.insert(0, str(ROOT / 'research/human-rewrite-gradient-conflict'))
sys.path.insert(0, str(ROOT / 'research/mature-human-rewrite-continuation'))
import run as runner
import mar_probe

C0 = 0.0003890523122530724
MULTIPLIERS = (0., .001, .003, .01, .03, .1, .3, 1.)
GROUPS = {
    'contact_embedding': lambda n: 'physical_embed' in n,
    'diffusion_mlp': lambda n: 'DiffMLPs' in n,
    'mar_transformer': lambda n: 'MARTransformer' in n,
    'pose_embedding': lambda n: 'input_process.poseEmbedding' in n,
}
INTERVENTION_LOCATIONS = ('target_interior', 'target_boundary', 'target_outside',
                         'opposite_interior', 'root_interior', 'root_boundary', 'root_outside')
STUDENT_NU = 3.0


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ckpt_for(root, step):
    p = Path(root) / f'step_{step:04d}.pt'
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def next_batch_indices(ds, ck, next_step, replicate=0):
    if replicate:
        return np.random.default_rng(6407 + replicate).choice(len(ds), 64, replace=False)
    epoch, offset = int(ck['epoch']), int(ck['offset'])
    order_seed = 3407 if epoch == 0 else 3407 + epoch - 1
    order = np.random.default_rng(order_seed).permutation(len(ds))
    if offset + 64 > len(ds):
        order = np.random.default_rng(3407 + epoch).permutation(len(ds))
        offset = 0
    return order[offset:offset + 64]


def norms_and_pairs(rec, phys, names, alpha):
    groups = {'global': list(range(len(names)))}
    for group, predicate in GROUPS.items():
        groups[group] = [i for i, name in enumerate(names) if predicate(name)]
    out = {}
    for group, ids in groups.items():
        r2 = p2 = dot = t2 = 0.
        for i in ids:
            r, p = rec[i], phys[i]
            if r is not None: r2 += float(r.square().sum())
            if p is not None: p2 += float(p.square().sum())
            if r is not None and p is not None: dot += float((r * p).sum())
            if r is not None or p is not None:
                x = (r if r is not None else torch.zeros_like(p)) + alpha * (p if p is not None else torch.zeros_like(r))
                t2 += float(x.double().square().sum())
        nr, np_, nt = r2**.5, p2**.5, t2**.5
        cosine = dot / (nr * np_) if nr and np_ else None
        angle = (float(np.degrees(np.arccos(np.clip((nr*nr + alpha*dot)/(nr*nt),-1,1))))
                 if nr and nt else None)
        out[group] = dict(reconstruction_norm=nr, physics_norm=np_, combined_preclip_norm=nt,
                          physics_to_reconstruction_ratio=np_ / nr if nr else None,
                          gradient_cosine=cosine, combined_vs_reconstruction_angle_deg=angle,
                          _rec_sq=r2,_phys_sq=p2,_dot=dot)
    return out


def combine_gradient_stats(base, alpha):
    out={}
    for group,v in base.items():
        r2,p2,dot=v['_rec_sq'],v['_phys_sq'],v['_dot']
        nr,np_=r2**.5,p2**.5
        nt=max(0.,r2+2*alpha*dot+alpha*alpha*p2)**.5
        out[group]=dict(reconstruction_norm=nr,physics_norm=np_,combined_preclip_norm=nt,
            physics_to_reconstruction_ratio=np_/nr if nr else None,
            gradient_cosine=dot/(nr*np_) if nr and np_ else None,
            combined_vs_reconstruction_angle_deg=(float(np.degrees(np.arccos(np.clip((r2+alpha*dot)/(nr*nt),-1,1))))
                if nr and nt else None),_rec_sq=r2,_phys_sq=p2,_dot=dot)
    return out


def aggregate_delta(delta, reference, names):
    ids_by_group = {'global': list(range(len(names)))}
    for group, predicate in GROUPS.items():
        ids_by_group[group] = [i for i, n in enumerate(names) if predicate(n)]
    result = {}
    for group, ids in ids_by_group.items():
        d2 = r2 = dot = mismatch = denom = 0.
        for i in ids:
            d, r = delta[i], reference[i]
            if d is None or r is None: continue
            d2 += float(d.square().sum()); r2 += float(r.square().sum())
            dot += float((d * r).sum())
            mismatch += int((torch.sign(d) != torch.sign(r)).sum())
            denom += d.numel()
        nd, nr = d2**.5, r2**.5
        result[group] = dict(update_norm=nd, update_cosine_to_reconstruction_only=dot/(nd*nr) if nd and nr else None,
                             relative_update_difference=(sum(float((delta[i]-reference[i]).square().sum())
                                 for i in ids if delta[i] is not None and reference[i] is not None)**.5 / nr) if nr else None,
                             update_sign_mismatch_fraction=mismatch/denom if denom else None)
    return result


def model_motion(model, ae, captions, lengths, geometry, states, mean, std, seed):
    device = next(model.parameters()).device
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        z = model.generate(captions, torch.as_tensor(lengths // 4, device=device), 18, 1.,
                           geometry=torch.as_tensor(geometry, device=device, dtype=torch.float32),
                           contact_states=torch.as_tensor(states, device=device, dtype=torch.long), temperature=1.)
        ric = ae.decode(z).float() * std + mean
        world = runner.recover_from_ric(ric, 22).cpu().numpy()
    target = 196
    if world.shape[1] < target:
        world = np.pad(world, ((0,0),(0,target-world.shape[1]),(0,0),(0,0)), mode='edge')
    return world


def panel_npz(path, world, base):
    np.savez_compressed(path, world=world, gt_world=base['gt_world'], states=base['states'],
                        geometry=base['geometry'], lengths=base['lengths'], captions=base['captions'])


def gradient_norm(grads):
    return sum(float(g.double().square().sum()) for g in grads if g is not None) ** .5


def gradient_cosine(left, right):
    dot = left2 = right2 = 0.
    for a, b in zip(left, right):
        if a is None and b is None: continue
        if a is None: a = torch.zeros_like(b)
        if b is None: b = torch.zeros_like(a)
        dot += float((a.double() * b.double()).sum())
        left2 += float(a.double().square().sum())
        right2 += float(b.double().square().sum())
    return dot / (left2 * right2) ** .5 if left2 and right2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--updates', default='0,10,25,50,100',
                    help='comma-separated saved checkpoint updates to process independently')
    ap.add_argument('--replicate', type=int, default=0,
                    help='independent training batch/noise realization; zero exactly reproduces the original step-1 stream')
    ap.add_argument('--panel-dir', type=Path, default=Path('/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/contact_panels'))
    ap.add_argument('--skip-motion', action='store_true', help='gradient/optimizer-only diagnostic')
    ap.add_argument('--student-replay', action='store_true',
                    help='compare R/G/norm-matched-G/Student-t at the common update-0 state')
    ap.add_argument('--component-replay', action='store_true',
                    help='also isolate Student velocity-only and non-velocity one-step candidates')
    ap.add_argument('--projection-replay', action='store_true',
                    help='split velocity-only gradients between physical_embed and shared generator weights')
    args = ap.parse_args()
    args.updates = tuple(int(x) for x in args.updates.split(','))
    if not args.updates or any(x not in (0,10,25,50,100) for x in args.updates):
        ap.error('--updates must contain a subset of 0,10,25,50,100')
    if args.replicate < 0: ap.error('--replicate must be nonnegative')
    if args.student_replay and args.updates != (0,):
        ap.error('--student-replay is defined only at the common update-0 checkpoint')
    if args.component_replay and not args.student_replay:
        ap.error('--component-replay requires --student-replay')
    if args.projection_replay and not args.component_replay:
        ap.error('--projection-replay requires --component-replay')
    device = torch.device(args.device)
    torch.cuda.set_device(device); torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    args.out.mkdir(parents=True, exist_ok=True)
    normalizer = runner.NORMALIZER
    mean_np = np.load(normalizer/'Mean.npy').astype('float32')
    std_np = np.load(normalizer/'Std.npy').astype('float32')
    mean, std = torch.as_tensor(mean_np, device=device), torch.as_tensor(std_np, device=device)
    train = runner.dataset('train', mean_np, std_np)
    panel_path = args.panel_dir/'panel_A2_2000.npz'
    with np.load(panel_path, allow_pickle=False) as f:
        panel = {k: f[k].copy() for k in f.files}
    posterior_path=args.panel_dir/'posterior_plans_2000.npz'
    with np.load(posterior_path,allow_pickle=False) as f:
        posterior_states=f['states'].copy(); posterior_geometry=f['geometry'].copy()
    import controlled_contact_generation as cc
    idx = np.asarray(cc.INDICES, dtype=int)
    captions = panel['captions'][idx].tolist()
    lengths = panel['lengths'][idx].astype(np.int64)
    original_states = posterior_states[idx].astype(np.int64)
    geometry = posterior_geometry[idx].astype(np.float32)
    if not np.array_equal(panel['states'][idx],original_states) or not np.array_equal(panel['geometry'][idx],geometry):
        raise RuntimeError('selected A2 panel and saved posterior plans do not match')
    localized_states, episodes = cc.choose_local_episodes(original_states, lengths)
    panel_base = dict(gt_world=panel['gt_world'][idx], states=original_states, geometry=geometry,
                      lengths=lengths, captions=np.asarray(captions, dtype='U'))

    rows, motion_metrics, intervention_rows = [], [], []
    checkpoint_summary = []
    for prior_step in args.updates:
        ck_path = ckpt_for(args.checkpoint_dir, prior_step)
        ck = torch.load(str(ck_path), map_location='cpu', weights_only=False, mmap=True)
        model, ae, post, prior = mar_probe.load_models(ck_path, 'raw', device, load_clip=True)
        model.train(); model.clip_model.eval()
        # Keep the runner's complete parameter group, including frozen CLIP
        # parameters; optimizer state dicts are positional over that group.
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(.9,.99), weight_decay=0.)
        optimizer.load_state_dict(ck['opt_mardm'])
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50000], gamma=.1)
        scheduler.load_state_dict(ck['scheduler'])
        step = prior_step + 1
        stochastic_step = step + 100000 * args.replicate
        ix = next_batch_indices(train, ck, step, args.replicate)
        batch = runner.batch_at(train, ix, 100000 + stochastic_step, device)
        recon, conditioning, times = runner.objective(model, ae, post, batch, mean, std, C0,
                                                       200000 + stochastic_step, generated=True)
        recon.backward()
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        names = [n for n,p in params]
        rec_grads = [None if p.grad is None else p.grad.detach().cpu().clone() for n,p in params]
        optimizer.zero_grad(set_to_none=True)
        del recon
        terms, micro_indices, token_predictions, net_calls = runner.generated_physics(
            model, ae, post, batch, conditioning, mean, std,
            float(1/torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,
                                              dtype=torch.float64)).reciprocal().mean()), C0, stochastic_step, 8)
        physics = sum(terms.values()); physics.backward()
        frozen_models_clean = (not any(p.grad is not None for p in ae.parameters()) and
                               not any(p.grad is not None for p in post.parameters()) and
                               not any(p.grad is not None for p in prior.parameters()))
        if not frozen_models_clean:
            raise RuntimeError('a frozen AE/contact module received parameter gradients')
        phys_grads = [None if p.grad is None else p.grad.detach().cpu().clone() for n,p in params]
        optimizer.zero_grad(set_to_none=True)
        base_gradient_stats = norms_and_pairs(rec_grads, phys_grads, names, 0.)
        student_grads = None
        student_velocity_grads = None
        student_nonvelocity_grads = None
        student_terms_values = None
        student_norm_match = None
        student_gaussian_cosines = {}
        direct_scale_error = None
        if args.student_replay:
            student_terms, student_micro_indices, student_tokens, student_calls = runner.generated_physics(
                model, ae, post, batch, conditioning, mean, std,
                float(1/torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,
                                                  dtype=torch.float64)).reciprocal().mean()),
                C0, stochastic_step, 8, student_velocity_nu=STUDENT_NU)
            if student_micro_indices != micro_indices or student_tokens != token_predictions or student_calls != net_calls:
                raise RuntimeError('Gaussian and Student replay did not use the same selected rollout shape')
            for component in ('height', 'pitch', 'penetration'):
                if not torch.equal(terms[component].detach(), student_terms[component].detach()):
                    raise RuntimeError(f'Student replay changed non-velocity component {component}')
            if not all(bool(torch.isfinite(v).all()) for v in student_terms.values()):
                raise RuntimeError('Student physical components contain nonfinite values')
            gaussian_values = {k: float(v.detach()) for k, v in terms.items()}
            student_terms_values = {k: float(v.detach()) for k, v in student_terms.items()}
            if args.component_replay:
                pvalues = tuple(p for _,p in params)
                velocity = torch.autograd.grad(student_terms['velocity'], pvalues,
                                               retain_graph=True, allow_unused=True)
                nonvelocity = torch.autograd.grad(student_terms['height'] + student_terms['pitch'] +
                                                  student_terms['penetration'], pvalues,
                                                  retain_graph=False, allow_unused=True)
                student_velocity_grads = [None if g is None else g.detach().cpu().clone() for g in velocity]
                student_nonvelocity_grads = [None if g is None else g.detach().cpu().clone() for g in nonvelocity]
                student_grads = [None if a is None and b is None else
                                 (torch.zeros_like(b) if a is None else a) +
                                 (torch.zeros_like(a) if b is None else b)
                                 for a,b in zip(student_velocity_grads,student_nonvelocity_grads)]
            else:
                sum(student_terms.values()).backward()
                student_grads = [None if p.grad is None else p.grad.detach().cpu().clone() for n,p in params]
            optimizer.zero_grad(set_to_none=True)
            if (any(p.grad is not None for p in ae.parameters()) or
                any(p.grad is not None for p in post.parameters()) or
                any(p.grad is not None for p in prior.parameters())):
                raise RuntimeError('a frozen AE/contact module received Student parameter gradients')
            gaussian_norm, student_norm = gradient_norm(phys_grads), gradient_norm(student_grads)
            if not all(np.isfinite(x) and x > 0 for x in (gaussian_norm, student_norm)):
                raise RuntimeError('Gaussian or Student physical gradient is nonfinite or zero')
            student_norm_match = student_norm / gaussian_norm
            if abs(student_norm_match * gaussian_norm - student_norm) / student_norm > 1e-7:
                raise RuntimeError('Gaussian norm-matched physics gradient check failed')
            student_gaussian_cosines['global'] = gradient_cosine(phys_grads, student_grads)
            for group, predicate in GROUPS.items():
                ids = [i for i, name in enumerate(names) if predicate(name)]
                student_gaussian_cosines[group] = gradient_cosine(
                    [phys_grads[i] for i in ids], [student_grads[i] for i in ids])
        timestep_values = times.detach().cpu().tolist()
        timestep_hash = hashlib.sha256(times.detach().cpu().numpy().tobytes()).hexdigest()
        if prior_step == 0 and args.replicate == 0 and not args.student_replay:
            # Direct full-generation derivative at one nontrivial multiplier.
            direct_terms, _, _, _ = runner.generated_physics(model, ae, post, batch, conditioning, mean, std,
                float(1/torch.exp(torch.as_tensor(model.DiffMLPs.train_diffusion.posterior_log_variance_clipped,
                                                  dtype=torch.float64)).reciprocal().mean()), C0*.1, step, 8)
            sum(direct_terms.values()).backward()
            direct = [None if p.grad is None else p.grad.detach().cpu().clone() for n,p in params]
            error_sq = direct_sq = 0.
            parameter_errors = []
            for d,g in zip(direct, phys_grads):
                if d is not None and g is not None:
                    error_sq += float((d-.1*g).square().sum())
                    direct_sq += float(d.square().sum())
                    parameter_errors.append(float((d-.1*g).norm()/d.norm().clamp_min(1e-12)))
            direct_scale_error = dict(global_relative_error=(error_sq**.5/direct_sq**.5 if direct_sq else None),
                                      max_parameter_relative_error=max(parameter_errors) if parameter_errors else None)
            optimizer.zero_grad(set_to_none=True)
            del direct_terms, direct
        else:
            direct_scale_error = None
        del physics, terms, conditioning, times

        base_state = {n:p.detach().cpu().clone() for n,p in params}
        base_opt = ck['opt_mardm']
        base_sched = ck['scheduler']
        base_delta = None
        matched_gaussian_delta = None
        candidate_worlds = {}
        metrics_by_candidate = {}
        group_rows = {}
        if args.student_replay:
            candidate_specs = [('R', 0.0, phys_grads), ('G', 1.0, phys_grads),
                               ('M', student_norm_match, phys_grads), ('T', 1.0, student_grads)]
            if args.component_replay:
                candidate_specs.extend([('V', 1.0, student_velocity_grads),
                                        ('N', 1.0, student_nonvelocity_grads)])
            if args.projection_replay:
                projection = [g if 'physical_embed' in name else None
                              for (name,_),g in zip(params,student_velocity_grads)]
                shared = [g if 'physical_embed' not in name else None
                          for (name,_),g in zip(params,student_velocity_grads)]
                candidate_specs.extend([('P',1.0,projection),('S',1.0,shared)])
        else:
            candidate_specs = [(str(a), a, phys_grads) for a in MULTIPLIERS]
        if not args.skip_motion:
            model.eval()
            eval_dir=args.out/f'nine_u{prior_step:04d}_unchanged'; eval_dir.mkdir(parents=True,exist_ok=True)
            original_pilot = runner.generate(model, ae, prior, mean, std, prior_step, device, eval_dir)
            for r in original_pilot:
                motion_metrics.append(dict(checkpoint_update=prior_step, multiplier='unchanged', **r))
            if prior_step == 0 and not args.component_replay:
                for seed in cc.SEEDS:
                    worlds = {}
                    for condition, states in (('original',original_states),('localized',localized_states)):
                        worlds[condition]=model_motion(model,ae,captions,lengths,geometry,states,mean,std,seed)
                    for condition,states in (('original',original_states),('localized',localized_states)):
                        for location in INTERVENTION_LOCATIONS:
                            ms=cc.localized_motion_metrics(worlds[condition],states,geometry,lengths,episodes,location)
                            for source,(episode,m) in enumerate(zip(episodes,ms)):
                                intervention_rows.append(dict(checkpoint_update=prior_step,multiplier='unchanged',
                                    panel_index=int(idx[source]),seed=int(seed),condition=condition,location=location,
                                    target_foot=('left','right')[episode['side']],direction=episode['direction'],**m))
                    panel_npz(args.out/f'perfoot_u0000_initial_seed{seed}.npz',worlds['original'],panel_base)
            elif prior_step == 0:
                for seed in cc.SEEDS:
                    world=model_motion(model,ae,captions,lengths,geometry,original_states,mean,std,seed)
                    panel_npz(args.out/f'perfoot_u0000_initial_seed{seed}.npz',world,panel_base)
        for label, alpha, candidate_phys_grads in candidate_specs:
            with torch.no_grad():
                for n,p in params: p.copy_(base_state[n].to(device))
            optimizer.load_state_dict(copy.deepcopy(base_opt))
            scheduler.load_state_dict(copy.deepcopy(base_sched))
            optimizer.zero_grad(set_to_none=True)
            for i,(name,p) in enumerate(params):
                rg, pg = rec_grads[i], candidate_phys_grads[i]
                if rg is None and pg is None: p.grad=None
                else:
                    if rg is None: rg=torch.zeros_like(pg)
                    if pg is None: pg=torch.zeros_like(rg)
                    p.grad=(rg + float(alpha)*pg).to(device, non_blocking=True)
            gdiag = norms_and_pairs(rec_grads, candidate_phys_grads, names, float(alpha))
            preclip = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            clip_scale = min(1., 1./float(preclip)) if float(preclip)>0 else 1.
            optimizer.step(); scheduler.step()
            delta = [None if p.grad is None else p.detach().cpu()-base_state[n] for n,p in params]
            if alpha == 0.: base_delta = [None if d is None else d.clone() for d in delta]
            update_diag = aggregate_delta(delta, base_delta if base_delta is not None else [torch.zeros_like(x) if x is not None else None for x in delta], names)
            if label == 'M':
                matched_gaussian_delta = [None if d is None else d.clone() for d in delta]
            matched_update_diag = (aggregate_delta(delta, matched_gaussian_delta, names)
                                   if label == 'T' and matched_gaussian_delta is not None else {})
            record = dict(checkpoint_update=prior_step, replicate=args.replicate, optimizer_step=prior_step,
                          counterfactual_update=prior_step + 1,
                          candidate=label, candidate_multiplier=float(alpha),
                          c_pidm=float(C0 if label == 'T' else alpha*C0),
                          batch_sha256=batch[3], batch_indices=ix.tolist(),
                          timestep_sha256=timestep_hash,
                          gaussian_physics_norm=gradient_norm(phys_grads),
                          student_physics_norm=(gradient_norm(student_grads) if student_grads is not None else None),
                          student_norm_match_alpha=student_norm_match,
                          student_terms=student_terms_values if label == 'T' else None,
                          gaussian_terms=gaussian_values if args.student_replay else None,
                          physics_micro_indices=micro_indices, physics_token_predictions=token_predictions,
                          physics_diffusion_network_calls=net_calls, direct_derivative_scale_error=direct_scale_error,
                          clipping_scale=float(clip_scale), scheduler_lr=float(optimizer.param_groups[0]['lr']))
            for group in gdiag:
                record.update({f'{group}_{k}':v for k,v in gdiag[group].items() if not k.startswith('_')})
                record.update({f'{group}_{k}':v for k,v in update_diag[group].items()})
                record[f'{group}_weighted_physics_gradient_norm'] = float(alpha) * gdiag[group]['physics_norm']
                record[f'{group}_weighted_physics_to_reconstruction_ratio'] = (
                    float(alpha) * gdiag[group]['physics_to_reconstruction_ratio']
                    if gdiag[group]['physics_to_reconstruction_ratio'] is not None else None)
                if args.student_replay:
                    record[f'{group}_student_vs_gaussian_gradient_cosine'] = student_gaussian_cosines.get(group)
                if group in matched_update_diag:
                    record.update({f'{group}_student_vs_matched_gaussian_{k}':v
                                   for k,v in matched_update_diag[group].items()})
            record['actual_global_preclip_norm'] = float(preclip)
            rows.append(record); group_rows[label]=record
            motion_labels = ('P','S') if args.projection_replay else (('V','N') if args.component_replay else None)
            if not args.skip_motion and (motion_labels is None or label in motion_labels):
                # Deployment-prior prompt panel, same text/length and RNG for every candidate.
                model.eval()
                eval_dir=args.out/f'nine_u{prior_step:04d}_{label}'; eval_dir.mkdir(parents=True,exist_ok=True)
                pilot = runner.generate(model, ae, prior, mean, std, prior_step, device, eval_dir)
                metrics_by_candidate[label] = pilot
                for i,r in enumerate(pilot):
                    motion_metrics.append(dict(checkpoint_update=prior_step, multiplier=label, **r))
                # Existing localized contact counterfactual: same posterior-plan panel, geometry,
                # selected episode, and common stochastic seeds for all coefficient candidates.
                if prior_step == 0:
                    for seed in cc.SEEDS:
                        worlds={}
                        for condition, states in (('original',original_states),('localized',localized_states)):
                            worlds[condition]=model_motion(model,ae,captions,lengths,geometry,states,mean,std,seed)
                        for condition,states in (('original',original_states),('localized',localized_states)):
                            for location in INTERVENTION_LOCATIONS:
                                ms=cc.localized_motion_metrics(worlds[condition],states,geometry,lengths,episodes,location)
                                for source,(episode,m) in enumerate(zip(episodes,ms)):
                                    intervention_rows.append(dict(checkpoint_update=prior_step,multiplier=label,
                                        panel_index=int(idx[source]),seed=int(seed),condition=condition,location=location,
                                        target_foot=('left','right')[episode['side']],direction=episode['direction'],**m))
                        # Save actual generated motions for the existing per-foot evaluator.
                        dest=args.out/f'perfoot_u0000_{label}_seed{seed}.npz'
                        panel_npz(dest,worlds['original'],panel_base)
            del delta
        reproduction = None
        if prior_step == 0 and args.replicate == 0:
            log_path = args.checkpoint_dir/'training.jsonl'
            if log_path.is_file():
                actual = next((json.loads(line) for line in log_path.read_text().splitlines()
                               if json.loads(line).get('step') == 1), None)
                ours = group_rows['G' if args.student_replay else '1.0']
                if actual is not None:
                    rel = abs(ours['actual_global_preclip_norm']-actual['preclip_grad_norm']) / max(abs(actual['preclip_grad_norm']),1e-12)
                    reproduction = dict(batch_sha256_match=ours['batch_sha256']==actual['data_sha256'],
                        timestep_sha256_match=ours['timestep_sha256']==actual['timestep_sha256'],
                        microbatch_indices_match=ours['physics_micro_indices']==actual['physics_micro_indices'],
                        preclip_norm_reproduction_relative_error=rel,
                        actual_run_preclip_norm=actual['preclip_grad_norm'],
                        counterfactual_preclip_norm=ours['actual_global_preclip_norm'])
        checkpoint_summary.append(dict(update=prior_step,checkpoint=str(ck_path),checkpoint_sha256=sha(ck_path),
            optimizer_step=int(ck['opt_mardm']['state'][next(iter(ck['opt_mardm']['state']))]['step']) if ck['opt_mardm']['state'] else 0,
            training_batch_indices=ix.tolist(),training_batch_sha256=batch[3],
            timestep_values=timestep_values,
            all_optimizer_candidates_restored=True, direct_scale_error=direct_scale_error,
            frozen_models_received_no_parameter_gradients=frozen_models_clean,
            actual_first_update_reproduction=reproduction))
        del ck, model, ae, post, prior, optimizer, scheduler, rec_grads, phys_grads
        torch.cuda.empty_cache()

    # Compare update-0 generated prescribed-contact panels with both unchanged and
    # one-step reconstruction-only outputs via the established per-foot evaluator.
    if not args.skip_motion and 0 in args.updates:
        evaluator=ROOT/'research/mature-human-rewrite-continuation/per_foot_prescribed.py'
        recon_label = 'R' if args.student_replay else '0.0'
        for label, alpha, _ in candidate_specs:
            if args.projection_replay and label not in ('P','S'): continue
            if args.component_replay and not args.projection_replay and label not in ('V','N'): continue
            for seed in (2026121501,2026121502):
                base=args.out/f'perfoot_u0000_initial_seed{seed}.npz'
                rec=args.out/f'perfoot_u0000_{recon_label}_seed{seed}.npz'
                cand=args.out/f'perfoot_u0000_{label}_seed{seed}.npz'
                refs=(('vs_initial',base),) if args.component_replay else (('vs_initial',base),('vs_reconstruction_step',rec))
                for reference_label,ref in refs:
                    out=args.out/f'perfoot_u0000_{label}_{reference_label}_seed{seed}'
                    subprocess.run([sys.executable,str(evaluator),str(ref),str(cand),'--out',str(out)],check=True)
    args.out.joinpath('gradient_optimizer.json').write_text(json.dumps(dict(
        source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        c0=C0,multipliers=MULTIPLIERS,student_replay=args.student_replay,student_nu=STUDENT_NU if args.student_replay else None,
        candidate_labels=[x[0] for x in candidate_specs],panel_path=str(panel_path),panel_sha256=sha(panel_path),
        posterior_plan_path=str(posterior_path),posterior_plan_sha256=sha(posterior_path),
        replicate=args.replicate,checkpoints=checkpoint_summary,rows=rows),indent=2)+'\n')
    for path, records in ((args.out/'gradient_optimizer.csv', rows),):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)));w.writeheader();w.writerows(records)
    with (args.out/'nine_prompt_metrics.csv').open('w',newline='') as f:
        if motion_metrics:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in motion_metrics for k in r)));w.writeheader();w.writerows(motion_metrics)
    if motion_metrics:
        mm={(r['checkpoint_update'],str(r['multiplier']),r['prompt']):r for r in motion_metrics}
        per_prompt=[]; motion_summaries=[]
        numeric=[k for k in motion_metrics[0] if k not in ('checkpoint_update','multiplier','prompt','length')]
        for upd in args.updates:
            for candidate_index,(label,alpha,_pg) in enumerate(candidate_specs):
                for reference in ('unchanged','R' if args.student_replay else '0.0'):
                    diffs={key:[] for key in numeric}
                    for prompt in sorted({r['prompt'] for r in motion_metrics if r['checkpoint_update']==upd}):
                        arow=mm.get((upd,label,prompt)); brow=mm.get((upd,reference,prompt))
                        if arow is None or brow is None: continue
                        for metric in numeric:
                            a,b=arow.get(metric),brow.get(metric)
                            if isinstance(a,(int,float)) and isinstance(b,(int,float)):
                                delta=float(a-b); diffs[metric].append(delta)
                                per_prompt.append(dict(checkpoint_update=upd,multiplier=alpha,reference=reference,
                                    prompt=prompt,metric=metric,candidate=float(a),reference_value=float(b),delta=delta))
                    for metric,values in diffs.items():
                        if not values: continue
                        boot=cc.bootstrap(values,83000+upd+candidate_index+len(motion_summaries))
                        motion_summaries.append(dict(checkpoint_update=upd,multiplier=label,reference=reference,
                            metric=metric,paired_prompts=len(values),paired_delta_mean=boot['mean'],
                            ci95_low=boot['ci95'][0],ci95_high=boot['ci95'][1]))
        with (args.out/'paired_motion_per_prompt.csv').open('w',newline='') as f:
            if per_prompt:
                w=csv.DictWriter(f,fieldnames=list(per_prompt[0]));w.writeheader();w.writerows(per_prompt)
        with (args.out/'paired_motion_summary.csv').open('w',newline='') as f:
            if motion_summaries:
                w=csv.DictWriter(f,fieldnames=list(motion_summaries[0]));w.writeheader();w.writerows(motion_summaries)
    with (args.out/'localized_interventions.csv').open('w',newline='') as f:
        if intervention_rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in intervention_rows for k in r)));w.writeheader();w.writerows(intervention_rows)
    if intervention_rows:
        keyed={(r['checkpoint_update'],str(r['multiplier']),r['panel_index'],r['seed'],r['location'],r['condition']):r
               for r in intervention_rows}
        contrasts=[]
        for key,row in list(keyed.items()):
            if row['condition']!='original': continue
            upd,mult,source,seed,location,_=key
            changed=keyed.get((upd,mult,source,seed,location,'localized'))
            if changed is None: continue
            for metric in ('support_horizontal_speed_m_s','ankle_speed_m_s','toe_speed_m_s',
                           'support_height_m','net_support_displacement_m','root_speed_m_s','root_travel_m'):
                a,b=row.get(metric),changed.get(metric)
                if a is not None and b is not None:
                    contrasts.append(dict(checkpoint_update=upd,multiplier=mult,panel_index=source,
                        seed=seed,location=location,direction=row['direction'],metric=metric,
                        original=float(a),localized=float(b),delta=float(b-a)))
        with (args.out/'localized_intervention_contrasts.csv').open('w',newline='') as f:
            if contrasts:
                w=csv.DictWriter(f,fieldnames=list(contrasts[0]));w.writeheader();w.writerows(contrasts)
        summaries=[]
        buckets={}
        for row in contrasts:
            key=(row['checkpoint_update'],row['multiplier'],row['location'],row['direction'],row['metric'])
            buckets.setdefault(key,{}).setdefault(row['panel_index'],[]).append(row['delta'])
        for j,(key,by_source) in enumerate(sorted(buckets.items(),key=lambda kv:str(kv[0]))):
            vals=[float(np.mean(v)) for v in by_source.values()]
            boot=cc.bootstrap(vals,81000+j)
            summaries.append(dict(checkpoint_update=key[0],multiplier=key[1],location=key[2],
                direction=key[3],metric=key[4],eligible_sources=len(vals),
                paired_delta_mean=boot['mean'],ci95_low=boot['ci95'][0],ci95_high=boot['ci95'][1]))
        with (args.out/'localized_intervention_source_bootstrap.csv').open('w',newline='') as f:
            if summaries:
                w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
        responses={}
        for r in contrasts:
            key=(r['checkpoint_update'],str(r['multiplier']),r['panel_index'],r['location'],r['direction'],r['metric'])
            responses.setdefault(key,[]).append(r['delta'])
        response_mean={k:float(np.mean(v)) for k,v in responses.items()}
        intervention_comparisons=[]
        for upd in args.updates:
            candidate_mults=['unchanged']+[label for label,_alpha,_pg in candidate_specs]
            for mult in candidate_mults:
                for ref in ('unchanged','R' if args.student_replay else '0.0'):
                    if mult==ref: continue
                    metrics_keys={(k[3],k[4],k[5]) for k in response_mean if k[0]==upd}
                    for location,direction,metric in metrics_keys:
                        source_delta=[]
                        for source in sorted({k[2] for k in response_mean if k[0]==upd and k[3:]==(location,direction,metric)}):
                            akey=(upd,mult,source,location,direction,metric)
                            bkey=(upd,ref,source,location,direction,metric)
                            if akey in response_mean and bkey in response_mean:
                                source_delta.append(response_mean[akey]-response_mean[bkey])
                        if source_delta:
                            boot=cc.bootstrap(source_delta,84500+upd+len(intervention_comparisons))
                            intervention_comparisons.append(dict(checkpoint_update=upd,multiplier=mult,reference=ref,
                                location=location,direction=direction,metric=metric,paired_sources=len(source_delta),
                                response_delta_mean=boot['mean'],ci95_low=boot['ci95'][0],ci95_high=boot['ci95'][1]))
        with (args.out/'localized_intervention_candidate_comparisons.csv').open('w',newline='') as f:
            if intervention_comparisons:
                w=csv.DictWriter(f,fieldnames=list(intervention_comparisons[0]));w.writeheader();w.writerows(intervention_comparisons)
    print(json.dumps({'checkpoints':checkpoint_summary,'gradient_rows':len(rows),
                      'motion_rows':len(motion_metrics),'intervention_rows':len(intervention_rows)},indent=2))


if __name__ == '__main__':
    main()
