#!/usr/bin/env python3
"""Compare indirect, full, and direct geometry gradients without updates."""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from itertools import combinations
from contextlib import contextmanager

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch
from torch.utils.data import DataLoader
from train_physmard import (load_generator, motion_feet, AE_models,
    physmard_manuscript, P3PosteriorConditioner, joint_parameter_groups,
    joint_posterior_terms, set_joint_trainability, Text2MotionDataset)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextmanager
def fixed_timesteps(timestep, total_steps):
    original = torch.randint
    hits = {'A': 0, 'B': 0}
    def randint(*args, **kwargs):
        result = original(*args, **kwargs)
        caller = Path(sys._getframe(1).f_code.co_filename).name
        high = args[1] if len(args) >= 3 else (args[0] if args else kwargs.get('high'))
        if high == total_steps and caller in ('DiffMLPs.py', 'PhysMARD.py'):
            key = 'A' if caller == 'DiffMLPs.py' else 'B'
            hits[key] += 1
            return torch.full_like(result, timestep)
        return result
    torch.randint = randint
    try:
        yield hits
    finally:
        torch.randint = original


def gradient_stats(gradients, groups):
    result = {}
    for group, ids in groups.items():
        norms = {}
        for term, values in gradients.items():
            squares = [values[i].detach().double().square().sum().item()
                       for i in ids if values[i] is not None]
            norms[term] = math.sqrt(sum(squares))
        cosines = {}
        for a, b in combinations(gradients, 2):
            dot = sum((gradients[a][i].detach().double()
                       * gradients[b][i].detach().double()).sum().item()
                      for i in ids
                      if gradients[a][i] is not None and gradients[b][i] is not None)
            denom = norms[a] * norms[b]
            cosines[a + ':' + b] = dot / denom if denom else None
        result[group] = {'norms': norms, 'cosines': cosines,
                         'connected_parameters': {
                             term: sum(values[i] is not None for i in ids)
                             for term, values in gradients.items()}}
    return result


def grad_or_zero(value, parameter):
    grad = value.get(id(parameter))
    return torch.zeros_like(parameter) if grad is None else grad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset-dir', 'base-checkpoint', 'p0-checkpoint',
                 'p3-checkpoint', 'ae-checkpoint', 'output', 'label'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--p3-config', default='configs/physmard_p3_scheme2_adaptation.json')
    parser.add_argument('--checkpoint', help='Optional raw J3 checkpoint; omit for common init')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=2026121601)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--batches', type=int, default=4)
    parser.add_argument('--timesteps', type=int, nargs='+', default=[0, 4, 9, 19, 29, 39, 49])
    args = parser.parse_args()
    device = torch.device(args.device)
    seed_all(args.seed)

    data = Path(args.dataset_dir) / 'HumanML3D'
    mean_np = np.load(data / 'Mean.npy').astype(np.float32)
    std_np = np.load(data / 'Std.npy').astype(np.float32)
    mean = torch.tensor(mean_np, device=device)
    std = torch.tensor(std_np, device=device)
    ds = Text2MotionDataset(mean_np, std_np, str(data / 'train.txt'), 't2m',
                            str(data / 'new_joint_vecs'), str(data / 'texts'),
                            4, 196, 20, evaluation=False)

    ae = AE_models['AE_Model'](input_width=67)
    ae.load_state_dict(torch.load(args.ae_checkpoint, map_location='cpu',
                                  weights_only=False)['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text',
        prediction='xstart', use_kl=False, contact_conditioning=True,
        contact_attention_mode='aligned_local').to(device)
    p0 = load_generator(model, args.base_checkpoint, args.p0_checkpoint)
    conditioner = P3PosteriorConditioner(args.p3_checkpoint, args.p3_config, device)
    posterior = conditioner.posterior
    metadata = p0.get('metadata', {})
    if 'trainable_names' not in metadata:
        saved_p0 = torch.load(args.p0_checkpoint, map_location='cpu', weights_only=False)
        metadata = saved_p0.get('metadata', {})
        del saved_p0
    names = metadata['trainable_names']
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        delta = checkpoint.get('model_trainable', checkpoint.get('raw_contact'))
        if delta is None or set(delta) != set(names):
            raise RuntimeError('Unexpected J3 checkpoint delta keys')
        model.load_state_dict(delta, strict=False)
        posterior.load_state_dict(checkpoint['posterior'], strict=True)
        del checkpoint, delta
    set_joint_trainability(model, posterior, 'J3', names)

    model_parameters = [(f'model.{n}', p) for n, p in model.named_parameters() if p.requires_grad]
    posterior_parameters = [(f'posterior.{n}', p) for n, p in posterior.named_parameters()
                            if p.requires_grad]
    named_parameters = model_parameters + posterior_parameters
    params = [p for _, p in named_parameters]
    parameter_names = [n for n, _ in named_parameters]
    index = {id(p): i for i, p in enumerate(params)}
    groups = {'generator': [index[id(p)] for _, p in model_parameters]}
    groups.update({name: [index[id(p)] for p in ps if id(p) in index]
                   for name, ps in joint_parameter_groups(posterior).items()})
    geometry_ids = groups['geometry_posterior']

    timesteps = args.timesteps
    T = model.DiffMLPs.train_diffusion.num_timesteps
    if not all(0 <= t < T for t in timesteps):
        raise ValueError(f'timesteps must be in [0, {T})')
    seed_all(args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0, generator=torch.Generator().manual_seed(args.seed))
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) == args.batches:
            break

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    modes = ('G0_indirect', 'G1_full', 'G2_direct')
    original_residual = model.contact_sticking_residual
    original_physics = model.physics_nll
    with output.open('w') as stream:
        for batch_index, (captions, motion, lengths) in enumerate(batches):
            motion = motion.to(device).float()
            lengths = lengths.to(device).long()
            with torch.no_grad():
                latent = ae.encode(motion)
                text = model.encode_text(captions)
            ankle, toe = motion_feet(motion, lengths, mean, std)
            for timestep in timesteps:
                per_mode = {}
                gradients_by_mode = {}
                reference_geometry = reference_states = None
                for mode in modes:
                    # Reset before geometry/state sampling and model noise so all
                    # modes see the same draws for this batch/timestep.
                    seed_all(args.seed + 1000 + batch_index)
                    geom, states, neglogz, kl, _ = joint_posterior_terms(
                        posterior, ankle, toe, lengths, text)
                    if reference_geometry is None:
                        reference_geometry = geom.detach().clone()
                        reference_states = states.detach().clone()
                    elif not (torch.equal(reference_geometry, geom.detach())
                              and torch.equal(reference_states, states.detach())):
                        raise RuntimeError('Sampled geometry/contact paths differ across arms')
                    if mode == 'G0_indirect':
                        def detached_geometry_residual(joints, geometry, *res_args, **kwargs):
                            return original_residual(joints, geometry.detach(), *res_args, **kwargs)
                        model.contact_sticking_residual = detached_geometry_residual
                    elif mode == 'G2_direct':
                        def detached_motion_physics(predicted_motion, **kwargs):
                            return original_physics(predicted_motion.detach(), **kwargs)
                        model.physics_nll = detached_motion_physics
                    try:
                        with fixed_timesteps(timestep, T) as timestep_hits:
                            _, _, a, b = model.forward_loss(
                                latent, captions, lengths // 4, decoder=ae.decode,
                                mean=mean, std=std, geometry=geom,
                                contact_states=states, contact_calibration=posterior.scales(),
                                return_terms=True)
                        if not timestep_hits['A'] or not timestep_hits['B']:
                            raise RuntimeError(f'Missed fixed timestep calls: {timestep_hits}')
                        terms = {'A': a, 'B': b, '-C': neglogz, 'D': kl}
                        mode_grads = {
                            term: (torch.autograd.grad(value, params, retain_graph=True,
                                allow_unused=True) if value.requires_grad else (None,) * len(params))
                            for term, value in terms.items()}
                        per_mode[mode] = {
                            'losses': {term: float(value.detach()) for term, value in terms.items()},
                            'timestep_hits': timestep_hits,
                            'groups': gradient_stats(mode_grads, groups),
                            'geometry_parameter_B_norms': {
                                parameter_names[i]: (float(mode_grads['B'][i].detach().double().norm())
                                    if mode_grads['B'][i] is not None else 0.0)
                                for i in geometry_ids}}
                        gradients_by_mode[mode] = {
                            id(params[i]): mode_grads['B'][i]
                            for i in geometry_ids}
                    finally:
                        if mode == 'G0_indirect':
                            del model.contact_sticking_residual
                        if mode == 'G2_direct':
                            del model.physics_nll
                    del geom, states, neglogz, kl, terms, mode_grads, a, b

                # Numerical decomposition is checked over all trainable geometry
                # posterior parameters: G1(B) == G0(B) + G2(B).
                g0, g1, g2 = (gradients_by_mode[m] for m in modes)
                direct_sq = indirect_sq = dot = full_sq = error_sq = 0.0
                for i in geometry_ids:
                    p = params[i]
                    indirect = grad_or_zero(g0, p).detach().double().flatten()
                    direct = grad_or_zero(g2, p).detach().double().flatten()
                    full = grad_or_zero(g1, p).detach().double().flatten()
                    direct_sq += direct.dot(direct).item()
                    indirect_sq += indirect.dot(indirect).item()
                    dot += direct.dot(indirect).item()
                    full_sq += full.dot(full).item()
                    error = full - direct - indirect
                    error_sq += error.dot(error).item()
                direct_norm, indirect_norm = math.sqrt(direct_sq), math.sqrt(indirect_sq)
                cosine = dot / (direct_norm * indirect_norm) if direct_norm and indirect_norm else None
                relative_error = math.sqrt(error_sq) / max(math.sqrt(full_sq), 1e-30)
                losses = [per_mode[m]['losses'] for m in modes]
                loss_delta = max(abs(losses[0][k] - losses[j][k])
                                 for k in losses[0] for j in range(1, len(losses)))
                loss_relative_delta = max(
                    abs(losses[0][k] - losses[j][k])
                    / max(abs(losses[0][k]), abs(losses[j][k]), 1.0)
                    for k in losses[0] for j in range(1, len(losses)))
                record = {'label': args.label, 'batch': batch_index, 't': timestep,
                    'lengths': lengths.tolist(), 'captions': list(captions),
                    'matched_sampled_geometry_and_contact_paths': True,
                    'modes': per_mode,
                    'geometry_B_decomposition': {
                        'indirect_norm': indirect_norm, 'direct_norm': direct_norm,
                        'full_norm': math.sqrt(full_sq), 'direct_indirect_cosine': cosine,
                        'relative_sum_error': relative_error,
                        'verified_within_1e-5': relative_error <= 1e-5},
                    'max_forward_term_delta': loss_delta,
                    'max_forward_term_relative_delta': loss_relative_delta,
                    'forward_values_identical_within_1e-6_relative': loss_relative_delta <= 1e-6}
                if not record['geometry_B_decomposition']['verified_within_1e-5']:
                    raise RuntimeError(f'Gradient decomposition failed: {record["geometry_B_decomposition"]}')
                if not record['forward_values_identical_within_1e-6_relative']:
                    raise RuntimeError(f'Forward values differ across modes: {loss_relative_delta}')
                stream.write(json.dumps(record, allow_nan=False) + '\n')
                stream.flush()
                print(args.label, batch_index, timestep,
                      record['geometry_B_decomposition'], flush=True)


if __name__ == '__main__':
    main()
