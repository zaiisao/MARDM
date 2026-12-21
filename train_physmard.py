"""Historical Scheme 1 J0–J3 replay trainer (not the upstream-aligned profile)."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from models.AE import AE_models
from models.PhysMARD import physmard_manuscript
from models.contact_conditioning import load_contact_conditioning_checkpoint
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
from models.joint_objective import (compose_joint_objective, joint_optimizer_parameter_groups,
                                    joint_posterior_terms)
from utils.datasets import Text2MotionDataset
from utils.motion_representation import MotionRepresentation, verify_representation_manifest
from utils.motion_process import recover_from_ric
from utils.train_utils import update_ema_named


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _gradient_vector(loss, parameters):
    if not loss.requires_grad:
        return tuple(None for _ in parameters)
    return torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)


def _gradient_norm(grads):
    values = [g.detach().float().square().sum() for g in grads if g is not None]
    if not values:
        return 0.0
    return float(torch.sqrt(torch.stack(values).sum()).detach().cpu())


def _gradient_cosine(left, right):
    dot, left_sq, right_sq = [], [], []
    for a, b in zip(left, right):
        if a is not None and b is not None:
            a, b = a.detach().float(), b.detach().float()
            dot.append((a * b).sum())
            left_sq.append(a.square().sum())
            right_sq.append(b.square().sum())
    if not dot:
        return None
    left_norm = torch.sqrt(torch.stack(left_sq).sum())
    right_norm = torch.sqrt(torch.stack(right_sq).sum())
    if left_norm.item() == 0 or right_norm.item() == 0:
        return None
    return float((torch.stack(dot).sum() / (left_norm * right_norm)).cpu())


def _periodic_gradient_diagnostics(terms, generator_parameters, posterior_groups,
                                   sequence_t, metrics):
    groups = {'generator': generator_parameters, **posterior_groups}
    result, generator_grads = {}, {}
    for term_name, loss in terms.items():
        term_result = {}
        for group_name, parameters in groups.items():
            grads = _gradient_vector(loss, parameters)
            norm = _gradient_norm(grads)
            finite = all(g is None or torch.isfinite(g).all().item() for g in grads)
            term_result[group_name] = {
                'norm': norm,
                'none_parameters': sum(g is None for g in grads),
                'finite': finite,
            }
            if group_name == 'generator':
                generator_grads[term_name] = grads
        result[term_name] = term_result

    cosines = {}
    if 'A' in generator_grads:
        for name in ('B', 'B_height', 'B_pitch', 'B_velocity'):
            if name in generator_grads:
                cosines['A_vs_' + name] = _gradient_cosine(generator_grads['A'], generator_grads[name])

    timestep_gradients = {}
    components = {
        'height': metrics['contact_height_nll_per_sequence_graph'],
        'pitch': metrics['contact_pitch_nll_per_sequence_graph'],
        'velocity': metrics['contact_velocity_nll_per_sequence_graph'],
    }
    for timestep in sequence_t.unique(sorted=True):
        selected = sequence_t == timestep
        key = str(int(timestep))
        timestep_gradients[key] = {'sequences': int(selected.sum())}
        for component, per_sequence in components.items():
            stratified_loss = per_sequence[selected].mean()
            grads = _gradient_vector(stratified_loss, generator_parameters)
            timestep_gradients[key][component] = {
                'mean_nll': float(stratified_loss.detach().cpu()),
                'generator_grad_norm': _gradient_norm(grads),
                'finite': all(g is None or torch.isfinite(g).all().item() for g in grads),
            }
    return {'term_group_gradients': result, 'generator_gradient_cosines': cosines,
            'physical_gradients_by_timestep': timestep_gradients}


def load_generator(model, base_checkpoint, p0_checkpoint, p0_variant='ema'):
    base = torch.load(base_checkpoint, map_location='cpu', weights_only=False)
    state = dict(base['ema_mardm'])
    incompatible = model.load_state_dict(state, strict=False)
    invalid = [key for key in incompatible.missing_keys
               if not key.startswith(('clip_model.', 'contact_adapter.ordered_state_projection.'))]
    if invalid or incompatible.unexpected_keys:
        raise RuntimeError(f'incompatible MARDM initializer: missing={invalid}, '
                           f'unexpected={incompatible.unexpected_keys}')
    p0 = torch.load(p0_checkpoint, map_location='cpu', weights_only=False)
    load_contact_conditioning_checkpoint(model, p0, p0_variant)
    return p0


def motion_feet(motion, lengths, mean, std):
    physical = motion * std[None, None] + mean[None, None]
    joints = recover_from_ric(physical, 22)
    for i, length in enumerate(lengths.tolist()):
        if length < joints.shape[1]:
            joints[i, length:] = joints[i, length - 1:length]
    ankle = joints[:, :, [7, 8]].transpose(1, 2).reshape(-1, joints.shape[1], 3)
    toe = joints[:, :, [10, 11]].transpose(1, 2).reshape(-1, joints.shape[1], 3)
    return ankle, toe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=('J0', 'J1', 'J2', 'J3'), required=True)
    p.add_argument('--historical-replay', action='store_true', help='Explicit opt-in to retired J0–J3 training semantics')
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--checkpoints-dir', default='./checkpoints')
    p.add_argument('--base-checkpoint')
    p.add_argument('--p0-checkpoint')
    p.add_argument('--p3-checkpoint')
    p.add_argument('--p3-config', default='configs/physmard_p3_scheme2_adaptation.json')
    p.add_argument('--ae-checkpoint')
    p.add_argument('--profile', choices=('physics_ready_direct_armc',))
    p.add_argument('--output', required=True)
    p.add_argument('--representation', choices=('ric', 'cawd'), default='ric')
    p.add_argument('--cawd-stats')
    p.add_argument('--representation-manifest')
    p.add_argument('--diffusion-objective', choices=('nelbo', 'native'))
    p.add_argument('--physical-variance', choices=('constant', 'pidm', 'additive'), default='constant')
    p.add_argument('--c-pidm', type=float)
    p.add_argument('--additive-schedule')
    p.add_argument('--geometry-gradient', choices=('detached', 'full'), default='detached')
    p.add_argument('--penetration', action='store_true')
    p.add_argument('--conditioning-demanding-probability', type=float, default=0.0)
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=2026121601)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--diagnostics-every', type=int, default=100)
    args = p.parse_args()
    if not args.historical_replay:
        p.error('retired trainer; the upstream-aligned profile exposes a loss only, not an approved training runner')
    if args.profile:
        if args.arm != 'J1' or args.representation != 'ric':
            p.error('the frozen direct profile supports only J1 with RIC')
        if args.diffusion_objective not in (None, 'native'):
            p.error('the direct profile requires native MSE')
        if args.physical_variance != 'constant' or args.penetration or args.geometry_gradient != 'detached':
            p.error('physical settings differ from the named profile')
        if args.conditioning_demanding_probability or args.c_pidm or args.additive_schedule:
            p.error('additional objectives are outside the named profile')
        if any((args.base_checkpoint, args.p0_checkpoint, args.p3_checkpoint, args.ae_checkpoint)):
            p.error('profile binds checkpoint paths; omit explicit checkpoint arguments')
        # The generic loader and optimizer do not reproduce the calibrated continuation.
        # Never silently launch this profile with the legacy unit-weight objective.
        p.error('physics_ready_direct_armc is a read-only profile in this legacy trainer; use the canonical contract in configs/physics_ready_direct_training.json')
        from physmard_direct_profile import ARTIFACTS
        args.ae_checkpoint = ARTIFACTS['ae'][0]
        args.base_checkpoint = ARTIFACTS['generator'][0]
        args.diffusion_objective = 'native'
    else:
        if not all((args.base_checkpoint, args.p0_checkpoint, args.p3_checkpoint, args.ae_checkpoint)):
            p.error('legacy mode requires base, P0, P3 and AE checkpoints')
        args.diffusion_objective = args.diffusion_objective or 'nelbo'
    if args.representation == 'cawd':
        if not args.representation_manifest or not args.cawd_stats:
            p.error('CAWD requires --cawd-stats and --representation-manifest')
        verify_representation_manifest(args.representation_manifest, 'cawd', {
            'ae': args.ae_checkpoint, 'base': args.base_checkpoint, 'p0': args.p0_checkpoint,
            'stats': args.cawd_stats})
    representation = MotionRepresentation(args.representation, args.cawd_stats)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback for training')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = Path(args.dataset_dir) / 'HumanML3D'
    mean_np = np.load(data / 'Mean.npy').astype(np.float32)
    std_np = np.load(data / 'Std.npy').astype(np.float32)
    mean, std = torch.tensor(mean_np, device=device), torch.tensor(std_np, device=device)
    dataset = Text2MotionDataset(mean_np, std_np, str(data / 'train.txt'), 't2m',
        str(data / 'new_joint_vecs'), str(data / 'texts'), 4, 196, 20, evaluation=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers)
    if args.profile:
        from physmard_direct_profile import load_profile, generator_trainable_names
        model, ae, posterior, deployment = load_profile(args.profile, device)
        model.train()
        model.clip_model.eval()
        names = generator_trainable_names(model)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in names)
        train_policy = {'posterior': {}, 'optimizer': [{
            'params': [v for v in model.parameters() if v.requires_grad],
            'lr': 1e-4, 'initial_lr': 1e-4}]}
    else:
        ae = AE_models['AE_Model'](input_width=67)
        ae_state = torch.load(args.ae_checkpoint, map_location='cpu', weights_only=False)
        ae.load_state_dict(ae_state['ae'], strict=True)
        ae.to(device).eval().requires_grad_(False)
        model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text',
            prediction='xstart', use_kl=False, contact_conditioning=True,
            contact_attention_mode='aligned_local', diffusion_objective=args.diffusion_objective,
            physical_variance=args.physical_variance, c_pidm=args.c_pidm,
            additive_schedule=args.additive_schedule, geometry_gradient=args.geometry_gradient,
            penetration=args.penetration,
            conditioning_demanding_probability=args.conditioning_demanding_probability).to(device)
        p0 = load_generator(model, args.base_checkpoint, args.p0_checkpoint)
        conditioner = P3PosteriorConditioner(args.p3_checkpoint, args.p3_config, device)
        posterior = conditioner.posterior
        names = p0.get('metadata', {}).get('trainable_names')
        if not names:
            raise RuntimeError('P0 checkpoint lacks its recorded trainable_names metadata')
        train_policy = joint_optimizer_parameter_groups(model, posterior, args.arm, names)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    trainable_names = tuple(names)
    groups = train_policy['posterior']
    params = train_policy['optimizer']
    optimizer = AdamW(params, betas=(0.9, 0.99), weight_decay=1e-5)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    training_config = {
        'arm': args.arm, 'dataset_dir': args.dataset_dir,
        'base_checkpoint': args.base_checkpoint,
        'base_checkpoint_sha256': sha256_file(args.base_checkpoint),
        'p0_checkpoint': args.p0_checkpoint,
        'p0_checkpoint_sha256': sha256_file(args.p0_checkpoint) if args.p0_checkpoint else None,
        'p3_checkpoint': args.p3_checkpoint,
        'p3_checkpoint_sha256': sha256_file(args.p3_checkpoint) if args.p3_checkpoint else None,
        'p3_config': args.p3_config if not args.profile else None,
        'p3_config_sha256': sha256_file(args.p3_config) if not args.profile else None,
        'profile_artifacts': (__import__('physmard_direct_profile').ARTIFACTS if args.profile else None),
        'ae_checkpoint': args.ae_checkpoint,
        'ae_checkpoint_sha256': sha256_file(args.ae_checkpoint),
        'train_split_sha256': sha256_file(data / 'train.txt'),
        'normalization_mean_sha256': sha256_file(data / 'Mean.npy'),
        'normalization_std_sha256': sha256_file(data / 'Std.npy'),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device),
        'seed': args.seed, 'updates': args.updates, 'batch_size': args.batch_size,
        'num_workers': args.num_workers, 'diagnostics_every': args.diagnostics_every,
        'generator_lr': 1e-4, 'posterior_lr': 1e-5, 'tolerance_lr': 1e-6,
        'warmup_updates': 75, 'ema_decay': 0.99,
        'optimizer': 'AdamW betas=(0.9,0.99), weight_decay=1e-5',
        'gradient_clipping': False,
        'checkpoint_steps': sorted({0, 100, 300, args.updates}),
        'objective': ('native_MSE + B_height + B_pitch + B_velocity; frozen Arm C' if args.profile else
                      'A_VLB + B_height + B_pitch + B_velocity - C + D'),
        'profile': args.profile,
        'decoder': 'MotionRepresentation.decode',
        'representation': args.representation, 'representation_manifest': args.representation_manifest,
        'cawd_stats': args.cawd_stats, 'diffusion_objective': args.diffusion_objective,
        'physical_variance': args.physical_variance, 'c_pidm': args.c_pidm,
        'additive_schedule': args.additive_schedule, 'geometry_gradient': args.geometry_gradient,
        'penetration': args.penetration,
        'conditioning_demanding_probability': args.conditioning_demanding_probability,
        'trainable_generator_names': list(trainable_names),
    }
    (out / 'training_config.json').write_text(json.dumps(training_config, indent=2) + '\n')
    anomaly_path = out / 'anomalies.jsonl'
    step = 0
    save_steps = {0, 100, 300, args.updates}
    def save_checkpoint(at_step):
        raw_delta = {name: value.detach().cpu() for name, value in model.state_dict().items()
                     if name in trainable_names}
        ema_delta = {name: value.detach().cpu() for name, value in ema.state_dict().items()
                     if name in trainable_names}
        torch.save({'arm': args.arm, 'step': at_step, 'model': model.state_dict(),
                    'model_trainable': raw_delta, 'ema_trainable': ema_delta,
                    'raw_contact': raw_delta, 'ema_contact': ema_delta,
                    'posterior': posterior.state_dict(), 'optimizer': optimizer.state_dict(),
                    'metadata': {'trainable_names': list(trainable_names)}},
                   out / f'checkpoint_{at_step:06d}.pt')

    save_checkpoint(0)
    while step < args.updates:
        for captions, motion, lengths in loader:
            motion = motion.to(device).float(); lengths = lengths.to(device).long()
            with torch.no_grad():
                latent = representation.encode(ae, motion, lengths, mean, std)
                text = model.encode_text(captions)
            ankle, toe = motion_feet(motion, lengths, mean, std)
            if args.profile:
                from physmard_direct_profile import frozen_condition_terms
                geom, states, neglogz, kl_floor, posterior_diagnostics = frozen_condition_terms(
                    posterior, ankle, toe, lengths, text)
            else:
                geom, states, neglogz, kl_floor, posterior_diagnostics = joint_posterior_terms(
                    posterior, ankle, toe, lengths, text)
            b = torch.zeros((), device=device)
            reconstruction_mse = torch.zeros((), device=device)
            if args.arm in ('J1', 'J3'):
                _, metrics, a, b = model.forward_loss(latent, captions, lengths // 4,
                    decoder=representation.decoder(ae, lengths // 4, mean, std),
                    mean=mean, std=std, geometry=geom,
                    contact_states=states, contact_calibration=posterior.scales(), return_terms=True)
                reconstruction_mse = metrics['native_reconstruction_mse']
            else:
                a = model.forward_loss(latent, captions, lengths // 4,
                                       geometry=geom, contact_states=states)[0]
            loss = compose_joint_objective(args.arm, a, b,
                neglogz if args.arm in ('J2', 'J3') else a.new_zeros(()),
                kl_floor if args.arm in ('J2', 'J3') else a.new_zeros(()))
            next_step = step + 1
            component_gradient_norms = {}
            diagnostic_data = {}
            checked_terms = {'A': a, 'B': b}
            if args.arm == 'J3':
                checked_terms.update({
                    'B_height': metrics['contact_height_nll_graph'],
                    'B_pitch': metrics['contact_pitch_nll_graph'],
                    'B_velocity': metrics['contact_velocity_nll_graph'],
                    '-C': -neglogz, 'D': kl_floor,
                })
            checked_terms['total'] = loss
            nonfinite_terms = [name for name, value in checked_terms.items()
                               if not torch.isfinite(value).all()]
            if nonfinite_terms:
                with anomaly_path.open('a') as anomaly_file:
                    anomaly_file.write(json.dumps({'step': next_step,
                        'nonfinite_terms': nonfinite_terms}) + '\n')
                raise FloatingPointError(f'nonfinite objective terms at step {next_step}: {nonfinite_terms}')
            if args.arm == 'J3' and args.diagnostics_every > 0 and next_step % args.diagnostics_every == 0:
                generator_parameters = [p for p in model.parameters() if p.requires_grad]
                diagnostic_data = _periodic_gradient_diagnostics(
                    checked_terms, generator_parameters, groups, metrics['physics_timesteps'], metrics)
                component_gradient_norms = {
                    name + '_generator_grad_norm': diagnostic_data['term_group_gradients'][name]['generator']['norm']
                    for name in ('B_height', 'B_pitch', 'B_velocity')
                }
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nonfinite_gradients = [name for name, parameter in
                                   list(model.named_parameters()) +
                                   [('posterior.' + n, p) for n, p in posterior.named_parameters()]
                                   if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
            if nonfinite_gradients:
                with anomaly_path.open('a') as anomaly_file:
                    anomaly_file.write(json.dumps({'step': next_step,
                        'nonfinite_gradient_parameters': nonfinite_gradients}) + '\n')
                raise FloatingPointError(f'nonfinite gradients at step {next_step}: {nonfinite_gradients[:8]}')
            grad_norm = torch.linalg.vector_norm(torch.stack([
                parameter.grad.detach().float().norm()
                for parameter in list(model.parameters()) + list(posterior.parameters())
                if parameter.grad is not None
            ]))
            # The historical J3 protocol does not clip gradients.
            lr_scale = min(1.0, next_step / 75.0)
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * lr_scale
            optimizer.step()
            update_ema_named(model, ema, trainable_names, 0.99)
            step += 1
            record = {'step': step, 'arm': args.arm, 'A': float(a.detach()),
                      'B': float(b.detach()), 'C': float(-neglogz.detach()),
                      'D': float(kl_floor.detach()), 'total': float(loss.detach()),
                      'native_reconstruction_mse': float(reconstruction_mse.detach()),
                      'unclipped_gradient_norm': float(grad_norm.detach()),
                      'gradient_clipping_applied': False,
                      'finite_forward_backward': True,
                      'measurement_log_partition': float(posterior_diagnostics['measurement_log_partition']),
                      'geometry_kl_raw': float(posterior_diagnostics['geometry_kl_raw'])}
            if args.arm == 'J3':
                for key, label in (("contact_height_nll_graph", "B_height"),
                                   ("contact_pitch_nll_graph", "B_pitch"),
                                   ("contact_velocity_nll_graph", "B_velocity")):
                    record[label] = float(metrics[key].detach())
                record.update(component_gradient_norms)
            q_mean = posterior_diagnostics['geometry_mean'].detach().float()
            q_chol = posterior_diagnostics['geometry_cholesky'].detach().float()
            record['geometry_posterior_mean'] = q_mean.mean(dim=0).cpu().tolist()
            record['geometry_posterior_cholesky_diagonal_variance'] = q_chol.diagonal(
                dim1=-2, dim2=-1).square().mean(dim=0).cpu().tolist()
            record['geometry_posterior_marginal_variance'] = q_chol.square().sum(
                dim=-1).mean(dim=0).cpu().tolist()
            p_mean = posterior_diagnostics['population_mean'].detach().float()
            p_chol = posterior_diagnostics['population_cholesky'].detach().float()
            record['geometry_population_mean'] = p_mean.mean(dim=0).cpu().tolist()
            record['geometry_population_marginal_variance'] = p_chol.square().sum(
                dim=-1).mean(dim=0).cpu().tolist()
            record['physical_tolerances'] = {
                key: float(value.detach().cpu()) for key, value in posterior.scales().items()
            }
            if diagnostic_data:
                record['gradient_diagnostics'] = diagnostic_data
            with (out / 'training.jsonl').open('a') as log_file:
                log_file.write(json.dumps(record) + '\n')
            if step % 10 == 0:
                print(json.dumps(record), flush=True)
            if step in save_steps:
                save_checkpoint(step)
            if step >= args.updates: break
    save_checkpoint(step)


if __name__ == '__main__':
    main()
