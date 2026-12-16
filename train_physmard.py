"""Train one of the four reference Scheme 1 PhysMARD objectives."""
import argparse
import copy
import copy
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
from models.joint_objective import (compose_joint_objective, joint_parameter_groups,
                                    joint_posterior_terms, set_joint_trainability)
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric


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
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--checkpoints-dir', default='./checkpoints')
    p.add_argument('--base-checkpoint', required=True)
    p.add_argument('--p0-checkpoint', required=True)
    p.add_argument('--p3-checkpoint', required=True)
    p.add_argument('--p3-config', default='configs/physmard_p3_scheme2_adaptation.json')
    p.add_argument('--ae-checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--updates', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=2026121601)
    p.add_argument('--num-workers', type=int, default=4)
    args = p.parse_args()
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
    ae = AE_models['AE_Model'](input_width=67)
    ae_state = torch.load(args.ae_checkpoint, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_state['ae'], strict=True)
    ae.to(device).eval().requires_grad_(False)
    model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text',
        prediction='xstart', use_kl=False, contact_conditioning=True,
        contact_attention_mode='aligned_local').to(device)
    p0 = load_generator(model, args.base_checkpoint, args.p0_checkpoint)
    conditioner = P3PosteriorConditioner(args.p3_checkpoint, args.p3_config, device)
    posterior = conditioner.posterior
    names = p0.get('metadata', {}).get('trainable_names')
    if not names:
        raise RuntimeError('P0 checkpoint lacks its recorded trainable_names metadata')
    set_joint_trainability(model, posterior, args.arm, names)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    trainable_names = tuple(names)
    groups = joint_parameter_groups(posterior)
    params = [{'params': [v for n, v in model.named_parameters() if v.requires_grad],
               'lr': 1e-4, 'initial_lr': 1e-4}]
    if args.arm in ('J2', 'J3'):
        for name, values in groups.items():
            lr = 1e-6 if name == 'physical_tolerances' else 1e-5
            params.append({'params': values, 'lr': lr, 'initial_lr': lr})
    optimizer = AdamW(params, betas=(0.9, 0.99), weight_decay=1e-5)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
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
                latent = ae.encode(motion)
                text = model.encode_text(captions)
            ankle, toe = motion_feet(motion, lengths, mean, std)
            geom, states, neglogz, kl_floor, posterior_diagnostics = joint_posterior_terms(
                posterior, ankle, toe, lengths, text
            )
            b = torch.zeros((), device=device)
            reconstruction_mse = torch.zeros((), device=device)
            if args.arm in ('J1', 'J3'):
                _, metrics, a, b, b_penetration = model.forward_loss(latent, captions, lengths // 4,
                    decoder=ae.decode, mean=mean, std=std, geometry=geom,
                    contact_states=states, contact_calibration=posterior.scales(), return_terms=True,
                    return_penetration_terms=True)
                reconstruction_mse = metrics['native_reconstruction_mse']
            else:
                a = model.forward_loss(latent, captions, lengths // 4,
                                       geometry=geom, contact_states=states)[0]
                b_penetration = a.new_zeros(())
            if args.arm != 'J3':
                b_penetration = a.new_zeros(())
            loss = compose_joint_objective(args.arm, a, b,
                neglogz if args.arm in ('J2', 'J3') else a.new_zeros(()),
                kl_floor if args.arm in ('J2', 'J3') else a.new_zeros(())) + b_penetration
            measure_penetration_grad = args.arm == 'J3' and (step == 0 or (step + 1) % 10 == 0)
            penetration_gradient_record = None
            if measure_penetration_grad:
                generator_parameters = [v for v in model.parameters() if v.requires_grad]
                geometry_parameters = [v for v in posterior.geometry_encoder.parameters() if v.requires_grad]
                gradients = torch.autograd.grad(
                    b_penetration, generator_parameters + geometry_parameters,
                    retain_graph=True, allow_unused=True,
                )
                def group_norm(items):
                    values = [g.detach().float().square().sum() for g in items if g is not None]
                    return float(torch.stack(values).sum().sqrt()) if values else 0.0
                split = len(generator_parameters)
                penetration_gradient_record = {
                    'step': 0 if step == 0 else step + 1,
                    'penetration_nll': float(b_penetration.detach()),
                    'generator_gradient_norm': group_norm(gradients[:split]),
                    'geometry_posterior_gradient_norm': group_norm(gradients[split:]),
                }
            optimizer.zero_grad(set_to_none=True); loss.backward()
            grad_norm = torch.linalg.vector_norm(torch.stack([
                parameter.grad.detach().float().norm()
                for parameter in list(model.parameters()) + list(posterior.parameters())
                if parameter.grad is not None
            ]))
            # The historical J3 protocol does not clip gradients.
            next_step = step + 1
            lr_scale = min(1.0, next_step / 75.0)
            for group in optimizer.param_groups:
                group['lr'] = group['initial_lr'] * lr_scale
            optimizer.step()
            with torch.no_grad():
                ema_params = dict(ema.named_parameters())
                for name, parameter in model.named_parameters():
                    if name in trainable_names:
                        ema_params[name].mul_(0.99).add_(parameter, alpha=0.01)
            step += 1
            record = {'step': step, 'arm': args.arm, 'A': float(a.detach()),
                      'B_contact': float(b.detach()), 'B_penetration': float(b_penetration.detach()),
                      'B': float((b + b_penetration).detach()), 'C': float(-neglogz.detach()),
                      'D': float(kl_floor.detach()), 'total': float(loss.detach()),
                      'native_reconstruction_mse': float(reconstruction_mse.detach()),
                      'unclipped_gradient_norm': float(grad_norm.detach()),
                      'gradient_clipping_applied': False,
                      'measurement_log_partition': float(posterior_diagnostics['measurement_log_partition']),
                      'geometry_kl_raw': float(posterior_diagnostics['geometry_kl_raw'])}
            if penetration_gradient_record is not None:
                record['penetration_generator_gradient_norm'] = penetration_gradient_record['generator_gradient_norm']
                record['penetration_geometry_posterior_gradient_norm'] = penetration_gradient_record['geometry_posterior_gradient_norm']
                record['penetration_gradient_sampled'] = True
                with (out / 'penetration_gradients.jsonl').open('a') as grad_file:
                    grad_file.write(json.dumps(penetration_gradient_record) + '\n')
            else:
                record['penetration_gradient_sampled'] = False
            q_mean = posterior_diagnostics['geometry_mean'].detach().float()
            q_chol = posterior_diagnostics['geometry_cholesky'].detach().float()
            record['geometry_posterior_mean'] = q_mean.mean(dim=0).cpu().tolist()
            record['geometry_posterior_cholesky_diagonal_variance'] = q_chol.diagonal(
                dim1=-2, dim2=-1).square().mean(dim=0).cpu().tolist()
            record['geometry_posterior_marginal_variance'] = q_chol.square().sum(
                dim=-1).mean(dim=0).cpu().tolist()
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
