#!/usr/bin/env python3
"""Read-only Phase 3 verification using pinned existing PhysMARD artifacts."""
import copy
import hashlib
import json
import math
import random
import types
from pathlib import Path

import numpy as np
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from models.AE import AE_models
from models.MARDM import MARDM
from models.contact_conditioning import load_contact_conditioning_checkpoint
from models.PhysMARD import physmard_manuscript
from models.foot_contact.geometry import foot_frame
from models.foot_contact.inference import sample_text_geometry_and_states
from models.foot_contact.p3_conditioner import P3PosteriorConditioner
import models.foot_contact.geometry_distributions as geometry_distribution_module
from models.joint_objective import joint_optimizer_parameter_groups, joint_posterior_terms, compose_joint_objective
from train_physmard import load_generator, motion_feet
from utils.train_utils import update_ema_named
from utils.datasets import Text2MotionDataset
import utils.datasets as dataset_module
from utils.motion_process import recover_from_ric
from utils.physmard_metrics import evaluate_basic_motion
from models.foot_contact.semantics import classify_contact_transitions

ROOT = Path(__file__).resolve().parents[3]
DATA = Path('/disk4/jaehoon/HumanML3D')
BASE = Path('/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar')
P0 = Path('/disk4/jaehoon/physmard_contact_conditioning_recovery_20261215/checkpoints/P0_checkpoint_005000.pt')
P3 = Path('/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt')
P3_CFG = ROOT / 'configs/physmard_p3_scheme2_adaptation.json'
AE_PATH = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
J3 = Path('/disk4/jaehoon/physmard_full_geometry_gradient_20261217/J3/checkpoint_001000.pt')
EXPECTED = {
    str(BASE): '20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57',
    str(P0): '7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5',
    str(P3): '25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7',
    str(AE_PATH): 'a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79',
    str(J3): 'd5d43f7f32764ac6fba04a4987a7ba2933c05292f45dff2f41a2c5b99b084065',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def independent_a_vlb(target, condition, seq_ids, num_sequences, replicas, t, noise, diffusion, net):
    """Independent scalar Gaussian schedule/reduction calculation for the actual A inputs."""
    noisy = diffusion.q_sample(target, t, noise=noise)
    pred = net(noisy, t, c=condition)
    dev, dtype = target.device, target.dtype
    c1 = torch.as_tensor(diffusion.posterior_mean_coef1, device=dev, dtype=dtype)[t, None]
    c2 = torch.as_tensor(diffusion.posterior_mean_coef2, device=dev, dtype=dtype)[t, None]
    logv = torch.as_tensor(diffusion.posterior_log_variance_clipped, device=dev, dtype=dtype)[t, None]
    var = logv.exp()
    true_mu = c1 * target + c2 * noisy
    pred_mu = c1 * pred + c2 * noisy
    decoder_nll = (0.5 * (math.log(2 * math.pi) + logv + (target - pred_mu).square() / var)).sum(-1)
    reverse_kl = (0.5 * (pred_mu - true_mu).square() / var).sum(-1)
    terms = torch.where(t == 0, decoder_nll, reverse_kl) * diffusion.num_timesteps
    per_seq = target.new_zeros((num_sequences,))
    per_seq.scatter_add_(0, seq_ids, terms)
    return per_seq.div(float(replicas)).mean(), pred


def independent_b_nll(normalized_motion, lengths, mean, std, geometry, states, scales):
    """Recompute B NLL and reductions from decoded motion using direct vector equations."""
    device, dtype = normalized_motion.device, normalized_motion.dtype
    b, frames = normalized_motion.shape[:2]
    physical = normalized_motion * std[None, None] + mean[None, None]
    joints = recover_from_ric(physical, 22)
    ankle = torch.stack((joints[:, :, 7], joints[:, :, 8]), dim=1)
    toe = torch.stack((joints[:, :, 10], joints[:, :, 11]), dim=1)
    valid = torch.arange(frames, device=device)[None, None] < lengths[:, None, None]
    ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
    unit_x = torch.zeros_like(ankle); unit_x[..., 0] = 1
    toe = torch.where(valid[..., None], toe, ankle + unit_x)
    direction = toe - ankle
    foot_len = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    direction = direction / foot_len
    world_up = torch.zeros_like(direction); world_up[..., 1] = 1
    up = world_up - (world_up * direction).sum(-1, keepdim=True) * direction
    up = up / torch.linalg.vector_norm(up, dim=-1, keepdim=True)
    g = geometry.reshape(b, 2, 3, 2)
    points = ankle[:, :, :, None] + foot_len[:, :, :, None] * (
        g[:, :, None, :, 0:1] * direction[:, :, :, None]
        + g[:, :, None, :, 1:2] * up[:, :, :, None]
    )
    point_idx = torch.where(states >= 5, 2, 1)
    selected = points.gather(3, point_idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
    height = selected[..., 1]
    air = states == 0
    hm = torch.where(air, scales['air_height_mean'], torch.zeros_like(height))
    hs = torch.where(air, scales['air_height_sd'], scales['contact_height_sd'])
    h_z2 = ((height - hm) / hs).square()
    h_nll = (0.5 * h_z2 + hs.log() + 0.5 * math.log(2 * math.pi)) * valid
    pitch = torch.asin(direction[..., 1]).reshape(b, 2, frames)
    gf = geometry.reshape(b, 2, 6)
    flat_angle = torch.atan(-((gf[..., 1] - gf[..., 3]) / (gf[..., 0] - gf[..., 2])))
    flat = (states == 1) | (states == 2)
    pm = torch.where(flat, flat_angle[..., None], scales['other_pitch_mean'])
    ps = torch.where(flat, scales['flat_pitch_sd'], scales['other_pitch_sd'])
    p_z2 = ((pitch - pm) / ps).square()
    p_nll = (0.5 * p_z2 + ps.log() + 0.5 * math.log(2 * math.pi)) * valid
    if frames > 1:
        prev_s, cur_s = states[:, :, :-1], states[:, :, 1:]
        dest_idx = torch.where(cur_s >= 5, 2, 1)
        cur_pt = points[:, :, 1:].gather(3, dest_idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        prev_pt = points[:, :, :-1].gather(3, dest_idx[..., None, None].expand(-1, -1, -1, 1, 3)).squeeze(3)
        velocity = (cur_pt[..., (0, 2)] - prev_pt[..., (0, 2)]) * 20.0
        same_region = (prev_s > 0) & (cur_s > 0) & ((prev_s - 1) // 2 == (cur_s - 1) // 2)
        stick = (prev_s == cur_s) & ((cur_s == 1) | (cur_s == 3) | (cur_s == 5))
        slide = same_region & ~stick
        stick_sd = scales['stick_speed_sd']; slide_sd = scales['slide_speed_sd']; free_sd = scales['free_speed_sd']
        sd = torch.where(stick, stick_sd, torch.where(slide, slide_sd, free_sd))
        valid_edge = valid[:, :, 1:] & valid[:, :, :-1]
        v_z2 = (velocity / sd[..., None]).square()
        v_nll = ((0.5 * v_z2 + sd[..., None].log() + 0.5 * math.log(2 * math.pi)).sum(-1)
                 * valid_edge).sum((1, 2))
    else:
        v_nll = torch.zeros((b,), device=device, dtype=dtype)
    per_seq = (h_nll.sum((1, 2)) + p_nll.sum((1, 2)) + v_nll)
    return per_seq.mean(), {'height': h_nll.sum((1, 2)).detach(),
                             'pitch': p_nll.sum((1, 2)).detach(), 'velocity': v_nll.detach()}


def independent_logz(initial, node, edge, lengths, batch_size):
    values = []
    for i in range(batch_size):
        length = lengths[2 * i]
        alpha = initial[i * 2] + node[i * 2, 0]
        for t in range(1, int(length)):
            alpha = node[i * 2, t] + torch.logsumexp(alpha[:, None] + edge[i * 2, t - 1], dim=0)
        left = torch.logsumexp(alpha, 0)
        alpha = initial[i * 2 + 1] + node[i * 2 + 1, 0]
        for t in range(1, int(length)):
            alpha = node[i * 2 + 1, t] + torch.logsumexp(alpha[:, None] + edge[i * 2 + 1, t - 1], dim=0)
        right = torch.logsumexp(alpha, 0)
        values.append(left + right)
    return torch.stack(values).mean()


def grad_stat(term, params):
    if not params:
        return {'norm': None, 'nonzero': False, 'none': 0, 'finite': True}
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    used = [g for g in grads if g is not None]
    finite = all(torch.isfinite(g).all().item() for g in used)
    norm = math.sqrt(sum(float(g.detach().float().square().sum()) for g in used)) if used else 0.0
    return {'norm': norm, 'nonzero': norm > 0, 'none': len(grads) - len(used), 'finite': finite}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this process; invoke in approved host context')
    device = torch.device('cuda:0')
    for path, expected in EXPECTED.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f'checkpoint hash mismatch: {path}: {actual}')

    torch.manual_seed(20261217); np.random.seed(20261217); random.seed(20261217)
    torch.cuda.manual_seed_all(20261217)
    mean_np = np.load(DATA / 'Mean.npy').astype(np.float32)
    std_np = np.load(DATA / 'Std.npy').astype(np.float32)
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)

    ae = AE_models['AE_Model'](input_width=67)
    ae_blob = torch.load(str(AE_PATH), map_location='cpu', weights_only=False, mmap=True)
    ae.load_state_dict(ae_blob['ae'], strict=True)
    del ae_blob
    ae.to(device).eval().requires_grad_(False)

    model = physmard_manuscript(ae_dim=ae.output_emb_width, cond_mode='text', prediction='xstart',
        use_kl=False, contact_conditioning=True, contact_attention_mode='aligned_local').to(device)
    p0_blob = load_generator(model, BASE, P0, p0_variant='ema')
    p0_names = tuple(p0_blob.get('metadata', {}).get('trainable_names', ()))
    p0_values = p0_blob.get('ema_contact', {})
    if not p0_names or set(p0_names) != set(p0_values):
        raise RuntimeError('P0 EMA delta keys differ from its recorded trainable parameter list')
    for key, value in p0_values.items():
        if not torch.equal(model.state_dict()[key].detach().cpu(), value):
            raise RuntimeError(f'P0 EMA parameter not restored: {key}')
    p0_raw_model = copy.deepcopy(model)
    p0_raw_info = load_contact_conditioning_checkpoint(p0_raw_model, p0_blob, 'raw')
    p0_raw_exact = all(torch.equal(p0_raw_model.state_dict()[key].detach().cpu(), value)
                        for key, value in p0_blob['raw_contact'].items())
    if not p0_raw_exact:
        raise RuntimeError('P0 raw delta failed exact restoration')
    del p0_raw_model
    j3 = torch.load(str(J3), map_location='cpu', weights_only=False, mmap=True)
    names = tuple(j3['metadata']['trainable_names'])
    raw_delta, ema_delta = j3['raw_contact'], j3['ema_contact']
    if set(raw_delta) != set(names) or set(ema_delta) != set(names):
        raise RuntimeError('J3 raw/EMA trainable delta names differ from checkpoint metadata')
    # Strict full-model checkpoint restoration, followed by exact raw and EMA delta checks.
    incompatible = model.load_state_dict(j3['model'], strict=False)
    allowed_missing = tuple(k for k in incompatible.missing_keys
                            if k.startswith('clip_model.') or 'ordered_state_projection.' in k)
    if set(incompatible.missing_keys) != set(allowed_missing) or incompatible.unexpected_keys:
        raise RuntimeError(f'full J3 checkpoint incompatible: {incompatible}')
    full_loaded = len(j3['model']) - len(incompatible.unexpected_keys)
    raw_result = model.load_state_dict(raw_delta, strict=False)
    if raw_result.unexpected_keys:
        raise RuntimeError(f'J3 raw delta unexpected keys: {raw_result.unexpected_keys}')
    for key, value in raw_delta.items():
        if not torch.equal(model.state_dict()[key].detach().cpu(), value):
            raise RuntimeError(f'raw checkpoint value not restored: {key}')
    ema_result = model.load_state_dict(ema_delta, strict=False)
    if ema_result.unexpected_keys:
        raise RuntimeError(f'J3 EMA delta unexpected keys: {ema_result.unexpected_keys}')
    for key, value in ema_delta.items():
        if not torch.equal(model.state_dict()[key].detach().cpu(), value):
            raise RuntimeError(f'EMA checkpoint value not restored: {key}')
    model.load_state_dict(raw_delta, strict=False)

    p3 = P3PosteriorConditioner(P3, P3_CFG, device=device)
    posterior = p3.posterior
    posterior.load_state_dict(j3['posterior'], strict=True)
    posterior.to(device)

    # Fixed two-clip held-out HumanML3D subset; use the actual training dataset loader,
    # with deterministic first-caption, unit crop, and start offset.
    clip_ids = ['005095', '013022']
    split = Path('/tmp/physmard_phase3_ids.txt'); split.write_text('\n'.join(clip_ids) + '\n')
    ds = Text2MotionDataset(mean_np, std_np, str(split), 't2m', str(DATA / 'new_joint_vecs'),
                            str(DATA / 'texts'), 4, 196, 20, evaluation=False)
    old_choice, old_randint, old_npchoice = dataset_module.random.choice, dataset_module.random.randint, dataset_module.np.random.choice
    dataset_module.random.choice = lambda seq: seq[0]
    dataset_module.random.randint = lambda low, high: low
    dataset_module.np.random.choice = lambda seq: 'single'
    try:
        rows = [ds[ds.name_list.index(mid)] for mid in clip_ids]
    finally:
        dataset_module.random.choice, dataset_module.random.randint, dataset_module.np.random.choice = old_choice, old_randint, old_npchoice
    captions = [row[0] for row in rows]
    motions = torch.as_tensor(np.stack([row[1] for row in rows]), device=device, dtype=torch.float32)
    lengths = torch.tensor([row[2] for row in rows], device=device, dtype=torch.long)
    if lengths.tolist() != [68, 140]:
        raise RuntimeError(f'fixed real clip lengths changed: {lengths.tolist()}')
    for i, mid in enumerate(clip_ids):
        raw = ds.data_dict[mid]['motion'][:int(lengths[i])]
        expected = (raw[:, :mean_np.shape[0]] - mean_np) / std_np
        if not np.allclose(motions[i, :int(lengths[i])].cpu().numpy(), expected, atol=2e-6, rtol=2e-6):
            raise RuntimeError(f'actual dataset normalization differs from independent formula for {mid}')
        if not torch.equal(motions[i, int(lengths[i]):], torch.zeros_like(motions[i, int(lengths[i]):])):
            raise RuntimeError(f'actual dataset padding is nonzero for {mid}')

    with torch.no_grad():
        latents = ae.encode(motions)
        text = model.encode_text(captions)
    ankles, toes = motion_feet(motions, lengths, mean, std)
    bsz, frames = motions.shape[:2]
    token_lengths = lengths // 4
    groups = joint_optimizer_parameter_groups(model, posterior, 'J3', names)
    geometry_noise = torch.zeros((bsz * 2, 6), device=device)
    path_rng = torch.Generator(device=device).manual_seed(321)
    geometry, states, neg_logz, d_term, posterior_diag = joint_posterior_terms(
        posterior, ankles, toes, lengths, text, path_generator=path_rng,
        geometry_noise=geometry_noise,
    )

    posterior_groups = groups['posterior']
    gen_params = [p for p in model.parameters() if p.requires_grad]
    pnames = [p for p in posterior_groups['geometry_posterior']]
    pop_params = posterior_groups['geometry_population']
    prior_params = posterior_groups['contact_prior']
    tol_params = posterior_groups['physical_tolerances']
    if len(gen_params) == 0 or not all(p.requires_grad for p in pnames + pop_params + prior_params + tol_params):
        raise RuntimeError('J3 parameter trainability policy mismatch')

    model.train()
    model.clip_model.eval()
    captured_a = {}
    original_nelbo = model.DiffMLPs.nelbo_loss
    def fixed_nelbo(self, target, condition, seq_ids, nseq, batch_mul=1, **kwargs):
        t = torch.arange(target.shape[0], device=target.device, dtype=torch.long) % self.train_diffusion.num_timesteps
        noise = torch.linspace(-0.25, 0.25, target.numel(), device=target.device, dtype=target.dtype).reshape_as(target)
        captured_a.update(target=target, condition=condition, seq_ids=seq_ids,
                          nseq=nseq, replicas=batch_mul, timesteps=t, noise=noise)
        return original_nelbo(target, condition, seq_ids, nseq, batch_mul,
                              timesteps=t, noise=noise)
    model.DiffMLPs.nelbo_loss = types.MethodType(fixed_nelbo, model.DiffMLPs)

    captured_b = {}
    original_proxy = model.differentiable_physics_proxy
    def fixed_proxy(self, latent, caps, lens, **kwargs):
        t = torch.tensor([17, 31], device=latent.device, dtype=torch.long)
        noise = torch.linspace(-0.1, 0.1, latent.numel(), device=latent.device, dtype=latent.dtype).reshape_as(latent)
        result = original_proxy(latent, caps, lens, sequence_t=t, noise=noise, **kwargs)
        captured_b.update(motion=result[0], b=result[1], metrics=result[2], timestep=result[3])
        return result
    model.differentiable_physics_proxy = types.MethodType(fixed_proxy, model)

    torch.manual_seed(20261218); torch.cuda.manual_seed_all(20261218)
    trainable_before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    post_before = {name: p.detach().clone() for name, p in posterior.named_parameters() if p.requires_grad}
    total_ab, metrics, a_term, b_term = model.forward_loss(
        latents, captions, token_lengths, decoder=lambda z: ae.decode_for_valid_lengths(z, token_lengths), mean=mean, std=std,
        geometry=geometry, contact_states=states, contact_calibration=posterior.scales(),
        return_terms=True,
    )
    objective = compose_joint_objective('J3', a_term, b_term, neg_logz, d_term)
    if not torch.allclose(objective, a_term + b_term + neg_logz + d_term, atol=0, rtol=0):
        raise RuntimeError('J3 objective composition is not A+B-C+D with C=-negative_log_measurement')

    a_reference, pred = independent_a_vlb(
        captured_a['target'], captured_a['condition'], captured_a['seq_ids'], captured_a['nseq'],
        captured_a['replicas'], captured_a['timesteps'], captured_a['noise'],
        model.DiffMLPs.train_diffusion, model.DiffMLPs.net,
    )
    b_reference, b_parts = independent_b_nll(
        captured_b['motion'], lengths * 1, mean, std, geometry,
        states[:, :, :captured_b['motion'].shape[1]], posterior.scales(),
    )
    # Independent dynamic-programming recurrence over production potentials and
    # independent multivariate-normal KL formula, with required sequence/foot reductions.
    sides = torch.arange(2, device=device).repeat(bsz)
    flat_lengths = lengths[:, None].expand(-1, 2).reshape(-1)
    q_mu, q_chol = posterior.geometry_encoder(ankles, toes, flat_lengths, sides)
    flat_text = text.repeat_interleave(2, dim=0)
    p_mu, p_chol = posterior.geometry_population(flat_text, sides)
    g_draw = q_mu  # injected zero geometry noise
    frame_ll, edge_ll = posterior.compatibility(ankles, toes, g_draw, flat_lengths)
    initial, transition = posterior.contact_prior(flat_text, g_draw, sides, frames)
    c_reference = independent_logz(initial.detach(), frame_ll.detach(),
                                   (transition + edge_ll).detach(), flat_lengths, bsz)
    q_dist = MultivariateNormal(q_mu, scale_tril=q_chol)
    p_dist = MultivariateNormal(p_mu, scale_tril=p_chol)
    d_raw = kl_divergence(q_dist, p_dist)
    d_reference = torch.relu(d_raw - 0.1).reshape(bsz, 2).sum(1).mean()

    comparisons = {
        'A_vs_independent_VLB': {'actual': float(a_term.detach()), 'independent': float(a_reference.detach())},
        'B_vs_independent_physical_NLL': {'actual': float(b_term.detach()), 'independent': float(b_reference.detach())},
        'C_log_evidence_vs_independent_logZ': {'actual': float((-neg_logz).detach()), 'independent': float(c_reference.detach())},
        'D_vs_independent_MVN_KL_floor': {'actual': float(d_term.detach()), 'independent': float(d_reference.detach())},
    }
    for key, val in comparisons.items():
        if not math.isclose(val['actual'], val['independent'], rel_tol=4e-4, abs_tol=4e-3):
            raise RuntimeError(f'independent objective check failed {key}: {val}')

    # Per-term gradient ownership (no optimizer is constructed or stepped).
    grad_report = {
        'A': {'generator': grad_stat(a_term, gen_params), 'geometry_posterior': grad_stat(a_term, pnames)},
        'B': {'generator': grad_stat(b_term, gen_params), 'geometry_posterior': grad_stat(b_term, pnames),
              'physical_tolerances': grad_stat(b_term, tol_params)},
        '-C': {'generator': grad_stat(neg_logz, gen_params), 'geometry_posterior': grad_stat(neg_logz, pnames),
               'geometry_population': grad_stat(neg_logz, pop_params),
               'contact_prior': grad_stat(neg_logz, prior_params),
               'physical_tolerances': grad_stat(neg_logz, tol_params)},
        'D': {'generator': grad_stat(d_term, gen_params), 'geometry_posterior': grad_stat(d_term, pnames),
              'geometry_population': grad_stat(d_term, pop_params),
              'contact_prior': grad_stat(d_term, prior_params),
              'physical_tolerances': grad_stat(d_term, tol_params)},
    }
    objective.backward()
    finite_backprop = all(p.grad is None or torch.isfinite(p.grad).all().item()
                          for p in list(model.parameters()) + list(posterior.parameters()))
    params_unchanged = all(torch.equal(dict(model.named_parameters())[n].detach(), v)
                           for n, v in trainable_before.items()) and all(
        torch.equal(dict(posterior.named_parameters())[n].detach(), v) for n, v in post_before.items())
    decoder_grads_none = all(p.grad is None for p in ae.parameters())

    # Exercise real frozen decoder input gradient on the actual DDIM proxy.
    latent_probe = latents.detach().clone().requires_grad_(True)
    _, b_probe, _, _ = original_proxy(
        latent_probe, captions, token_lengths, decoder=lambda z: ae.decode_for_valid_lengths(z, token_lengths), mean=mean, std=std,
        geometry=geometry.detach(), contact_states=states,
        contact_calibration={k: v.detach() for k, v in posterior.scales().items()},
        sequence_t=torch.tensor([13, 29], device=device), noise=torch.zeros_like(latent_probe),
    )
    b_probe.backward()
    decoder_input_grad = latent_probe.grad
    decoder_input_ok = decoder_input_grad is not None and torch.isfinite(decoder_input_grad).all().item() and decoder_input_grad.abs().sum().item() > 0
    decoder_param_grads_none = all(p.grad is None for p in ae.parameters())

    # Direct physical measurement must stop the geometry gradient. The separately
    # retained generator-conditioning route is measured above as B -> geometry posterior.
    proxy_motion = captured_b['motion'].detach().clone().requires_grad_(True)
    proxy_joints = recover_from_ric(proxy_motion * std[None, None] + mean[None, None], 22)
    direct_geometry = geometry.detach().clone().requires_grad_(True)
    direct_terms = model.contact_sticking_residual(
        proxy_joints, direct_geometry.reshape(bsz, 2, 6),
        states[:, :, :proxy_joints.shape[1]], lengths,
        contact_calibration=posterior.scales(), return_terms=True,
    )
    direct_sum = direct_terms['height_nll'].sum() + direct_terms['pitch_nll'].sum() + direct_terms['velocity_nll'].sum()
    direct_geom_grad = torch.autograd.grad(direct_sum, direct_geometry, retain_graph=True, allow_unused=True)[0]
    direct_tol_grads = torch.autograd.grad(direct_sum, tol_params, retain_graph=True, allow_unused=True)
    measurement_detach_ok = direct_geom_grad is None and all(g is None for g in direct_tol_grads)

    # Batch independence at the transformer/conditioner boundary with identical latents.
    model.eval()
    with torch.no_grad():
        pad_batch = torch.arange(latents.shape[-1], device=device)[None] >= token_lengths[:, None]
        contact_batch = model.contact_tokens(geometry.detach(), states, pad_batch)
        full = model(latents.transpose(1, 2), text, pad_batch, contact=contact_batch)
        n0 = int(token_lengths[0])
        pad_one = torch.zeros((1, n0), device=device, dtype=torch.bool)
        contact_one = model.contact_tokens(geometry[:1].detach(), states[:1, :, :int(lengths[0])], pad_one)
        alone = model(latents[:1, :, :n0].transpose(1, 2), text[:1], pad_one, contact=contact_one)
        batch_independence_max = float((full[:1, :n0] - alone).abs().max())

    # Actual AE mixed-length encode/decode padding comparison and CPU/GPU parity.
    with torch.no_grad():
        isolated_latents = [ae.encode(motions[i:i+1, :int(lengths[i])]) for i in range(bsz)]
        ae_encode_padding_max = max(float((latents[i:i+1, :, :isolated_latents[i].shape[-1]] - isolated_latents[i]).abs().max())
                                    for i in range(bsz))
        same_padding_latents = [ae.encode(motions[i:i+1]) for i in range(bsz)]
        ae_encode_same_padding_batch_max = max(float((latents[i:i+1] - same_padding_latents[i]).abs().max())
                                               for i in range(bsz))
        decoded_gpu = ae.decode(latents)
        ae_cpu = copy.deepcopy(ae).cpu().eval()
        cpu_latents = latents.detach().cpu()
        decoded_cpu = ae_cpu.decode(cpu_latents)
        ae_decode_cpu_gpu_max = float((decoded_gpu.detach().cpu() - decoded_cpu).abs().max())
        ae_decode_cpu_gpu_rms = float((decoded_gpu.detach().cpu() - decoded_cpu).square().mean().sqrt())
        tf32_cudnn, tf32_matmul = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        decoded_gpu_strict = ae.decode(latents)
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = tf32_cudnn, tf32_matmul
        ae_decode_strict_cpu_gpu_max = float((decoded_gpu_strict.detach().cpu() - decoded_cpu).abs().max())
        posterior_cpu = copy.deepcopy(posterior).cpu().eval()
        ankle_cpu, toe_cpu = ankles.detach().cpu(), toes.detach().cpu()
        len_cpu = flat_lengths.cpu(); side_cpu = sides.cpu()
        q_cpu, chol_cpu = posterior_cpu.geometry_encoder(ankle_cpu, toe_cpu, len_cpu, side_cpu)
        q_gpu, chol_gpu = posterior.geometry_encoder(ankles.detach(), toes.detach(), flat_lengths, sides)
        posterior_cpu_gpu_max = max(float((q_gpu.cpu() - q_cpu).abs().max()),
                                    float((chol_gpu.cpu() - chol_cpu).abs().max()))
        # Compare encoder posterior outputs under the manuscript preprocessing's
        # zero-first velocity to the historical encoder's repeated-first-interval.
        original_geometry_features = geometry_distribution_module.geometry_features
        def zero_first_velocity(ankle, toe, lens, fmean, fsd):
            features, valid_mask = original_geometry_features(ankle, toe, lens, fmean, fsd)
            features = features.clone()
            features[:, 0, 13:15] = -fmean[13:15] / fsd[13:15]
            return features, valid_mask
        geometry_distribution_module.geometry_features = zero_first_velocity
        try:
            q_zero, chol_zero = posterior.geometry_encoder(ankles.detach(), toes.detach(), flat_lengths, sides)
        finally:
            geometry_distribution_module.geometry_features = original_geometry_features
        first_velocity_q_mean_delta = float((q_gpu - q_zero).abs().max())
        first_velocity_q_chol_delta = float((chol_gpu - chol_zero).abs().max())
        # Evaluate decoded real reconstruction and independently check root-speed/depth reduction.
        decoded_motion = model.decoder_time_major(decoded_gpu)
        joints = recover_from_ric(decoded_motion * std[None, None] + mean[None, None], 22)
        evaluation = evaluate_basic_motion(joints, lengths, fps=20, floor_y=0, fixed_states=states)
        joints_np = joints.cpu().numpy(); lengths_np = lengths.cpu().numpy()
        independent_root = []
        foot_ids = [7, 10, 8, 11]
        independent_depth = []
        for i, n in enumerate(lengths_np):
            dr = np.diff(joints_np[i, :n, 0][:, (0, 2)], axis=0) * 20.0
            independent_root.append(float(np.linalg.norm(dr, axis=-1).mean()))
            independent_depth.extend(np.maximum(-joints_np[i, :n, foot_ids, 1], 0).reshape(-1).tolist())
        eval_root_err = max(abs(independent_root[i] - float(evaluation['root_speed_mps'][i])) for i in range(bsz))
        independent_pen = float(np.mean(independent_depth))
        eval_pen_err = abs(independent_pen - float(evaluation['penetration_depth_m']))

    # First-frame velocity convention on actual valid feet: historical encoder repeats
    # the next interval, while the feature-statistics routine initializes zero.
    first_velocity = (ankles[:, 1, :][:, (0, 2)] - ankles[:, 0, :][:, (0, 2)]) * 20.0
    feature_mean = posterior.geometry_encoder.feature_mean
    feature_sd = posterior.geometry_encoder.feature_sd
    first_velocity_z = first_velocity / feature_sd[13:15]
    velocity_convention = {
        'encoder_first_velocity': 'repeat first forward difference',
        'new_training_feature_statistics_first_velocity': 'repeat first forward difference',
        'loaded_checkpoint_feature_mean_velocity': posterior.geometry_encoder.feature_mean[13:15].detach().cpu().tolist(),
        'loaded_checkpoint_feature_sd_velocity': posterior.geometry_encoder.feature_sd[13:15].detach().cpu().tolist(),
        'loaded_checkpoint_statistics_note': 'retained from historical checkpoint; not recomputed on load',
        'valid_foot_examples': int(ankles.shape[0]),
        'mean_first_interval_speed_mps': float(first_velocity.norm(dim=-1).mean()),
        'max_abs_standardized_feature_discrepancy': float(first_velocity_z.abs().max()),
        'max_first_frame_encoder_feature_difference_norm': float(first_velocity_z.norm(dim=-1).max()),
        'max_q_mean_delta_zero_first_vs_historical': first_velocity_q_mean_delta,
        'max_q_cholesky_delta_zero_first_vs_historical': first_velocity_q_chol_delta,
    }

    # Matched text-only generation through the actual learned geometry population and
    # contact Markov prior, with the ordinary MAR/CFG/temperature settings.
    model.load_state_dict(ema_delta, strict=False)
    model.eval().requires_grad_(False)
    prior_rng = torch.Generator(device=device).manual_seed(9961)
    class DeploymentConditions:
        @torch.no_grad()
        def __call__(self, cond_vector, latent_lengths, padded_frames):
            return sample_text_geometry_and_states(
                posterior, posterior.contact_prior, cond_vector,
                torch.as_tensor(latent_lengths, device=device, dtype=torch.long) * 4,
                padded_frames, generator=prior_rng,
            )
    with torch.inference_mode():
        torch.manual_seed(9962); torch.cuda.manual_seed_all(9962)
        generated_latents = model.generate(
            captions, token_lengths, timesteps=18, cond_scale=4.5, temperature=1.0,
            contact_sampler=DeploymentConditions(),
        )
        generated_motion = model.decoder_time_major(ae.decode_for_valid_lengths(generated_latents, token_lengths)).float()
    generated_padding = torch.arange(generated_latents.shape[-1], device=device)[None] >= token_lengths[:, None]
    generation_ok = (
        tuple(generated_latents.shape) == (bsz, ae.output_emb_width, int(token_lengths.max()))
        and tuple(generated_motion.shape) == (bsz, int(lengths.max()), 67)
        and torch.isfinite(generated_motion).all().item()
        and not generated_latents.permute(0, 2, 1)[generated_padding].count_nonzero().item()
    )

    # One disposable J3 optimizer update exercises the real parameter groups,
    # warmup and EMA policy without mutating any pinned checkpoint-backed model.
    step_model = copy.deepcopy(model).train()
    step_model.requires_grad_(True)
    step_posterior = copy.deepcopy(posterior).to(device)
    step_policy = joint_optimizer_parameter_groups(step_model, step_posterior, 'J3', names)
    step_groups = step_policy['optimizer']
    optimizer = torch.optim.AdamW(step_groups, betas=(0.9, 0.99), weight_decay=1e-5)
    ema_copy = copy.deepcopy(step_model).eval().requires_grad_(False)
    group_parameter_ids = [id(p) for group in step_groups for p in group['params']]
    expected_parameter_ids = [id(p) for p in step_model.parameters() if p.requires_grad]
    expected_parameter_ids += [id(p) for p in step_posterior.parameters() if p.requires_grad]
    groups_exact = len(group_parameter_ids) == len(set(group_parameter_ids)) and set(group_parameter_ids) == set(expected_parameter_ids)
    ema_init_exact = all(torch.equal(p.detach(), dict(ema_copy.named_parameters())[n].detach())
                         for n, p in step_model.named_parameters())
    model_copy_before = {n: p.detach().clone() for n, p in step_model.named_parameters()}
    posterior_copy_before = {n: p.detach().clone() for n, p in step_posterior.named_parameters()}
    step_geom, step_states, step_neglogz, step_d, _ = joint_posterior_terms(
        step_posterior, ankles, toes, lengths, text,
        path_generator=torch.Generator(device=device).manual_seed(712),
        geometry_noise=geometry_noise,
    )
    step_model.train(); step_model.clip_model.eval()
    _, _, step_a, step_b = step_model.forward_loss(
        latents, captions, token_lengths,
        decoder=lambda z: ae.decode_for_valid_lengths(z, token_lengths),
        mean=mean, std=std, geometry=step_geom, contact_states=step_states,
        contact_calibration=step_posterior.scales(), return_terms=True,
    )
    step_total = compose_joint_objective('J3', step_a, step_b, step_neglogz, step_d)
    optimizer.zero_grad(set_to_none=True)
    step_total.backward()
    pre_step_grad_finite = all(p.grad is None or torch.isfinite(p.grad).all().item()
                               for p in list(step_model.parameters()) + list(step_posterior.parameters()))
    selected_before = {n: model_copy_before[n] for n in names}
    frozen_names = [n for n in model_copy_before if n not in set(names)]
    frozen_name = frozen_names[0]
    frozen_value = model_copy_before[frozen_name]
    for group in optimizer.param_groups:
        group['lr'] = group['initial_lr'] * (1.0 / 75.0)
    optimizer.step()
    changed_selected = [n for n in names if not torch.equal(dict(step_model.named_parameters())[n].detach(), selected_before[n])]
    model_after_step = dict(step_model.named_parameters())
    frozen_unchanged = all(torch.equal(model_after_step[n].detach(), model_copy_before[n])
                           for n in frozen_names)
    ema_probe = names[0]
    ema_old = dict(ema_copy.named_parameters())[ema_probe].detach().clone()
    raw_new = dict(step_model.named_parameters())[ema_probe].detach().clone()
    update_ema_named(step_model, ema_copy, names, 0.99)
    ema_expected = ema_old * 0.99 + raw_new * 0.01
    ema_formula_exact = torch.allclose(dict(ema_copy.named_parameters())[ema_probe].detach(),
                                       ema_expected, atol=1e-7, rtol=1e-7)
    ema_frozen_unchanged = torch.equal(dict(ema_copy.named_parameters())[frozen_name].detach(), frozen_value)
    posterior_changed = [n for n, p in step_posterior.named_parameters()
                         if not torch.equal(p.detach(), posterior_copy_before[n])]
    disposable_step = {
        'objective_finite': bool(torch.isfinite(step_total).item()),
        'pre_step_gradients_finite': bool(pre_step_grad_finite),
        'optimizer_groups_disjoint_complete': bool(groups_exact),
        'optimizer_group_sizes': [len(g['params']) for g in step_groups],
        'learning_rates_step1': [float(g['lr']) for g in step_groups],
        'linear_warmup_scale_step1_of_75': 1.0 / 75.0,
        'ema_initially_matches_raw': bool(ema_init_exact),
        'changed_generator_parameter_count': len(changed_selected),
        'changed_posterior_parameter_count': len(posterior_changed),
        'all_frozen_generator_parameters_unchanged': bool(frozen_unchanged),
        'ema_decay_099_formula_within_tolerance': bool(ema_formula_exact),
        'ema_frozen_parameter_unchanged': bool(ema_frozen_unchanged),
        'frozen_ae_parameters_have_no_gradients': all(p.grad is None for p in ae.parameters()),
        'pinned_checkpoint_models_untouched': bool(params_unchanged),
    }

    result = {
        'device': torch.cuda.get_device_name(device), 'cuda': True,
        'checkpoint_sha256': EXPECTED, 'j3_step': int(j3['step']),
        'checkpoint_restore': {
            'full_model_tensor_keys_loaded': full_loaded,
            'full_model_allowed_missing_keys': list(allowed_missing),
            'p0_metadata_trainable_names': len(p0_names), 'p0_ema_delta_restored_exactly': True,
            'p0_raw_delta_restored_exactly': p0_raw_exact,
            'p0_raw_keys_loaded': len(p0_raw_info['loaded_keys']),
            'j3_trainable_names': len(names), 'raw_delta_keys_exact': True,
            'ema_delta_keys_exact': True, 'posterior_strict_load': True, 'ae_strict_load': True,
        },
        'real_clips': [{'id': clip_ids[i], 'caption': captions[i], 'frames': int(lengths[i]),
                        'valid_tokens': int(token_lengths[i])} for i in range(bsz)],
        'preprocessing': {'actual_dataset_matches_independent_normalization': True,
                          'padding_zero': True, 'mean_std_hashes': {
                              'mean': sha256(DATA/'Mean.npy'), 'std': sha256(DATA/'Std.npy')}},
        'objective': {
            'A': float(a_term.detach()), 'B': float(b_term.detach()),
            'C_log_evidence': float((-neg_logz).detach()), 'D': float(d_term.detach()),
            'total': float(objective.detach()), 'native_reconstruction_mse': float(metrics['native_reconstruction_mse']),
            'physics_timestep_mean_diagnostic': float(metrics['physics_timestep_mean']),
            'independent_checks': comparisons,
            'B_parts_nats': {k: float(v.mean()) for k, v in b_parts.items()},
            'diffusion_timestep_capture': captured_a['timesteps'].detach().cpu().tolist(),
            'B_sequence_timesteps': captured_b['timestep'].detach().cpu().tolist(),
            'posterior_state_occupancy': posterior_diag['state_occupancy'].detach().cpu().tolist(),
        },
        'gradient_ownership': grad_report,
        'post_backward_finite': finite_backprop,
        'parameters_unchanged_no_optimizer_step': params_unchanged,
        'frozen_decoder_parameter_gradients_none': decoder_grads_none and decoder_param_grads_none,
        'frozen_decoder_input_gradient_finite_nonzero': bool(decoder_input_ok),
        'physical_measurement_geometry_and_tolerance_detach': bool(measurement_detach_ok),
        'batch_independence_max_abs': batch_independence_max,
        'ae_encode_mixed_padding_max_abs_vs_isolated': ae_encode_padding_max,
        'ae_encode_batch_independence_same_fixed_padding_max_abs': ae_encode_same_padding_batch_max,
        'ae_decode_cpu_gpu_max_abs': ae_decode_cpu_gpu_max,
        'ae_decode_cpu_gpu_rms': ae_decode_cpu_gpu_rms,
        'ae_decode_cpu_gpu_max_abs_tf32_disabled': ae_decode_strict_cpu_gpu_max,
        'posterior_encoder_cpu_gpu_max_abs': posterior_cpu_gpu_max,
        'text_prior_generation': {'passed': bool(generation_ok), 'MAR': 18, 'CFG': 4.5,
                                  'temperature': 1.0, 'latents_shape': list(generated_latents.shape),
                                  'motion_shape': list(generated_motion.shape),
                                  'hard_pseudo_reorder': False},
        'disposable_optimizer_step': disposable_step,
        'evaluation': {'production_root_speed_mps': evaluation['root_speed_mps'].detach().cpu().tolist(),
                       'independent_root_speed_max_abs_error': eval_root_err,
                       'production_penetration_depth_m': float(evaluation['penetration_depth_m']),
                       'independent_penetration_depth_abs_error': eval_pen_err,
                       'contact_coverage': evaluation['contact_coverage'],
                       'b6_support_speed_mps': evaluation['b6_support_speed_mps']},
        'first_frame_velocity_convention': velocity_convention,
        'pinned_checkpoint_models_no_optimizer_update': bool(params_unchanged),
    }
    out_dir = ROOT / 'research/verified-physmard/final_suite'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'final_actual_checkpoint_real_motion_results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
