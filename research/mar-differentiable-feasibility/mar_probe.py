"""Differentiable MAR sampler feasibility probe on existing trained checkpoints.

Example (from repository root):
  PYTHONPATH=. python research/mar-differentiable-feasibility/mar_probe.py \
    --device cuda:0 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt \
    --weights raw --outer 4 --inner 4 --batch 1 --checkpoint-activations

No optimizer steps or checkpoint writes are performed. Only compact CSV/JSON
diagnostics are written under the selected output directory.
"""
import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from models.AE import AE_models
from models.MARDM import MARDM_models, cosine_schedule
from models.DiffMLPs import DiffMLPs_models
from models.foot_contact import ContactModel
from models.physical_likelihood import physical_nll
from diffusions.diffusion import create_diffusion


ROOT = Path(__file__).resolve().parents[2]
PANEL = Path('/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/contact_panels/panel_A2_2000.npz')
AE_CKPT = Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
POST_CKPT = Path('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt')
PRIOR_CKPT = Path('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt')
NORM = Path('/home/sogang/jaehoon/MARDM/datasets/HumanML3D')


def load_models(checkpoint_path, weight_kind, device):
    # The saved panel already contains the real CLIP features, so do not load CLIP.
    from models.MARDM import MARDM
    MARDM.load_and_freeze_clip = lambda *args: None
    contact = ContactModel()
    model = MARDM_models['MARDM-DDPM-XL'](
        ae_dim=512, cond_mode='text', temporal_stride=4, contact_model=contact
    )
    ck = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=True)
    key = 'mardm' if weight_kind == 'raw' else 'ema_mardm'
    missing, unexpected = model.load_state_dict(ck[key], strict=False)
    if unexpected or any(not k.startswith('clip_model.') for k in missing):
        raise RuntimeError(f'checkpoint mismatch missing={missing}, unexpected={unexpected}')
    del ck
    model.to(device).eval()

    ae = AE_models['AE_Model'](input_width=67)
    ae_ck = torch.load(AE_CKPT, map_location='cpu', weights_only=False)
    ae.load_state_dict(ae_ck['ae'], strict=True)
    del ae_ck
    ae.to(device).eval().requires_grad_(False)

    posterior = ContactModel()
    post_ck = torch.load(POST_CKPT, map_location='cpu', weights_only=True)
    posterior.load_state_dict(post_ck['state_dict'], strict=True)
    posterior.to(device).eval().requires_grad_(False)
    prior = ContactModel()
    prior_ck = torch.load(PRIOR_CKPT, map_location='cpu', weights_only=True)
    prior.load_state_dict(prior_ck['state_dict'], strict=True)
    prior.to(device).eval().requires_grad_(False)
    return model, ae, posterior, prior


def load_panel(indices, device):
    with np.load(PANEL, allow_pickle=False) as f:
        lengths = torch.as_tensor(f['lengths'][indices], device=device, dtype=torch.long)
        text = torch.as_tensor(f['text_features'][indices], device=device, dtype=torch.float32)
        geometry = torch.as_tensor(f['geometry'][indices], device=device, dtype=torch.float32)
        states = torch.as_tensor(f['states'][indices], device=device, dtype=torch.long)
        captions = f['captions'][indices].tolist()
        gt_world = torch.as_tensor(f['gt_world'][indices], device=device, dtype=torch.float32)
    return text, lengths, geometry, states, captions, gt_world


def contact_condition(source, posterior, prior, text, lengths, geometry, states, gt_world):
    if source == 'saved':
        return geometry, states
    if source == 'prior':
        geom, st = prior.sample_prior(text, lengths, states.shape[-1])
        return geom, st
    b, frames = gt_world.shape[:2]
    ankle = gt_world[:, :, [7, 8]].transpose(1, 2).reshape(2 * b, frames, 3)
    toe = gt_world[:, :, [10, 11]].transpose(1, 2).reshape(2 * b, frames, 3)
    sides = torch.arange(2, device=text.device).repeat(b)
    geom, st = posterior.sample_posterior(
        ankle, toe, lengths.repeat_interleave(2), sides, text.repeat_interleave(2, 0)
    )
    return geom.reshape(b, 12), st.reshape(b, 2, frames)


def ranked_masks(lengths, max_len, outer, device, seed):
    b = len(lengths)
    torch.manual_seed(seed)
    pad = torch.arange(max_len, device=device)[None] >= lengths[:, None]
    priority = torch.rand(b, max_len, device=device).masked_fill(pad, 1e5)
    ranks = priority.argsort(1).argsort(1)
    t = torch.linspace(0, 1, outer, device=device)
    counts = (cosine_schedule(t)[:, None] * lengths[None]).round().long().clamp_min(1)
    masks = ranks[None] < counts[..., None]
    return pad, masks


def differentiable_rollout(model, text, lengths, geometry, states, masks, diff,
                           trim, use_checkpoint, method, seed=2901):
    b, l = masks.shape[1:]
    dev = text.device
    z = model.mask_latent.expand(b, l, -1).clone()
    z = z.masked_fill((torch.arange(l, device=dev)[None] >= lengths[:, None])[..., None], 0.)
    plans = model.contact_condition(geometry, states, l)
    transitions = torch.cat((masks, torch.zeros_like(masks[:1])), dim=0)
    outputs, token_predictions, network_calls = [], 0, 0
    for i in range(masks.shape[0]):
        active = masks[i]
        keep = active & ~transitions[i + 1] if trim else active
        n = int(keep.sum())
        if n == 0:
            continue
        token_predictions += n
        z = torch.where(active[..., None], model.mask_latent, z)
        c = model.forward(z, text, torch.arange(l, device=dev)[None] >= lengths[:, None])[keep]
        cond = plans[keep]
        noise_shape = (int(active.sum()), model.ae_dim)
        select = keep[active]
        # Dedicated generator makes common random numbers independent of token trimming.
        gen = torch.Generator(device=dev).manual_seed(seed + i * 1009)

        def chain(cond_c, cond_p):
            x = torch.randn(noise_shape, device=dev, generator=gen)[select]
            kwargs = dict(c=cond_c, physical_condition=cond_p)
            for j in reversed(range(diff.num_timesteps)):
                t = torch.full((len(x),), j, device=dev, dtype=torch.long)
                if method == 'ddim':
                    # eta=0; the initial x noise is the only stochastic input.
                    x = diff.ddim_sample(model.DiffMLPs.net, x, t, clip_denoised=False,
                                         model_kwargs=kwargs, eta=0.)['sample']
                else:
                    out = diff.p_mean_variance(model.DiffMLPs.net, x, t,
                                               clip_denoised=False, model_kwargs=kwargs)
                    eps = torch.randn(noise_shape, device=dev, generator=gen)[select]
                    x = out['mean'] + (t != 0).float()[:, None] * torch.exp(.5 * out['log_variance']) * eps
            return x

        y = checkpoint(chain, c, cond, use_reentrant=False) if use_checkpoint else chain(c, cond)
        outputs.append(y)
        network_calls += n * diff.num_timesteps
        z = z.clone()
        z[keep] = y
    return z, outputs, token_predictions, network_calls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--weights', choices=('raw', 'ema'), default='raw')
    p.add_argument('--outer', type=int, default=4)
    p.add_argument('--inner', type=int, default=4)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--method', choices=('ddim', 'ddpm'), default='ddim')
    p.add_argument('--checkpoint-activations', action='store_true')
    p.add_argument('--trim', action='store_true')
    p.add_argument('--indices', type=int, nargs='*')
    p.add_argument('--contact-source', choices=('saved', 'posterior', 'prior'), default='posterior')
    p.add_argument('--output', type=Path, default=ROOT / 'research/mar-differentiable-feasibility/results')
    a = p.parse_args()
    if not (2 <= a.outer <= 18 and 2 <= a.inner <= 50 and 1 <= a.batch <= 256):
        p.error('outer 2..18, inner 2..50, batch 1..256 required')
    if not torch.cuda.is_available() and torch.device(a.device).type == 'cuda':
        raise RuntimeError('CUDA requested but unavailable in the project environment')
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    torch.set_num_threads(2)
    ids = a.indices if a.indices is not None else list(range(a.batch))
    if len(ids) != a.batch:
        p.error('--indices count must equal --batch')
    text, lengths, geometry, states, captions, gt_world = load_panel(ids, dev)
    model, ae, posterior, prior = load_models(a.checkpoint, a.weights, dev)
    geometry, states = contact_condition(a.contact_source, posterior, prior,
                                         text, lengths, geometry, states, gt_world)
    max_frames = int(lengths.max())
    if max_frames % 4:
        max_frames = min(196, ((max_frames + 3) // 4) * 4)
    token_len = max_frames // 4
    lengths_tok = ((lengths + 3) // 4).clamp_max(token_len)
    states = states[:, :, :max_frames]
    model.diffmlps_batch_mul = 1
    diff = create_diffusion(timestep_respacing=str(a.inner), noise_schedule='cosine',
                            predict_xstart=True, learn_sigma=False)
    pad, masks = ranked_masks(lengths_tok, token_len, a.outer, dev, seed=192)
    model.zero_grad(set_to_none=True)
    if dev.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(dev)
    start = time.perf_counter()
    z, rounds, token_predictions, network_calls = differentiable_rollout(
        model, text, lengths_tok, geometry, states, masks, diff, a.trim,
        a.checkpoint_activations, a.method)
    decoded = ae.decode(z.transpose(1, 2)).transpose(1, 2)
    mean = torch.as_tensor(np.load(NORM / 'Mean.npy'), device=dev, dtype=torch.float32)
    std = torch.as_tensor(np.load(NORM / 'Std.npy'), device=dev, dtype=torch.float32)
    # Fixed common scale 1.0: posterior_variance == c_pidm. Residual terms are
    # reported individually; no timestep-dependent variance is selected.
    terms = physical_nll(decoded, lengths, mean, std, geometry, states,
                         posterior.observation_likelihood, torch.ones(len(lengths), device=dev), 1.0)
    loss = sum(terms.values())
    if dev.type == 'cuda': torch.cuda.synchronize()
    forward_end = time.perf_counter()
    for y in rounds:
        y.retain_grad()
    z.retain_grad()
    loss.backward()
    if dev.type == 'cuda': torch.cuda.synchronize()
    end = time.perf_counter()
    named = dict(model.named_parameters())
    grad_names = ['DiffMLPs.net.physical_embed.weight', 'input_process.poseEmbedding.weight',
                  'MARTransformer.0.adaLN_modulation.1.weight']
    grads = {n: float(named[n].grad.norm()) if named[n].grad is not None else None for n in grad_names}
    row = dict(checkpoint=str(a.checkpoint), weights=a.weights, panel_ids=ids, captions=captions,
               device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
               batch=a.batch, frames=max_frames, outer=a.outer, inner=a.inner, method=a.method,
               contact_source=a.contact_source,
               trim=a.trim, activation_checkpoint=a.checkpoint_activations,
               token_predictions=token_predictions, diffusion_network_calls=network_calls,
               forward_seconds=forward_end-start, backward_seconds=end-forward_end,
               total_seconds=end-start, motions_per_second=a.batch/(end-start),
               peak_allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20 if dev.type == 'cuda' else None,
               peak_reserved_mib=torch.cuda.max_memory_reserved(dev)/2**20 if dev.type == 'cuda' else None,
               loss=float(loss.detach()), components={k:float(v.detach()) for k,v in terms.items()},
               generated_latent_grad_norm=float(z.grad.norm()) if z.grad is not None else None,
               round_output_grad_norms=[float(y.grad.norm()) if y.grad is not None else None for y in rounds],
               parameter_grad_norms=grads, all_grads_finite=all(v is not None and np.isfinite(v) for v in grads.values()))
    a.output.mkdir(parents=True, exist_ok=True)
    name = f"{a.weights}_{a.method}_o{a.outer}_i{a.inner}_b{a.batch}_{'trim' if a.trim else 'full'}_{'ckpt' if a.checkpoint_activations else 'plain'}.json"
    (a.output / name).write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row, indent=2), flush=True)


if __name__ == '__main__':
    main()
