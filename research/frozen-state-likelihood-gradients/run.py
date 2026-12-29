"""Frozen-checkpoint diagnostics for the revised state-dependent contact likelihood.

No model or optimizer state is updated. Run from repository root with the MARDM
environment, e.g. ``python research/frozen-state-likelihood-gradients/run.py --mode sanity``.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/four-arm-contact-conditioning"))
import run as fourarm
from models.physical_likelihood import physical_nll, gaussian_nll
from models.foot_contact.geometry import (
    STICK, SLIDE, FREE, classify_contact_transitions, foot_measurements,
    horizontal_support_velocities, support_indices,
)
from utils.motion_process import recover_from_ric

PANEL = Path("/disk2/janine/mardm_prescribed_contact_execution")
OUT = ROOT / "research/frozen-state-likelihood-gradients/results"
CPIDM = 0.0003890523122530724
EFFECTIVE_VARIANCE = 0.01416739659238634
ARMS = "ABCD"
STEPS = (1000, 2000)
SEEDS = tuple(range(2026122901, 2026122909))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def objective_terms(decoded, lengths, mean, std, geometry, states, obs, variance, c_pidm):
    """Return P0..P3 and revised component likelihoods, with P0 delegated exactly."""
    variance = torch.as_tensor(variance, device=decoded.device, dtype=decoded.dtype)
    p0_parts = physical_nll(decoded, lengths, mean, std, geometry, states, obs, variance, c_pidm)
    p0 = sum(p0_parts.values())
    batch, frames = decoded.shape[:2]
    lengths = torch.as_tensor(lengths, device=decoded.device, dtype=torch.long)
    valid = torch.arange(frames, device=decoded.device)[None] < lengths[:, None]
    states = states[..., :frames]
    joints = recover_from_ric(decoded.float() * std + mean, 22)
    ankle = joints[:, :, [7, 8]].transpose(1, 2)
    toe = joints[:, :, [10, 11]].transpose(1, 2)
    foot_valid = valid[:, None].expand(-1, 2, -1)
    ankle = torch.where(foot_valid[..., None], ankle, 0.)
    unit = torch.zeros_like(ankle); unit[..., 0] = 1.
    toe = torch.where(foot_valid[..., None], toe, ankle + unit)
    points, pitch, flat_pitch = foot_measurements(
        ankle.reshape(batch * 2, frames, 3), toe.reshape(batch * 2, frames, 3),
        geometry.reshape(batch * 2, 6), pitch_mask=((states == 1) | (states == 2)).reshape(batch * 2, frames),
    )
    points = points.reshape(batch, 2, frames, 3, 3)
    pitch = pitch.squeeze(-1).reshape(batch, 2, frames)
    flat_pitch = flat_pitch.reshape(batch, 2, 1)
    scale = torch.sqrt(torch.as_tensor(variance, device=decoded.device, dtype=decoded.dtype) / c_pidm)
    if scale.ndim == 0: scale = scale.expand(batch)
    scales = obs.scales()
    pad_h = points[:, :, :, 1, 1]
    air = (states == 0) & foot_valid
    air_nll = gaussian_nll(pad_h - scales["air_height_mean"], scales["air_height_sd"], air, scale)
    flat = ((states == 1) | (states == 2)) & foot_valid
    other = (states != 1) & (states != 2) & foot_valid
    other_pitch_nll = gaussian_nll(
        pitch - scales["other_pitch_mean"], scales["other_pitch_sd"], other, scale
    )
    # P0 already contains the flat pitch term; P2 adds only the non-flat states.
    velocities = horizontal_support_velocities(points)
    cls = classify_contact_transitions(states[..., :-1], states[..., 1:])
    edge_valid = foot_valid[..., :-1] & foot_valid[..., 1:]
    ids = support_indices(states[..., 1:])
    velocity = velocities.gather(3, ids[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
    slide = (cls == SLIDE) & edge_valid
    free = (cls == FREE) & edge_valid
    slide_nll = gaussian_nll(velocity, scales["slide_speed_sd"], slide[..., None], scale)
    free_nll = gaussian_nll(velocity, scales["free_speed_sd"], free[..., None], scale)
    p1 = p0 + air_nll
    p2 = p1 + other_pitch_nll + slide_nll + free_nll - p0_parts["penetration"]
    p3 = p2 + p0_parts["penetration"]
    return {"P0": p0, "P1": p1, "P2": p2, "P3": p3,
            "p0_height": p0_parts["height"], "p0_pitch": p0_parts["pitch"],
            "p0_stick_velocity": p0_parts["velocity"], "penetration": p0_parts["penetration"],
            "air_height": air_nll, "other_pitch": other_pitch_nll,
            "slide_velocity": slide_nll, "free_velocity": free_nll}


def sanity(device):
    # Synthetic nondegenerate feet exercise geometry invariances and exact P0 parity.
    model, ae, posterior, _ = fourarm.load_runtime("A", device)
    obs = posterior.observation_likelihood
    geom = posterior.smpl_mean.reshape(1, 12)
    ankle = torch.tensor([[[0., .12, 0.], [.01, .12, 0.]],
                          [[0., .22, .02], [.01, .22, .02]]], device=device)
    toe = ankle + torch.tensor([[[.22, 0., 0.], [.22, 0., 0.]]], device=device)
    points, _, _ = foot_measurements(ankle, toe, geom.reshape(2, 6))
    h = points[..., 1].min(-1).values
    shift = torch.tensor([[[.8, 0., -.4], [.8, 0., -.4]]], device=device)
    ph = foot_measurements(ankle + shift, toe + shift, geom.reshape(2, 6))[0][..., 1].min(-1).values
    pv = foot_measurements(ankle + torch.tensor([0., .1, 0.], device=device), toe + torch.tensor([0., .1, 0.], device=device), geom.reshape(2, 6))[0][..., 1].min(-1).values
    assert torch.allclose(ph, h, atol=1e-6)
    assert torch.allclose(pv - h, torch.full_like(h, .1), atol=1e-6)
    hh = points[..., 1].amin(-1)
    swapped = points.flip(0)[..., 1].amin(-1)
    assert torch.allclose(swapped, hh.flip(0), atol=1e-6)
    # Real decoder path sanity on a stored motion and equality to evaluator world recovery.
    f = next((PANEL / "step_2000/arm_A").glob("*/seed_2026122901.npz"))
    with np.load(f, allow_pickle=False) as z: rec = {k: z[k] for k in z.files}
    mean_np, std_np = fourarm.dataset_and_normalization()[1:]
    mean = torch.as_tensor(mean_np, device=device); std = torch.as_tensor(std_np, device=device)
    native = torch.as_tensor(rec["native"][None], device=device)
    decoded_n = (native - mean) / std
    a = posterior.observation_likelihood
    direct_world = recover_from_ric(decoded_n * std + mean, 22)
    stored_world = torch.as_tensor(rec["world"][None], device=device)
    parity = float((direct_world - stored_world).abs().max())
    states = torch.as_tensor(rec["states"][None], device=device)
    g = torch.as_tensor(rec["geometry"][None], device=device)
    x = decoded_n.detach().clone().requires_grad_(True)
    terms = objective_terms(x, torch.tensor([len(rec["native"])], device=device), mean, std, g, states, a, EFFECTIVE_VARIANCE, CPIDM)
    p0_parts = physical_nll(x, torch.tensor([len(rec["native"])], device=device), mean, std, g, states, a,
                            torch.tensor(EFFECTIVE_VARIANCE, device=device), CPIDM)
    err = float(abs(float(terms["P0"].detach()) - float(sum(p0_parts.values()).detach())))
    grad = torch.autograd.grad(terms["P3"], x)[0]
    finite = bool(torch.isfinite(grad).all()) and float(grad.norm()) > 0
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "support_horizontal_translation_height_error_m": float((ph-h).abs().max()),
              "support_vertical_0p1_height_error_m": float(((pv-h)-.1).abs().max()),
              "left_right_geometry_swap_check": "passed", "minimum_landmark_enumeration_check": "passed",
              "saved_native_world_recovery_max_abs": parity, "P0_value_parity_abs": err,
              "P3_gradient_finite_nonzero": finite, "P3_latent_input_grad_norm": float(grad.norm()),
              "scales": {k: float(v.detach().cpu()) for k,v in a.scales().items()},
              "c_pidm": CPIDM, "effective_generated_variance": EFFECTIVE_VARIANCE}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def load_arm(arm, step, device):
    model, ae, posterior, trainable = fourarm.load_runtime(arm, device)
    path = fourarm.OUTPUT / f"arm_{arm}/checkpoint_{step:04d}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    expected = set(saved["trainable_names"])
    if set(saved["trainable"]) != expected:
        raise RuntimeError(f"saved trainable tensors differ from manifest: {set(saved['trainable']) ^ expected}")
    missing, unexpected = model.load_state_dict(saved["trainable"], strict=False)
    if unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model, ae, posterior, trainable, saved, path


def native(args, device):
    arm, step = args.arm, args.step
    model, ae, posterior, trainable, saved, path = load_arm(arm, step, device)
    dataset, mean_np, std_np = fourarm.dataset_and_normalization()
    mean = torch.as_tensor(mean_np, device=device); std = torch.as_tensor(std_np, device=device)
    stream = fourarm.TrainingStream(len(dataset), fourarm.SEED + 400)
    fourarm.seed_all(fourarm.SEED + 850000)
    batch = fourarm.batch_from(dataset, stream.take(16, len(dataset)), device, mean, std)
    captions, motion, lengths = batch
    # Contact posterior and text are fixed identically across arms/checkpoints.
    fourarm.seed_all(fourarm.SEED + 850001)
    with torch.no_grad():
        latents = ae.encode(motion)
        joints = recover_from_ric(motion * std + mean, 22)
        b, frames = motion.shape[:2]
        ankle = joints[:, :, [7,8]].transpose(1,2).reshape(b*2, frames, 3)
        toe = joints[:, :, [10,11]].transpose(1,2).reshape(b*2, frames, 3)
        text = model.encode_text(captions)
        geometry, states = posterior.sample_posterior(ankle, toe, lengths.repeat_interleave(2),
            torch.arange(2, device=device).repeat(b), text.repeat_interleave(2, dim=0))
        geometry = geometry.reshape(b, -1); states = states.reshape(b, 2, frames)
    token_lengths = lengths // ae.temporal_stride
    diffusion = model.DiffMLPs.train_diffusion
    # One identical native masked prediction realization, then stratify its sampled t values.
    if args.timestep < 0 or args.timestep >= diffusion.num_timesteps:
        raise ValueError(f"timestep must be in [0, {diffusion.num_timesteps - 1}]")
    times = torch.full((model.diffmlps_batch_mul, b), args.timestep, device=device, dtype=torch.long)
    # Reset exact common RNG immediately before the existing forward implementation (mask/noise).
    fourarm.seed_all(fourarm.SEED + 850010)
    recon, pred = model.forward_loss(latents, captions, token_lengths, geometry, states, times, cond_vector=text)
    r, b, tok, dim = pred.shape
    decoded_n = ae.decode(pred.reshape(r*b, tok, dim).transpose(1,2))
    variances = torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped, device=device))[times.reshape(-1)]
    all_states = states.repeat(r, 1, 1); all_geom = geometry.repeat(r,1); all_lens = lengths.repeat(r)
    parts = objective_terms(decoded_n, all_lens, mean, std, all_geom, all_states,
                            posterior.observation_likelihood, variances, CPIDM)
    baseline_pair = pred.new_zeros(())
    pair_gradients = None
    if arm in "CD":
        cache = fourarm.pair_cache()
        ids = np.arange(4)
        baseline_pair = fourarm.pair_loss(model, cache, ids, device,
            torch.Generator(device=device).manual_seed(fourarm.SEED + 850002))
        pair_gradients = torch.autograd.grad(baseline_pair, trainable, retain_graph=True, allow_unused=True)
    base_grad = torch.autograd.grad(recon, trainable, retain_graph=True, allow_unused=True)
    phys_grads = {k: torch.autograd.grad(parts[k], trainable, retain_graph=True, allow_unused=True) for k in ("P0","P1","P2","P3","air_height","other_pitch","slide_velocity","free_velocity","penetration")}
    coeff = json.loads((ROOT / "research/four-arm-contact-conditioning/calibration.json").read_text())["coefficient"] if arm in "CD" else 0.
    def flat(gs): return torch.cat([(g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)) for g,p in zip(gs,trainable)])
    g_rec = flat(base_grad); g_pair = flat(pair_gradients) if pair_gradients else torch.zeros_like(g_rec)
    base = g_rec + coeff*g_pair
    # Disposable AdamW copies preserve each checkpoint's moments and step count.
    def counterfactual(gradient_tuple):
        shadow = [nn.Parameter(p.detach().clone()) for p in trainable]
        opt = torch.optim.AdamW(shadow, lr=1e-3)
        opt.load_state_dict(copy.deepcopy(saved["optimizer"]))
        for p, g0 in zip(shadow, gradient_tuple):
            p.grad = None if g0 is None else g0.detach().clone()
        pre = torch.sqrt(sum((p.grad.square().sum() for p in shadow if p.grad is not None), torch.zeros((), device=device)))
        torch.nn.utils.clip_grad_norm_(shadow, 1.0)
        post = torch.sqrt(sum((p.grad.square().sum() for p in shadow if p.grad is not None), torch.zeros((), device=device)))
        opt.step()
        delta = torch.cat([(p.detach() - orig.detach()).reshape(-1) for p, orig in zip(shadow, trainable)])
        return delta, float(pre), float(post)
    def tuple_add(a, b):
        return tuple((x if x is not None else torch.zeros_like(p)) + (y if y is not None else torch.zeros_like(p))
                     for x,y,p in zip(a,b,trainable))
    base_tuple = tuple((x if x is not None else torch.zeros_like(p)) + coeff*(y if y is not None else torch.zeros_like(p))
                       for x,y,p in zip(base_grad, pair_gradients or [None]*len(trainable), trainable))
    baseline_delta, baseline_pre, baseline_post = counterfactual(base_tuple)
    rows=[]
    for label, gs in phys_grads.items():
        gp=flat(gs); total=base+gp
        g0, g1, g2, g3 = (flat(phys_grads[k]) for k in ("P0", "P1", "P2", "P3"))
        gair = flat(phys_grads["air_height"])
        d10, d20, d30 = g1-g0, g2-g0, g3-g0
        total_tuple = tuple_add(base_tuple, gs)
        update, pre_clip, post_clip = counterfactual(total_tuple)
        dot=lambda a,b: float(torch.dot(a,b)/(a.norm()*b.norm())) if a.norm()>0 and b.norm()>0 else float("nan")
        rows.append({"arm":arm,"step":step,"loss_component":label,"t_mean":float(times.float().mean()),
            "baseline_grad_norm":float(base.norm()),"recon_grad_norm":float(g_rec.norm()),
            "paired_grad_norm":float(g_pair.norm()),"paired_coefficient":coeff,
            "physics_grad_norm":float(gp.norm()),"physics_over_baseline":float(gp.norm()/base.norm()),
            "air_over_p0":float(gair.norm()/g0.norm()) if g0.norm()>0 else float("nan"),
            "air_over_baseline":float(gair.norm()/base.norm()) if base.norm()>0 else float("nan"),
            "P1minusP0_over_P0":float(d10.norm()/g0.norm()) if g0.norm()>0 else float("nan"),
            "P2minusP0_over_P0":float(d20.norm()/g0.norm()) if g0.norm()>0 else float("nan"),
            "P3minusP0_over_P0":float(d30.norm()/g0.norm()) if g0.norm()>0 else float("nan"),
            "air_P0_difference_error":float((d10-gair).norm()),
            "P3_P2_penetration_difference_error":float(((g3-g2)-flat(phys_grads["penetration"])).norm()),
            "cos_physics_baseline":dot(gp,base),"combined_grad_norm":float(total.norm()),
            "cos_combined_baseline":dot(total,base),"gradient_clip_scale":min(1.,1./max(float(total.norm()),1e-30)),
            "adam_preclip_norm":pre_clip,"adam_postclip_norm":post_clip,
            "adam_update_norm":float(update.norm()),
            "adam_update_cos_baseline":dot(update,baseline_delta),
            "adam_update_relative_difference_baseline":float((update-baseline_delta).norm()/baseline_delta.norm()) if baseline_delta.norm()>0 else float("nan"),
            "baseline_adam_preclip_norm":baseline_pre,"baseline_adam_postclip_norm":baseline_post,
            "reconstruction_loss":float(recon.detach()),"paired_loss":float(baseline_pair.detach()),
            "physics_nll":float(parts[label].detach()),"times":json.dumps(times.cpu().tolist())})
    out=OUT/f"native_{arm}_{step}_t{args.timestep:04d}.csv"; OUT.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(json.dumps({"arm":arm,"step":step,"timestep":args.timestep,"num_timesteps":diffusion.num_timesteps,
                      "posterior_variance":float(torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped,device=device))[args.timestep]),
                      "checkpoint":str(path),"sha256":sha(path),"device":torch.cuda.get_device_name(device),"rows":rows},indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("sanity","native"),required=True)
    p.add_argument("--arm",choices=tuple(ARMS),default="A")
    p.add_argument("--step",type=int,choices=STEPS,default=1000)
    p.add_argument("--timestep",type=int,default=499)
    p.add_argument("--timesteps",default="",help="comma-separated native replay strata")
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args(); device=torch.device(a.device)
    if device.type=="cuda": torch.cuda.set_device(device)
    if a.mode=="sanity": sanity(device)
    elif a.timesteps:
        import gc
        for t in [int(x) for x in a.timesteps.split(",") if x]:
            a.timestep=t
            native(a,device)
            gc.collect()
            if device.type=="cuda": torch.cuda.empty_cache()
    else: native(a,device)

if __name__=="__main__": main()
