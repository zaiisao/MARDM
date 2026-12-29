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
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/four-arm-contact-conditioning"))
import run as fourarm
from models.physical_likelihood import physical_nll, gaussian_nll
from models.MARDM import cosine_schedule
from models.foot_contact.geometry import (
    STICK, SLIDE, FREE, classify_contact_transitions, foot_measurements,
    horizontal_support_velocities, support_indices,
)
from utils.motion_process import recover_from_ric
from utils.train_utils import lengths_to_mask

PANEL = Path("/disk2/janine/mardm_prescribed_contact_execution")
OUT = ROOT / "research/frozen-state-likelihood-gradients/results"
CPIDM = 0.0003890523122530724
EFFECTIVE_VARIANCE = 0.01416739659238634
ARMS = "ABCD"
STEPS = (1000, 2000)
SEEDS = tuple(range(2026122901, 2026122909))
PLAN_MANIFEST = ROOT / "research/frozen-state-likelihood-gradients/plan_manifest.json"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def objective_terms(decoded, lengths, mean, std, geometry, states, obs, variance, c_pidm,
                   pitch_mask=None):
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
    # The revised non-flat pitch term must see the actual pitch on every valid
    # frame. Callers testing the old masking behavior may supply its flat mask.
    if pitch_mask is None:
        pitch_mask = foot_valid
    points, pitch, flat_pitch = foot_measurements(
        ankle.reshape(batch * 2, frames, 3), toe.reshape(batch * 2, frames, 3),
        geometry.reshape(batch * 2, 6), pitch_mask=pitch_mask.reshape(batch * 2, frames),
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
            "slide_velocity": slide_nll, "free_velocity": free_nll,
            "air_height_residual": pad_h - scales["air_height_mean"],
            "air_height_mask": air, "likelihood_scale": scale}


def pitch_geometry_sanity(scales, device):
    """Validate pitch masking, non-flat gradients, finite differences and zero residual."""
    ankle = torch.tensor([[[0., .20, 0.]] * 6], device=device)
    toe_dy = torch.tensor([[0., .03, -.05, .08, -.10, .12]], device=device, requires_grad=True)
    toe = torch.stack((torch.full_like(toe_dy, .25), .20 + toe_dy,
                       torch.zeros_like(toe_dy)), dim=-1)
    geom = torch.tensor([[.1, 0., 0., 0., 0., 0.]], device=device)
    valid = torch.tensor([[True, True, True, True, True, False]], device=device)
    states = torch.tensor([[1, 2, 3, 4, 0, 6]], device=device)
    other = (((states != 1) & (states != 2) & valid)[..., None])
    pitch = foot_measurements(ankle, toe, geom, pitch_mask=valid)[1]
    sd, mu = scales["other_pitch_sd"], scales["other_pitch_mean"]
    loss = gaussian_nll(pitch - mu, sd, other, torch.ones(1, device=device))
    grad = torch.autograd.grad(loss, toe_dy, retain_graph=True)[0]

    eps = 1e-4
    with torch.no_grad():
        yp, ym = toe_dy.detach().clone(), toe_dy.detach().clone()
        yp[0, 2] += eps; ym[0, 2] -= eps
        def evaluate_pitch(y):
            t = torch.stack((torch.full_like(y, .25), .20 + y,
                             torch.zeros_like(y)), dim=-1)
            p = foot_measurements(ankle, t, geom, pitch_mask=valid)[1]
            return gaussian_nll(p - mu, sd, other, torch.ones(1, device=device))
        fd = float((evaluate_pitch(yp) - evaluate_pitch(ym)) / (2 * eps))
    analytic = float(grad[0, 2])

    flat = ((states == 1) | (states == 2)) & valid
    pitch_flat = foot_measurements(ankle, toe, geom, pitch_mask=flat)[1]
    flat_value_error = float((pitch[flat] - pitch_flat[flat]).abs().max())
    flat_full_grad = torch.autograd.grad(pitch[flat].square().sum(), toe_dy, retain_graph=True)[0]
    flat_masked_grad = torch.autograd.grad(pitch_flat[flat].square().sum(), toe_dy, retain_graph=True)[0]

    yzero = toe_dy.detach().clone().requires_grad_(True)
    tzero = torch.stack((torch.full_like(yzero, .25), .20 + yzero,
                         torch.zeros_like(yzero)), dim=-1)
    pzero = foot_measurements(ankle, tzero, geom, pitch_mask=valid)[1]
    zero_loss = gaussian_nll(pzero - pzero.detach(), sd, other, torch.ones(1, device=device))
    zero_grad = torch.autograd.grad(zero_loss, yzero)[0]
    vertical = torch.tensor([[[0., 0., 0.]]], device=device)
    degenerate_rejected = False
    try:
        foot_measurements(vertical, vertical + torch.tensor([[[0., 1., 0.]]], device=device), geom)
    except ValueError:
        degenerate_rejected = True
    selected = other.squeeze(-1)
    pitches = pitch.squeeze(-1)[selected]
    return {
        "valid_nonflat_pitch_values_rad": pitches.detach().cpu().tolist(),
        "valid_nonflat_pitch_std_rad": float(pitches.std(unbiased=False)),
        "nonflat_pitch_gradient_finite_nonzero": bool(torch.isfinite(grad).all() and grad[selected].norm() > 0),
        "nonflat_pitch_gradient_norm": float(grad[selected].norm()),
        "nonflat_pitch_finite_difference": {"epsilon": eps, "autograd": analytic,
                "central_difference": fd, "relative_error": abs(analytic-fd)/max(abs(analytic),1e-12)},
        "flat_pitch_value_error": flat_value_error,
        "flat_pitch_gradient_max_abs_error": float((flat_full_grad-flat_masked_grad).abs().max()),
        "padded_pitch_gradient_abs": float(grad[0, 5].abs()),
        "zero_residual_gradient_norm": float(zero_grad.norm()),
        "vertical_foot_degenerate_geometry_rejected": degenerate_rejected,
    }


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
    f = PANEL / "step_2000/arm_A/02_lift_left_early/seed_2026122901.npz"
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
    legacy_flat_mask = (states == 1) | (states == 2)
    legacy_terms = objective_terms(x, torch.tensor([len(rec["native"])], device=device), mean, std,
                                   g, states, a, EFFECTIVE_VARIANCE, CPIDM, pitch_mask=legacy_flat_mask)
    p0_parts = physical_nll(x, torch.tensor([len(rec["native"])], device=device), mean, std, g, states, a,
                            torch.tensor(EFFECTIVE_VARIANCE, device=device), CPIDM)
    err = float(abs(float(terms["P0"].detach()) - float(sum(p0_parts.values()).detach())))
    grad_p0 = torch.autograd.grad(terms["P0"], x, retain_graph=True)[0]
    grad_p0_ref = torch.autograd.grad(sum(p0_parts.values()), x, retain_graph=True)[0]
    grad_parity = float((grad_p0-grad_p0_ref).abs().max())
    p0_legacy_value = float((terms["P0"]-legacy_terms["P0"]).abs())
    p0_legacy_grad = torch.autograd.grad(legacy_terms["P0"], x, retain_graph=True)[0]
    p0_legacy_grad_error = float((grad_p0-p0_legacy_grad).abs().max())
    p1_legacy_value = float((terms["P1"]-legacy_terms["P1"]).abs())
    p1_grad = torch.autograd.grad(terms["P1"], x, retain_graph=True)[0]
    p1_legacy_grad = torch.autograd.grad(legacy_terms["P1"], x, retain_graph=True)[0]
    p1_legacy_grad_error = float((p1_grad-p1_legacy_grad).abs().max())
    nonflat_grad = torch.autograd.grad(terms["other_pitch"], x, retain_graph=True)[0]
    padded_x = torch.cat((x.detach(), x.detach()), dim=0).requires_grad_(True)
    padded_terms = objective_terms(padded_x, torch.tensor([x.shape[1], x.shape[1]-2], device=device),
                                   mean, std, g.repeat(2, 1, 1), states.repeat(2, 1, 1),
                                   a, EFFECTIVE_VARIANCE, CPIDM)
    padded_grad = torch.autograd.grad(padded_terms["other_pitch"], padded_x)[0]
    padded_pitch_error = float(padded_grad[1, -2:].abs().max())
    grad = torch.autograd.grad(terms["P3"], x)[0]
    finite = bool(torch.isfinite(grad).all()) and float(grad.norm()) > 0
    direction = grad / grad.norm().clamp_min(1e-20)
    eps = 2e-3
    with torch.no_grad():
        fp = objective_terms(x.detach()+eps*direction, torch.tensor([len(rec["native"])], device=device), mean, std, g, states, a, EFFECTIVE_VARIANCE, CPIDM)["P3"]
        fm = objective_terms(x.detach()-eps*direction, torch.tensor([len(rec["native"])], device=device), mean, std, g, states, a, EFFECTIVE_VARIANCE, CPIDM)["P3"]
        fd = float((fp-fm)/(2*eps))
    analytic = float((grad*direction).sum())
    # A separate real frozen-AE latent check confirms the decoder-side graph.
    z_ae = ae.encode((native - mean) / std).detach().requires_grad_(True)
    decoded_from_ae = ae.decode(z_ae)
    ae_terms = objective_terms(decoded_from_ae, torch.tensor([len(rec["native"])], device=device),
                               mean, std, g, states, a, EFFECTIVE_VARIANCE, CPIDM)
    zgrad = torch.autograd.grad(ae_terms["P3"], z_ae)[0]
    zdir = zgrad / zgrad.norm().clamp_min(1e-20)
    zfd_checks=[]
    for zeps in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
        with torch.no_grad():
            zfp = objective_terms(ae.decode(z_ae + zeps*zdir), torch.tensor([len(rec["native"])], device=device),
                                  mean, std, g, states, a, EFFECTIVE_VARIANCE, CPIDM)["P3"]
            zfm = objective_terms(ae.decode(z_ae - zeps*zdir), torch.tensor([len(rec["native"])], device=device),
                                  mean, std, g, states, a, EFFECTIVE_VARIANCE, CPIDM)["P3"]
            zfd_checks.append({"epsilon_latent":zeps,"central_difference":float((zfp-zfm)/(2*zeps))})
    zanalytic = float((zgrad*zdir).sum())
    sd = obs.scales()
    htest = torch.tensor([0., float(sd["air_height_mean"].detach()) + .05], device=device, requires_grad=True)
    air_test = -torch.distributions.Normal(sd["air_height_mean"],sd["air_height_sd"]).log_prob(htest).sum()
    gh = torch.autograd.grad(air_test, htest)[0]
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "support_horizontal_translation_height_error_m": float((ph-h).abs().max()),
              "support_vertical_0p1_height_error_m": float(((pv-h)-.1).abs().max()),
              "left_right_geometry_swap_check": "passed", "minimum_landmark_enumeration_check": "passed",
              "saved_native_world_recovery_max_abs": parity, "P0_value_parity_abs": err,
              "P0_gradient_parity_max_abs": grad_parity,
              "P0_old_flat_mask_value_parity_abs": p0_legacy_value,
              "P0_old_flat_mask_gradient_max_abs": p0_legacy_grad_error,
              "P1_old_flat_mask_value_parity_abs": p1_legacy_value,
              "P1_old_flat_mask_gradient_max_abs": p1_legacy_grad_error,
              "actual_nonflat_pitch_gradient_norm": float(nonflat_grad.norm()),
              "padded_frame_nonflat_pitch_gradient_max_abs": padded_pitch_error,
              "synthetic_pitch_checks": pitch_geometry_sanity(a.scales(), device),
              "P3_gradient_finite_nonzero": finite, "P3_latent_input_grad_norm": float(grad.norm()),
              "P3_directional_finite_difference": {"epsilon_normalized":eps,"autograd":analytic,"central_difference":fd,
                    "relative_error":abs(fd-analytic)/max(abs(analytic),1e-12)},
              "frozen_AE_latent_gradient_norm": float(zgrad.norm()),
              "frozen_AE_latent_directional_finite_difference": {"autograd":zanalytic,"checks":[
                    {**q,"relative_error":abs(q["central_difference"]-zanalytic)/max(abs(zanalytic),1e-12)}
                    for q in zfd_checks]},
              "air_height_gradient_at_ground_and_above_mu": gh.detach().cpu().tolist(),
              "slide_to_stick_gradient_precision_ratio_same_velocity": float((sd["stick_speed_sd"]/sd["slide_speed_sd"]).square().detach()),
              "free_to_stick_gradient_precision_ratio_same_velocity": float((sd["stick_speed_sd"]/sd["free_speed_sd"]).square().detach()),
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
    expected_missing = set(model.state_dict()) - expected
    if set(missing) != expected_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: unexpected missing={set(missing)^expected_missing}, unexpected={unexpected}")
    return model, ae, posterior, trainable, saved, path


def adam_delta_export(arm, step, batch_seed, saved, model, trainable, baseline_delta, family_updates, checkpoint_path, delta_dir):
    """Write only disposable adapter displacements, never model or optimizer state."""
    by_id = {id(param): name for name, param in model.named_parameters()}
    names = [by_id.get(id(param)) for param in trainable]
    if any(name is None for name in names) or set(names) != set(saved["trainable_names"]):
        raise RuntimeError("optimizer parameter objects do not match checkpoint trainable names")
    def split(flat):
        result, offset = {}, 0
        for name, param in zip(names, trainable):
            n = param.numel()
            result[name] = flat[offset:offset+n].reshape(param.shape).detach().cpu().clone()
            offset += n
        if offset != flat.numel():
            raise RuntimeError("AdamW displacement size mismatch")
        return result
    f1 = {}
    for k, (delta, _, _, _) in family_updates["F1"].items():
        label = "k_equal_sd" if abs(k - (0.07805517315864563 / 0.020287618041038513)**2) < 1e-8 else f"k{float(k):g}"
        f1[label] = {"k": float(k), "parameters": split(delta)}
    payload = {"arm": arm, "step": step, "batch_seed": batch_seed,
               "checkpoint_sha256": sha(checkpoint_path), "trainable_names": names,
               "baseline": split(baseline_delta), "F1": f1}
    delta_dir = Path(delta_dir); delta_dir.mkdir(parents=True, exist_ok=True)
    out = delta_dir / f"{arm}_{step}_batch{batch_seed}.pt"
    torch.save(payload, out)
    print(f"saved disposable deltas: {out}", flush=True)


def native(args, device):
    arm, step = args.arm, args.step
    seed_offset = int(args.batch_seed) * 100_000
    model, ae, posterior, trainable, saved, path = load_arm(arm, step, device)
    # The original optimizer updates adapters only. Temporarily enable the frozen
    # non-CLIP backbone solely to measure hypothetical gradient reachability.
    for name, param in model.named_parameters():
        param.requires_grad_(not name.startswith("clip_model."))
    diff_shared = [p for n,p in model.named_parameters()
                   if n.startswith("DiffMLPs.net.") and n != "DiffMLPs.net.physical_embed.weight"]
    mar_shared = [p for n,p in model.named_parameters()
                  if n.startswith(("MARTransformer.", "input_process.", "position_enc.", "cond_emb.", "mask_latent"))]
    dataset, mean_np, std_np = fourarm.dataset_and_normalization()
    mean = torch.as_tensor(mean_np, device=device); std = torch.as_tensor(std_np, device=device)
    stream = fourarm.TrainingStream(len(dataset), fourarm.SEED + 400 + seed_offset)
    fourarm.seed_all(fourarm.SEED + 850000 + seed_offset)
    batch = fourarm.batch_from(dataset, stream.take(16, len(dataset)), device, mean, std)
    captions, motion, lengths = batch
    # Contact posterior and text are fixed identically across arms/checkpoints.
    fourarm.seed_all(fourarm.SEED + 850001 + seed_offset)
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
    if not args.mixed_timestep and (args.timestep < 0 or args.timestep >= diffusion.num_timesteps):
        raise ValueError(f"timestep must be in [0, {diffusion.num_timesteps - 1}]")
    if args.mixed_timestep:
        fourarm.seed_all(fourarm.SEED + 850009 + seed_offset)
        times = torch.randint(diffusion.num_timesteps, (model.diffmlps_batch_mul, b), device=device)
        args.timestep = -1
    else:
        times = torch.full((model.diffmlps_batch_mul, b), args.timestep, device=device, dtype=torch.long)
    # Reset exact common RNG immediately before the existing forward implementation (mask/noise).
    fourarm.seed_all(fourarm.SEED + 850010 + seed_offset)
    recon, pred = model.forward_loss(latents, captions, token_lengths, geometry, states, times, cond_vector=text)
    r, b, tok, dim = pred.shape
    decoded_n = ae.decode(pred.reshape(r*b, tok, dim).transpose(1,2))
    variances = torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped, device=device))[times.reshape(-1)]
    all_states = states.repeat(r, 1, 1); all_geom = geometry.repeat(r,1); all_lens = lengths.repeat(r)
    parts = objective_terms(decoded_n, all_lens, mean, std, all_geom, all_states,
                            posterior.observation_likelihood, variances, CPIDM)
    baseline_pair = pred.new_zeros(())
    pair_gradients = None
    pair_diff_grads = pair_mar_grads = None
    if arm in "CD":
        cache = fourarm.pair_cache()
        ids = np.arange(4)
        baseline_pair = fourarm.pair_loss(model, cache, ids, device,
            torch.Generator(device=device).manual_seed(fourarm.SEED + 850002))
        pair_gradients = torch.autograd.grad(baseline_pair, trainable, retain_graph=True, allow_unused=True)
        pair_diff_grads = torch.autograd.grad(baseline_pair, diff_shared, retain_graph=True, allow_unused=True)
        pair_mar_grads = torch.autograd.grad(baseline_pair, mar_shared, retain_graph=True, allow_unused=True)
    base_grad = torch.autograd.grad(recon, trainable, retain_graph=True, allow_unused=True)
    rec_diff_grads = torch.autograd.grad(recon, diff_shared, retain_graph=True, allow_unused=True)
    rec_mar_grads = torch.autograd.grad(recon, mar_shared, retain_graph=True, allow_unused=True)
    names = ("P0","P1","P2","P3","p0_height","p0_pitch","p0_stick_velocity",
             "air_height","other_pitch","slide_velocity","free_velocity","penetration")
    phys_grads = {k: torch.autograd.grad(parts[k], trainable, retain_graph=True, allow_unused=True) for k in names}
    output_grads = {k: torch.autograd.grad(parts[k], decoded_n, retain_graph=True)[0] for k in names}
    latent_grads = {k: torch.autograd.grad(parts[k], pred, retain_graph=True)[0] for k in names}
    diff_grads = {k: torch.autograd.grad(parts[k], diff_shared, retain_graph=True, allow_unused=True) for k in names}
    mar_grads = {k: torch.autograd.grad(parts[k], mar_shared, retain_graph=True, allow_unused=True) for k in names}
    coeff = json.loads((ROOT / "research/four-arm-contact-conditioning/calibration.json").read_text())["coefficient"] if arm in "CD" else 0.
    def flat(gs): return torch.cat([(g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)) for g,p in zip(gs,trainable)])
    def group_norm(gs):
        vals = [g.detach().square().sum() for g in gs if g is not None]
        return float(torch.sqrt(sum(vals, torch.zeros((), device=device)))) if vals else 0.0
    def group_flat(gs, params):
        return torch.cat([(g.detach().reshape(-1) if g is not None else torch.zeros_like(q).reshape(-1))
                          for g,q in zip(gs,params)]) if params else torch.zeros(0,device=device)
    def dot(a,b): return float(torch.dot(a,b)/(a.norm()*b.norm())) if a.norm()>0 and b.norm()>0 else float("nan")
    # The arm baseline includes paired supervision for C/D; compute that baseline
    # separately for each frozen shared pathway as well as for applied adapters.
    base_diff = tuple((x if x is not None else torch.zeros_like(p)) + coeff*(y if y is not None else torch.zeros_like(p))
                      for x,y,p in zip(rec_diff_grads, pair_diff_grads or [None]*len(diff_shared), diff_shared))
    base_mar = tuple((x if x is not None else torch.zeros_like(p)) + coeff*(y if y is not None else torch.zeros_like(p))
                     for x,y,p in zip(rec_mar_grads, pair_mar_grads or [None]*len(mar_shared), mar_shared))
    g_rec = flat(base_grad); g_pair = flat(pair_gradients) if pair_gradients else torch.zeros_like(g_rec)
    base = g_rec + coeff*g_pair
    # Disposable AdamW copies preserve each checkpoint's moments and step count.
    original_trainable=[p.detach().clone() for p in trainable]
    def state_fingerprint(value, h):
        if torch.is_tensor(value):
            tensor=value.detach().cpu().contiguous()
            h.update(str((tuple(tensor.shape),str(tensor.dtype))).encode())
            h.update(tensor.numpy().tobytes())
        elif isinstance(value,dict):
            for key in sorted(value,key=repr):
                state_fingerprint(key,h);state_fingerprint(value[key],h)
        elif isinstance(value,(list,tuple)):
            for item in value: state_fingerprint(item,h)
        else: h.update(repr(value).encode())
    optimizer_fingerprint=hashlib.sha256()
    state_fingerprint(saved["optimizer"],optimizer_fingerprint)
    optimizer_fingerprint_before=optimizer_fingerprint.hexdigest()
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
    def tuple_add(a, b, b_scale=1.):
        # Preserve None: AdamW skips parameters with no gradient, including decay.
        out=[]
        for x,y in zip(a,b):
            if y is None or b_scale == 0:
                out.append(x)
            elif x is None:
                out.append(None if b_scale == 0 else y * b_scale)
            else:
                out.append(x + y * b_scale)
        return tuple(out)
    base_tuple = tuple_add(base_grad, pair_gradients or [None]*len(trainable), coeff)
    baseline_delta, baseline_pre, baseline_post = counterfactual(base_tuple)
    baseline_repeat, _, _ = counterfactual(base_tuple)
    baseline_repeat_error=float((baseline_repeat-baseline_delta).abs().max())
    # Fixed-variance counterfactuals share this one forward/backward realization.
    # Only the already-computed AIR gradient is rescaled for each k.
    scales = posterior.observation_likelihood.scales()
    sigma_air = float(scales["air_height_sd"].detach())
    sigma_contact = float(scales["contact_height_sd"].detach())
    air_mean = float(scales["air_height_mean"].detach())
    multipliers = (0., 1., 4., 10., (sigma_air/sigma_contact)**2, 25., 32., 100.)
    family_keys = {"F1":"P0", "F2":"P2", "F3":"P3"}
    metric_grads = {"reconstruction":flat(base_grad), "paired":flat(pair_gradients) if pair_gradients else torch.zeros_like(base),
                    "arm_baseline":base,
                    **{k:flat(phys_grads[k]) for k in names}}
    metric_grads["grounded_height"]=metric_grads.pop("p0_height")
    metric_grads["flat_pitch"]=metric_grads.pop("p0_pitch")
    explicit_air10=gaussian_nll(parts["air_height_residual"],scales["air_height_sd"],parts["air_height_mask"],
                                parts["likelihood_scale"]/10.**.5)
    explicit_air10_grad=torch.autograd.grad(explicit_air10,trainable,retain_graph=True,allow_unused=True)
    air10_identity_error=float((flat(explicit_air10_grad)-10.*flat(phys_grads["air_height"])).norm())
    p1_identity_error=float((flat(tuple_add(phys_grads["P0"],phys_grads["air_height"]))-flat(phys_grads["P1"])).norm())
    p0_tuple=tuple_add(base_tuple,phys_grads["P0"])
    p0_delta,p0_pre,p0_post=counterfactual(p0_tuple)
    # Absolute AIR NLL values reuse the residual and valid-state mask from this
    # same likelihood evaluation; only its Gaussian standard deviation changes.
    variance_rows=[]
    trainable_names=list(saved["trainable_names"])
    direct_ids=[i for i,n in enumerate(trainable_names) if n.endswith("DiffMLPs.net.physical_embed.weight")]
    mar_ids=[i for i,n in enumerate(trainable_names) if "contact_adapter" in n]
    def grad_group_norm(gs, ids):
        return float(torch.sqrt(sum((gs[i].detach().square().sum() for i in ids if gs[i] is not None),torch.zeros((),device=device))))
    def delta_group_norm(delta, ids):
        return float(torch.sqrt(sum((delta[sum(p.numel() for p in trainable[:i]):sum(p.numel() for p in trainable[:i+1])].square().sum()
                                     for i in ids),torch.zeros((),device=device))))
    family_updates={}
    for fam, base_key in family_keys.items():
        base_phys = phys_grads[base_key]
        # F2/F3 at k=0 remove the original AIR contribution; F1 uses P0.
        f0 = tuple_add(base_phys, phys_grads["air_height"], -1.) if fam in ("F2","F3") else base_phys
        updates={}
        for k in multipliers:
            family_grad = tuple_add(f0, phys_grads["air_height"], k)
            total_tuple = tuple_add(base_tuple, family_grad)
            delta, pre, post = counterfactual(total_tuple)
            updates[k]=(delta, pre, post, total_tuple)
        family_updates[fam]=updates
    if args.delta_dir:
        adam_delta_export(arm, step, args.batch_seed, saved, model, trainable, baseline_delta,
                          family_updates, path, args.delta_dir)
    # Compare direct-MLP and MAR-side components against the same arm baseline.
    for fam, updates in family_updates.items():
        base_key=family_keys[fam]
        f0=tuple_add(phys_grads[base_key],phys_grads["air_height"],-1.) if fam in ("F2","F3") else phys_grads[base_key]
        d0=updates[0.][0]
        d1=updates[1.][0]
        for k,(delta,pre,post,total_tuple) in updates.items():
            raw=flat(total_tuple)
            clipped_scale=min(1.,1./max(float(raw.norm()),1e-30))
            air_nll_k=None if k==0 else float(gaussian_nll(parts["air_height_residual"],scales["air_height_sd"],parts["air_height_mask"],
                     torch.sqrt(variances / CPIDM) / (k**.5)).detach())
            air_nll_1=float(parts["air_height"].detach())
            obj0=float(parts["P0"].detach()) if fam=="F1" else float(parts[base_key].detach())-air_nll_1
            objective_nll_k=obj0+(0. if air_nll_k is None else air_nll_k)
            row={"arm":arm,"step":step,"timestep":args.timestep,"batch_seed":args.batch_seed,
                 "mixed_timestep":args.mixed_timestep,"times":json.dumps(times.cpu().tolist()),"family":fam,"k":k,
                 "sigma_air_m":sigma_air,"sigma_air_k_m":(None if k==0 else sigma_air/(k**.5)),
                 "sigma_contact_m":sigma_contact,"mu_air_m":air_mean,
                 "objective_nll_k":objective_nll_k,"air_nll_k":air_nll_k,
                 "k1_P1_gradient_identity_error":p1_identity_error,
                 "explicit_k10_air_gradient_scaling_error":air10_identity_error,
                 "identical_optimizer_input_update_max_abs_error":baseline_repeat_error,
                 "delta_base_norm":float(baseline_delta.norm()),"delta_P0_norm":float(p0_delta.norm()),
                 "delta_base_preclip_norm":baseline_pre,"delta_base_postclip_norm":baseline_post,
                 "delta_P0_preclip_norm":p0_pre,"delta_P0_postclip_norm":p0_post,
                 "delta_base_direct_update_norm":delta_group_norm(baseline_delta,direct_ids),
                 "delta_base_mar_update_norm":delta_group_norm(baseline_delta,mar_ids),
                 "delta_P0_direct_update_norm":delta_group_norm(p0_delta,direct_ids),
                 "delta_P0_mar_update_norm":delta_group_norm(p0_delta,mar_ids),
                 "none_gradient_parameter_count":sum(g is None for g in total_tuple),
                 "delta_base_cos_baseline":1.,"delta_P0_cos_baseline":dot(p0_delta,baseline_delta),
                 "delta_base_relative_difference_P0":float((baseline_delta-p0_delta).norm()/p0_delta.norm()) if p0_delta.norm()>0 else float("nan"),
                 "delta_P0_relative_difference_base":float((p0_delta-baseline_delta).norm()/baseline_delta.norm()) if baseline_delta.norm()>0 else float("nan"),
                 "combined_grad_norm_preclip":float(raw.norm()),"clip_multiplier":clipped_scale,
                 "combined_grad_norm_postclip":float(raw.norm()*clipped_scale),"adamw_update_norm":float(delta.norm()),
                 "combined_gradient_cos_reconstruction":dot(raw,metric_grads["reconstruction"]),
                 "combined_gradient_cos_arm_baseline":dot(raw,metric_grads["arm_baseline"]),
                 "air_gradient_norm":flat(phys_grads["air_height"]).norm().item(),
                 "update_cos_baseline":dot(delta,baseline_delta),
                 "relative_update_difference_baseline":float((delta-baseline_delta).norm()/baseline_delta.norm()) if baseline_delta.norm()>0 else float("nan"),
                 "relative_update_difference_P0":float((delta-p0_delta).norm()/p0_delta.norm()) if p0_delta.norm()>0 else float("nan"),
                 "relative_update_difference_family_k1":float((delta-updates[1.][0]).norm()/updates[1.][0].norm()) if updates[1.][0].norm()>0 else float("nan"),
                 "relative_update_difference_family_k0":float((delta-d0).norm()/d0.norm()) if d0.norm()>0 else float("nan"),
                 "raw_gradient_air_direction_dot":float(torch.dot(flat(phys_grads["air_height"]),raw)),
                 "raw_gradient_air_crossover_k":float(-torch.dot(flat(phys_grads["air_height"]),flat(tuple_add(base_tuple,f0)))/(flat(phys_grads["air_height"]).square().sum())) if flat(phys_grads["air_height"]).square().sum()>0 else float("nan"),
                 "adamw_air_direction_dot":float(torch.dot(flat(phys_grads["air_height"]),delta)),
                 "direct_projection_grad_norm":grad_group_norm(total_tuple,direct_ids),
                 "mar_side_grad_norm":grad_group_norm(total_tuple,mar_ids),
                 "direct_projection_update_norm":delta_group_norm(delta,direct_ids),
                 "mar_side_update_norm":delta_group_norm(delta,mar_ids)}
            # First-order objective responses at one fixed, unscaled reference.
            def metric_dot(g, d): return float(torch.dot(g,d)) if g.numel()==d.numel() else float("nan")
            for metric,g in metric_grads.items():
                row[f"baseline_predicted_change_{metric}"]=metric_dot(g,baseline_delta)
                row[f"P0_predicted_change_{metric}"]=metric_dot(g,p0_delta)
                row[f"predicted_change_{metric}"]=metric_dot(g,delta)
                row[f"increment_family_k_minus_0_{metric}"]=metric_dot(g,delta-d0)
                row[f"increment_family_k_minus_baseline_{metric}"]=metric_dot(g,delta-baseline_delta)
            variance_rows.append(row)
    model_unchanged_max_abs=max(float((p.detach()-ref).abs().max()) for p,ref in zip(trainable,original_trainable))
    optimizer_fingerprint_after=hashlib.sha256()
    state_fingerprint(saved["optimizer"],optimizer_fingerprint_after)
    optimizer_unchanged=(optimizer_fingerprint_before==optimizer_fingerprint_after.hexdigest())
    for row in variance_rows:
        row["original_model_parameter_max_abs_change"]=model_unchanged_max_abs
        row["saved_optimizer_state_unchanged"]=optimizer_unchanged
    batch_tag=f"_b{args.batch_seed}" if args.batch_seed else ""
    time_tag="mixed" if args.mixed_timestep else f"t{args.timestep:04d}"
    varpath=OUT/f"variance_sweep_{arm}_{step}_{time_tag}{batch_tag}.csv"
    with varpath.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=variance_rows[0].keys());w.writeheader();w.writerows(variance_rows)
    rows=[]
    for label, gs in phys_grads.items():
        gp=flat(gs); total=base+gp
        g0, g1, g2, g3 = (flat(phys_grads[k]) for k in ("P0", "P1", "P2", "P3"))
        gair = flat(phys_grads["air_height"])
        d10, d20, d30 = g1-g0, g2-g0, g3-g0
        total_tuple = tuple_add(base_tuple, gs)
        update, pre_clip, post_clip = counterfactual(total_tuple)
        diff_phys = group_flat(diff_grads[label], diff_shared)
        mar_phys = group_flat(mar_grads[label], mar_shared)
        diff_base = group_flat(base_diff, diff_shared)
        mar_base = group_flat(base_mar, mar_shared)
        rows.append({"arm":arm,"step":step,"loss_component":label,"t_mean":float(times.float().mean()),
            "decoded_motion_grad_norm":float(output_grads[label].norm()),
            "predicted_latent_grad_norm":float(latent_grads[label].norm()),
            "trainable_condition_grad_norm":float(gp.norm()),
            "shared_diffusion_mlp_grad_norm":group_norm(diff_grads[label]),
            "shared_mar_transformer_grad_norm":group_norm(mar_grads[label]),
            "shared_diffusion_recon_grad_norm":float(diff_base.norm()),
            "shared_mar_recon_grad_norm":float(mar_base.norm()),
            "shared_diffusion_physics_over_recon":float(diff_phys.norm()/diff_base.norm()) if diff_base.norm()>0 else float("nan"),
            "shared_mar_physics_over_recon":float(mar_phys.norm()/mar_base.norm()) if mar_base.norm()>0 else float("nan"),
            "shared_diffusion_cos_recon":dot(diff_phys,diff_base),
            "shared_mar_cos_recon":dot(mar_phys,mar_base),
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
    out=OUT/f"native_{arm}_{step}_{time_tag}{batch_tag}.csv"; OUT.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    posterior_schedule=torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped,device=device))
    if args.mixed_timestep:
        variance_report={str(int(t)):float(posterior_schedule[int(t)]) for t in torch.unique(times).cpu()}
    else:
        variance_report=float(posterior_schedule[args.timestep])
    print(json.dumps({"arm":arm,"step":step,"timestep":args.timestep,"num_timesteps":diffusion.num_timesteps,
                      "posterior_variance":variance_report,
                      "checkpoint":str(path),"sha256":sha(path),"device":torch.cuda.get_device_name(device),"rows":rows},indent=2))


def differentiable_generation(args, device):
    """Replay native 18x50 DDPM with activation checkpointing; no outer no_grad."""
    arm, step = args.arm, args.step
    model, ae, posterior, trainable, saved, path = load_arm(arm, step, device)
    direct_param=model.DiffMLPs.net.physical_embed.weight
    mar_params=list(model.contact_adapter.parameters()) if model.contact_adapter is not None else []
    model.eval()
    manifest = json.loads(PLAN_MANIFEST.read_text())["plans"]
    mean=torch.as_tensor(np.load(fourarm.DATA / "Mean.npy").astype(np.float32),device=device)
    std=torch.as_tensor(np.load(fourarm.DATA / "Std.npy").astype(np.float32),device=device)
    outpath=OUT/f"generation_{arm}_{step}.csv"; OUT.mkdir(parents=True,exist_ok=True)
    done=set()
    if outpath.exists() and args.resume:
        with outpath.open() as f:
            for row in csv.DictReader(f): done.add((row["plan"],int(row["seed"])))
    elif outpath.exists(): outpath.unlink()
    count=sum(9 for _ in done); max_error=0.
    for plan in args.plans.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            if (plan,seed) in done: continue
            f = PANEL / f"step_{step:04d}/arm_{arm}/{plan}/seed_{seed}.npz"
            with np.load(f, allow_pickle=False) as z: rec={k:z[k] for k in z.files}
            caption=manifest[plan]["text"]
            states=torch.as_tensor(rec["states"][None],device=device,dtype=torch.long)
            geometry=posterior.smpl_mean.reshape(1,12)
            lengths=torch.tensor([rec["native"].shape[0]//4],device=device,dtype=torch.long)
            fourarm.seed_all(seed)
            original_sample=model.DiffMLPs.sample
            diff=model.DiffMLPs.gen_diffusion
            def replay_sample(z, temperature=1., cfg=1., physical_condition=None):
                if cfg != 1.:
                    raise RuntimeError("primary replay requires CFG=1")
                # Match DiffMLPs.sample exactly: initial noise is drawn on CPU,
                # then copied to the model device; reverse-step noise is CUDA.
                noise=torch.randn((z.shape[0],model.ae_dim)).to(z.device)
                kwargs=dict(c=z,physical_condition=physical_condition)
                def chain(noise_in, context, condition):
                    # Existing mar_probe.py differentiable sampler: p_sample_loop
                    # itself is no_grad, so replay its native p_mean_variance and
                    # Gaussian reverse update while preserving the same RNG draws.
                    x=noise_in
                    kw=dict(c=context,physical_condition=condition)
                    for j in reversed(range(diff.num_timesteps)):
                        t=torch.full((len(x),),j,device=x.device,dtype=torch.long)
                        out=diff.p_mean_variance(model.DiffMLPs.net,x,t,clip_denoised=False,model_kwargs=kw)
                        eps=torch.randn_like(x)
                        x=out["mean"]+(t!=0).float()[:,None]*torch.exp(.5*out["log_variance"])*eps*temperature
                    return x
                if args.no_checkpoint:
                    result=chain(noise,z,physical_condition)
                else:
                    result=checkpoint(chain,noise,z,physical_condition,use_reentrant=False)
                if not result.requires_grad:
                    raise RuntimeError(f"inner chain detached: grad_enabled={torch.is_grad_enabled()}, "
                        f"projection_requires_grad={model.DiffMLPs.net.physical_embed.weight.requires_grad}, "
                        f"context_requires_grad={z.requires_grad}, condition_requires_grad={physical_condition.requires_grad}")
                return result
            model.DiffMLPs.sample=replay_sample
            try:
                # Bypass only generate's outer no_grad decorator. The existing
                # eval wrapper and native MARDM loop/sampler remain in use.
                with torch.enable_grad():
                    # This is the body of native MARDM.generate, called directly
                    # because the production method is decorated with no_grad.
                    cond_vector=model.encode_text([caption])
                    l=int(lengths.max()); b=1
                    padding_mask=~lengths_to_mask(lengths,l)
                    latents=torch.where(padding_mask.unsqueeze(-1),
                        torch.zeros((b,l,model.ae_dim),device=device),model.mask_latent.repeat(b,l,1))
                    # Keep the completed latent sequence on an explicit input
                    # gradient path even at the first masked-token round.
                    latents.requires_grad_(True)
                    masked_rand_schedule=torch.where(padding_mask,1e5,
                        torch.rand_like(padding_mask,dtype=torch.float))
                    for timestep in torch.linspace(0,1,18,device=device):
                        num_masked=torch.round(cosine_schedule(timestep)*lengths).clamp(min=1)
                        sorted_indices=masked_rand_schedule.argsort(dim=1)
                        ranks=sorted_indices.argsort(dim=1)
                        is_mask=ranks<num_masked.unsqueeze(-1)
                        latents=torch.where(is_mask.unsqueeze(-1),model.mask_latent.repeat(b,l,1),latents)
                        logits=model.forward_with_CFG(latents,cond_vector=cond_vector,padding_mask=padding_mask,
                            geometry=geometry,contact_states=states,cfg=1.,mask=is_mask,temperature=1.)
                        latents=torch.where(is_mask.unsqueeze(-1),logits,latents)
                        masked_rand_schedule=masked_rand_schedule.masked_fill(~is_mask,1e5)
                    z=torch.where(padding_mask.unsqueeze(-1),torch.zeros_like(latents),latents).permute(0,2,1)
            finally:
                model.DiffMLPs.sample=original_sample
            decoded_n=ae.decode(z)
            if not decoded_n.requires_grad:
                raise RuntimeError(f"native generation replay remained detached: z.requires_grad={z.requires_grad}; "
                                   f"physical_embed.requires_grad={model.DiffMLPs.net.physical_embed.weight.requires_grad}")
            saved_native=torch.as_tensor(rec["native"][None],device=device)
            replay_error=(decoded_n*std+mean)-saved_native
            rec_world=recover_from_ric(decoded_n*std+mean,22)
            native_world=torch.as_tensor(rec["world"][None],device=device)
            werr=rec_world-native_world
            # Use the established completed-generation variance, not a selected timestep.
            terms=objective_terms(decoded_n,torch.tensor([rec["native"].shape[0]],device=device),mean,std,
                geometry,states,posterior.observation_likelihood,EFFECTIVE_VARIANCE,CPIDM)
            labels=("P0","P1","P2","P3","air_height","p0_stick_velocity","slide_velocity","free_velocity","penetration")
            out=[]
            direct_idx=next((i for i,p in enumerate(trainable) if id(p)==id(direct_param)),None)
            mar_indices=[i for i,p in enumerate(trainable) if any(id(p)==id(q) for q in mar_params)]
            for label in labels:
                # One VJP returns all requested levels; repeated VJPs through
                # the 18x50 sampler otherwise recompute the same full graph.
                ggall=torch.autograd.grad(terms[label],trainable+[z,decoded_n],retain_graph=True,allow_unused=True)
                gg=ggall[:len(trainable)]; zgrad=ggall[-2]; xgrad=ggall[-1]
                norm=float(torch.sqrt(sum((q.detach().square().sum() for q in gg if q is not None),torch.zeros((),device=device))))
                direct_grad=gg[direct_idx] if direct_idx is not None else None
                mar_grad=[gg[i] for i in mar_indices]
                mar_norm=float(torch.sqrt(sum((q.detach().square().sum() for q in mar_grad if q is not None),torch.zeros((),device=device)))) if mar_params else 0.
                out.append({"arm":arm,"step":step,"plan":plan,"seed":seed,"component":label,
                    "physical_nll":float(terms[label].detach()),"conditioning_parameter_grad_norm":norm,
                    "connected_condition_parameter_count":sum(q is not None for q in gg),
                    "direct_projection_grad_norm":float(direct_grad.norm()) if direct_grad is not None else 0.,
                    "mar_adapter_grad_norm":mar_norm,"decoded_motion_grad_norm":float(xgrad.norm()),
                    "latent_grad_norm":float(zgrad.norm()),"replay_native_max_abs":float(replay_error.abs().max()),
                    "replay_native_mean_abs":float(replay_error.abs().mean()),
                    "replay_world_max_abs":float(werr.abs().max()),"replay_world_mean_abs":float(werr.abs().mean()),
                    "root_travel_m":float(torch.linalg.vector_norm(rec_world[0,-1,0,[0,2]]-rec_world[0,0,0,[0,2]])),
                    "air_frames":int((states==0).sum()),"stick_edges":int((classify_contact_transitions(states[...,:-1],states[...,1:])==STICK).sum())})
            with outpath.open("a" if count else "w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=out[0].keys())
                if count==0: w.writeheader()
                w.writerows(out); f.flush()
            count+=len(out); max_error=max(max_error,max(x["replay_native_max_abs"] for x in out))
            del z,decoded_n,terms,gg,zgrad,xgrad,direct_grad,mar_grad
            if device.type=="cuda": torch.cuda.empty_cache()
    print(json.dumps({"checkpoint":str(path),"checkpoint_sha256":sha(path),"arm":arm,"step":step,
                      "plans":args.plans,"seeds":args.seeds,"device":torch.cuda.get_device_name(device),
                      "output":str(outpath),"rows":count,"replay_max_abs":max_error},indent=2))


def finite_update_generation(args, device):
    """Generate a matched prescribed panel under disposable AdamW displacements."""
    import utils.per_foot as per_foot
    arm, step = args.arm, args.step
    model, ae, posterior, trainable, saved, checkpoint_path = load_arm(arm, step, device)
    model.eval()
    delta_file = Path(args.delta_file)
    delta = torch.load(delta_file, map_location="cpu", weights_only=False)
    if delta["arm"] != arm or delta["step"] != step or delta["checkpoint_sha256"] != sha(checkpoint_path):
        raise RuntimeError("displacement provenance does not match the loaded checkpoint")
    names = delta["trainable_names"]
    if set(names) != set(saved["trainable_names"]):
        raise RuntimeError("displacement trainable parameter set mismatch")
    params = dict(model.named_parameters())
    original = {n: params[n].detach().clone() for n in names}
    manifest = json.loads(PLAN_MANIFEST.read_text())["plans"]
    mean, std = [torch.as_tensor(np.load(fourarm.DATA / f"{n}.npy").astype(np.float32), device=device)
                 for n in ("Mean", "Std")]
    tol = 0.020287618041038513
    rows, walking_rows, max_native, max_world = [], [], 0., 0.
    untouched_native, untouched_world = 0., 0.
    arrays = {}

    for candidate in args.candidates.split(","):
        if candidate in ("untouched", "zero"):
            update = None
        elif candidate == "baseline":
            update = delta["baseline"]
        else:
            if candidate not in delta["F1"]:
                raise KeyError(f"candidate {candidate} missing from {delta_file}")
            update = delta["F1"][candidate]["parameters"]
        with torch.no_grad():
            for n in names:
                params[n].copy_(original[n])
                if update is not None:
                    if update[n].shape != params[n].shape:
                        raise RuntimeError(f"shape mismatch for {n}")
                    params[n].add_(update[n].to(device=device, dtype=params[n].dtype))
        update_l2 = (float(torch.sqrt(sum((v.to(torch.float64).square().sum() for v in update.values()), torch.zeros((), dtype=torch.float64))))
                     if update is not None else 0.)
        update_max = max((float(v.abs().max()) for v in update.values()), default=0.) if update is not None else 0.
        candidate_arrays = {}
        for plan in args.plans.split(","):
            for seed in [int(s) for s in args.seeds.split(",")]:
                source = PANEL / f"step_{step:04d}/arm_{arm}/{plan}/seed_{seed}.npz"
                with np.load(source, allow_pickle=False) as z:
                    rec = {k: z[k] for k in z.files}
                frames = len(rec["native"])
                states_np = rec["states"].astype(np.int64)
                states = torch.as_tensor(states_np[None], device=device, dtype=torch.long)
                geometry = torch.as_tensor(rec["geometry"], device=device, dtype=torch.float32).reshape(1, 12)
                lengths = torch.tensor([frames // ae.temporal_stride], device=device, dtype=torch.long)
                fourarm.seed_all(seed)
                with torch.no_grad():
                    z = model.generate([manifest[plan]["text"]], lengths, timesteps=18,
                        cond_scale=1.0, geometry=geometry, contact_states=states, temperature=1.0)
                    decoded_n = ae.decode(z)
                    native = (decoded_n * std + mean)[0]
                    world = recover_from_ric(native[None], 22)[0]
                native_np = native.detach().cpu().numpy()
                world_np = world.detach().cpu().numpy()
                ne = np.abs(native_np - rec["native"]).astype(np.float64)
                we = np.abs(world_np - rec["world"]).astype(np.float64)
                max_native = max(max_native, float(ne.max()))
                max_world = max(max_world, float(we.max()))
                if candidate in ("untouched", "zero"):
                    untouched_native = max(untouched_native, float(ne.max()))
                    untouched_world = max(untouched_world, float(we.max()))
                candidate_arrays[f"{plan}_{seed}_native"] = native_np.astype(np.float32)
                candidate_arrays[f"{plan}_{seed}_world"] = world_np.astype(np.float32)

                ankle = world.index_select(1, torch.tensor([7, 8], device=device)).permute(1, 0, 2)
                toe = world.index_select(1, torch.tensor([10, 11], device=device)).permute(1, 0, 2)
                points, _, _ = foot_measurements(ankle, toe, geometry.reshape(2, 6))
                ph = points[..., 1]
                hmin = ph.amin(-1)
                states2 = torch.as_tensor(states_np, device=device, dtype=torch.long)
                pvel = horizontal_support_velocities(points)
                dest_idx = torch.where(states2[:, 1:] >= 5, 2, 1)
                sv = pvel.gather(2, dest_idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
                speed = torch.linalg.vector_norm(sv, dim=-1)
                speed_np = speed.detach().cpu().numpy()
                hmin_np = hmin.detach().cpu().numpy()
                ankle_v = torch.diff(ankle, dim=1) * 20.0
                toe_v = torch.diff(toe, dim=1) * 20.0
                ankle_v_np = ankle_v.detach().cpu().numpy()
                toe_v_np = toe_v.detach().cpu().numpy()
                masks = per_foot.plans(states_np)
                root = world[:, 0]
                root_v = torch.diff(root, dim=0) * 20.0
                root_speed = torch.linalg.vector_norm(root_v[:, [0, 2]], dim=-1)
                root_path = torch.linalg.vector_norm(torch.diff(root[:, [0, 2]], dim=0), dim=-1).sum()
                root_vertical = root[-1, 1] - root[0, 1]
                rel = world - root[:, None, :]
                rel_v = torch.diff(rel, dim=0) * 20.0
                nonfoot_j = torch.tensor([i for i in range(22) if i not in (7, 8, 10, 11)], device=device)
                nonfoot_speed = torch.linalg.vector_norm(rel_v.index_select(1, nonfoot_j), dim=-1).mean()
                all_rel_speed = torch.linalg.vector_norm(rel_v, dim=-1).mean()
                for foot in range(2):
                    state = states_np[foot]
                    air = state == 0
                    stick, slide = masks["STICK"][foot], masks["SLIDE"][foot]
                    grounded_frame = np.abs(hmin_np[foot]) <= tol
                    support_h = ph[foot, :, 1]
                    h = hmin_np[foot]
                    air_np = air
                    hm = h[air_np]
                    av = ankle_v_np[foot]
                    tv = toe_v_np[foot]
                    air_edges = air[:-1] & air[1:]
                    stick_speed = speed_np[foot, stick]
                    slide_speed = speed_np[foot, slide]
                    stick_ground = stick & grounded_frame[:-1] & grounded_frame[1:]
                    air_target = air & np.isin(states_np[1-foot], (1, 3, 5))
                    pad_h = support_h.detach().cpu().numpy()
                    heel_h = ph[foot, :, 0].detach().cpu().numpy()
                    toe_h = ph[foot, :, 2].detach().cpu().numpy()
                    ankle_h = ankle[foot, :, 1].detach().cpu().numpy()
                    frame_row = {
                        "arm": arm, "step": step, "batch_seed": delta["batch_seed"],
                        "candidate": candidate, "k": (delta["F1"].get(candidate, {}).get("k", 0.) if candidate.startswith("k") else ""),
                        "parameter_delta_l2": update_l2, "parameter_delta_max_abs": update_max,
                        "plan": plan, "seed": seed, "foot": foot, "frames": frames,
                        "air_frames": int(air.sum()), "stick_edges": int(stick.sum()), "slide_edges": int(slide.sum()),
                        "replay_native_max_abs": float(ne.max()), "replay_native_mean_abs": float(ne.mean()),
                        "replay_world_max_abs": float(we.max()), "replay_world_mean_abs": float(we.mean()),
                        "air_min_clearance_mean_m": float(np.mean(hm)) if hm.size else float("nan"),
                        "air_min_clearance_median_m": float(np.median(hm)) if hm.size else float("nan"),
                        "air_pad_height_mean_m": float(pad_h[air].mean()) if air.any() else float("nan"),
                        "air_heel_height_mean_m": float(heel_h[air].mean()) if air.any() else float("nan"),
                        "air_toe_tip_height_mean_m": float(toe_h[air].mean()) if air.any() else float("nan"),
                        "air_ankle_height_mean_m": float(ankle_h[air].mean()) if air.any() else float("nan"),
                        "air_above_tol_fraction": float(np.mean(hm > tol)) if hm.size else float("nan"),
                        "air_within_tol_fraction": float(np.mean(np.abs(hm) <= tol)) if hm.size else float("nan"),
                        "air_below_tol_fraction": float(np.mean(hm < -tol)) if hm.size else float("nan"),
                        "air_penetration_mean_m": float(np.maximum(-hm, 0).mean()) if hm.size else float("nan"),
                        "air_peak_clearance_m": float(hm.max()) if hm.size else float("nan"),
                        "air_clear_seconds": float(np.sum(hm > tol) / 20.) if hm.size else float("nan"),
                        "air_horizontal_ankle_speed_m_s": float(np.linalg.norm(av[air_edges][:, [0, 2]], axis=-1).mean()) if air_edges.any() else float("nan"),
                        "air_abs_vertical_ankle_speed_m_s": float(np.abs(av[air_edges, 1]).mean()) if air_edges.any() else float("nan"),
                        "stick_support_speed_mean_m_s": float(stick_speed.mean()) if stick_speed.size else float("nan"),
                        "stick_support_speed_rms_m_s": float(np.sqrt(np.square(stick_speed).mean())) if stick_speed.size else float("nan"),
                        "stick_support_speed_median_m_s": float(np.median(stick_speed)) if stick_speed.size else float("nan"),
                        "stick_grounded_fraction": float(stick_ground.sum() / max(int(stick.sum()), 1)),
                        "stick_penetration_mean_m": float(np.maximum(-h[:-1][stick], 0).mean()) if stick.any() else float("nan"),
                        "slide_support_speed_mean_m_s": float(slide_speed.mean()) if slide_speed.size else float("nan"),
                        "slide_support_speed_rms_m_s": float(np.sqrt(np.square(slide_speed).mean())) if slide_speed.size else float("nan"),
                        "slide_grounded_fraction": float((grounded_frame[:-1][slide] & grounded_frame[1:][slide]).mean()) if slide.any() else float("nan"),
                        "root_horizontal_speed_mean_m_s": float(root_speed.mean()),
                        "root_travel_m": float(root_path), "root_vertical_displacement_m": float(root_vertical),
                        "root_relative_joint_speed_mean_m_s": float(all_rel_speed),
                        "nonfoot_root_relative_joint_speed_mean_m_s": float(nonfoot_speed),
                    }
                    if air_target.any():
                        other = 1 - foot
                        frame_row.update({
                            "target_air_opposite_stick_frames": int(air_target.sum()),
                            "target_minus_opposite_clearance_mean_m": float((h[air_target] - hmin_np[other, air_target]).mean()),
                            "target_air_and_opposite_grounded_fraction": float((np.abs(hmin_np[other, air_target]) <= tol).mean()),
                        })
                    else:
                        frame_row.update({"target_air_opposite_stick_frames": 0,
                                          "target_minus_opposite_clearance_mean_m": float("nan"),
                                          "target_air_and_opposite_grounded_fraction": float("nan")})
                    rows.append(frame_row)

                    if plan.startswith(("15_walk", "16_walk")):
                        state_edge = state[1:] != state[:-1]
                        h0, h1 = h[:-1], h[1:]
                        stick_pen = stick & ((h0 < -tol) | (h1 < -tol))
                        stick_up = stick & ~stick_pen & ((h0 > tol) | (h1 > tol))
                        stick_ground = stick & ~stick_pen & ~stick_up
                        buckets = {
                            "stick_grounded": stick_ground,
                            "stick_elevated": stick_up,
                            "stick_penetrating": stick_pen,
                            "slide": slide,
                            "air": masks["AIR"][foot],
                            "mixed_boundary": state_edge,
                        }
                        if sum(int(mask.sum()) for mask in buckets.values()) != len(state) - 1:
                            raise RuntimeError("walking edge decomposition is not exhaustive and disjoint")
                        for category, mask in buckets.items():
                            q = speed_np[foot, mask]
                            walking_rows.append({
                                "arm": arm, "step": step, "batch_seed": delta["batch_seed"],
                                "candidate": candidate, "plan": plan, "seed": seed, "foot": foot,
                                "category": category, "edges": int(mask.sum()),
                                "support_speed_sum_m_s": float(q.sum()),
                                "support_speed_sq_sum_m2_s2": float(np.square(q).sum()),
                                "support_speed_mean_m_s": float(q.mean()) if q.size else float("nan"),
                                "support_speed_rms_m_s": float(np.sqrt(np.square(q).mean())) if q.size else float("nan"),
                            })
        with torch.no_grad():
            for n in names:
                params[n].copy_(original[n])
        arr_path = Path(args.finite_out) / "motions" / f"{arm}_{step}_batch{delta['batch_seed']}_{candidate}.npz"
        arr_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(arr_path, **candidate_arrays)
        if device.type == "cuda": torch.cuda.empty_cache()

    restored_error = max(float((params[n].detach() - original[n]).abs().max()) for n in names)
    outdir = Path(args.finite_out); outdir.mkdir(parents=True, exist_ok=True)
    base = outdir / f"finite_{arm}_{step}_batch{delta['batch_seed']}"
    for suffix, data in (("per_motion.csv", rows), ("walking_decomposition.csv", walking_rows)):
        if data:
            with Path(str(base) + "_" + suffix).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=data[0].keys()); w.writeheader(); w.writerows(data)
    print(json.dumps({"arm":arm,"step":step,"batch_seed":delta["batch_seed"],"rows":len(rows),
                      "walking_rows":len(walking_rows),"native_replay_max_abs":max_native,
                      "world_replay_max_abs":max_world,"untouched_native_replay_max_abs":untouched_native,
                      "untouched_world_replay_max_abs":untouched_world,
                      "restored_parameter_max_abs":restored_error,
                      "output":str(base)},indent=2))


def saved_panel(args, device):
    """Motion-space values/derivatives for every existing prescribed panel array."""
    posterior=fourarm.ContactModel()
    ck=torch.load(fourarm.POSTERIOR,map_location="cpu",weights_only=True)
    posterior.load_state_dict(ck["state_dict"],strict=True)
    posterior.eval().requires_grad_(False).to(device)
    mean=torch.as_tensor(np.load(fourarm.DATA/"Mean.npy").astype(np.float32),device=device)
    std=torch.as_tensor(np.load(fourarm.DATA/"Std.npy").astype(np.float32),device=device)
    rows=[]
    paths=sorted((PANEL/f"step_{args.step:04d}"/f"arm_{args.arm}").glob("*/seed_*.npz"))
    for file in paths:
        with np.load(file,allow_pickle=False) as zz: rec={k:zz[k] for k in zz.files}
        frames=len(rec["native"]); x=torch.as_tensor(rec["native"][None],device=device)
        x=((x-mean)/std).detach().requires_grad_(True)
        states=torch.as_tensor(rec["states"][None],device=device); geometry=torch.as_tensor(rec["geometry"][None],device=device)
        terms=objective_terms(x,torch.tensor([frames],device=device),mean,std,geometry,states,
            posterior.observation_likelihood,EFFECTIVE_VARIANCE,CPIDM)
        losses=("P0","P1","P2","P3")
        grads={k:torch.autograd.grad(terms[k],x,retain_graph=True)[0] for k in losses}
        # Reuse the project support geometry and corrected per-foot state masks.
        world=recover_from_ric(x*std+mean,22)
        ankle=world[:,:, [7,8]].transpose(1,2).reshape(2,frames,3)
        toe=world[:,:, [10,11]].transpose(1,2).reshape(2,frames,3)
        points,pitch,flat=foot_measurements(ankle,toe,geometry.reshape(2,6))
        vel=horizontal_support_velocities(points)
        root=world[0,:,0]
        root_delta=(root[1:]-root[:-1])*20.
        root_travel=torch.linalg.vector_norm(root[-1,[0,2]]-root[0,[0,2]])
        seed=int(file.stem.split("_")[-1]); plan=file.parent.name
        for foot in range(2):
            s=states[0,foot]
            cls=classify_contact_transitions(s[:-1],s[1:])
            hmin=points[foot,:,:,1].amin(-1)
            dest=s[1:]; ids=support_indices(dest)
            sv=vel[foot].gather(1,ids[:,None,None].expand(-1,1,2)).squeeze(1)
            air=(s==0); stick=(cls==STICK); slide=(cls==SLIDE); free=(cls==FREE)
            def rms(v,m): return float(torch.sqrt(v[m].square().mean())) if m.any() else float("nan")
            airmetric=hmin[air].mean() if air.any() else None
            stickmetric=torch.linalg.vector_norm(sv[stick],dim=-1).square().mean().sqrt() if stick.any() else None
            slidemetric=torch.linalg.vector_norm(sv[slide],dim=-1).square().mean().sqrt() if slide.any() else None
            support_h=points[foot,torch.arange(frames,device=device),support_indices(s),1]
            airpadmetric=support_h[air].mean() if air.any() else None
            metr={"air_clearance":airmetric,"air_pad_height":airpadmetric,
                  "stick_support_rms":stickmetric,"slide_support_rms":slidemetric,
                  "root_travel":root_travel}
            dm={}
            for nm,mval in metr.items():
                if mval is None:
                    for lk in losses: dm[f"d_{nm}_{lk}"]=float("nan")
                    continue
                mg=torch.autograd.grad(mval,x,retain_graph=True,allow_unused=True)[0]
                for lk in losses: dm[f"d_{nm}_{lk}"]=-float((mg*grads[lk]).sum())
            row={"arm":args.arm,"step":args.step,"plan":plan,"seed":seed,"foot":foot,
                "frames":frames,"air_frames":int(air.sum()),"stick_edges":int(stick.sum()),
                "slide_edges":int(slide.sum()),"free_edges":int(free.sum()),
                "p0":float(terms["P0"].detach()),"p1":float(terms["P1"].detach()),
                "p2":float(terms["P2"].detach()),"p3":float(terms["P3"].detach()),
                "grad_p0_l2":float(grads["P0"].norm()),"grad_p1_l2":float(grads["P1"].norm()),
                "grad_p2_l2":float(grads["P2"].norm()),"grad_p3_l2":float(grads["P3"].norm()),
                "mean_air_min_clearance_m":float(airmetric) if airmetric is not None else float("nan"),
                "mean_air_pad_height_m":float(support_h[air].mean()) if air.any() else float("nan"),
                "stick_support_rms_m_s":float(stickmetric) if stickmetric is not None else float("nan"),
                "slide_support_rms_m_s":float(slidemetric) if slidemetric is not None else float("nan"),
                "root_travel_m":float(root_travel),"root_horizontal_speed_m_s":float(torch.linalg.vector_norm(root_delta[:,[0,2]],dim=-1).mean()),
                **dm}
            rows.append(row)
        if len(rows)%64==0 and device.type=="cuda": torch.cuda.empty_cache()
    outpath=OUT/f"saved_{args.arm}_{args.step}.csv"; OUT.mkdir(parents=True,exist_ok=True)
    with outpath.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print(json.dumps({"arm":args.arm,"step":args.step,"device":torch.cuda.get_device_name(device),
                      "motions":len(paths),"per_foot_rows":len(rows),"output":str(outpath)},indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("sanity","native","generation","saved","finite"),required=True)
    p.add_argument("--arm",choices=tuple(ARMS),default="A")
    p.add_argument("--step",type=int,choices=STEPS,default=1000)
    p.add_argument("--timestep",type=int,default=499)
    p.add_argument("--timesteps",default="",help="comma-separated native replay strata")
    p.add_argument("--batch-seed",type=int,default=0,help="deterministic matched-batch replicate index; zero preserves the original batch")
    p.add_argument("--mixed-timestep",action="store_true",help="draw elementwise timesteps from the uniform training distribution")
    p.add_argument("--plans",default="01_stand,02_lift_left_early,03_lift_right_early,04_lift_left_late,08_slide_left,09_slide_right,06_alternate_left_first,15_walk_left_first")
    p.add_argument("--seeds",default="2026122901,2026122902")
    p.add_argument("--no-checkpoint",action="store_true")
    p.add_argument("--resume",action="store_true",help="resume generation rows already completed in the output CSV")
    p.add_argument("--delta-dir",default="",help="write disposable AdamW displacement tensors here")
    p.add_argument("--delta-file",default="",help="saved disposable AdamW displacement payload for finite generation")
    p.add_argument("--candidates",default="untouched,baseline,k0,k1,k4,k10,k_equal_sd,k25,k32,k100")
    p.add_argument("--finite-out",default="/tmp/physmard-finite-update")
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args(); device=torch.device(a.device)
    if device.type=="cuda": torch.cuda.set_device(device)
    if a.mode=="sanity": sanity(device)
    elif a.mode=="finite": finite_update_generation(a,device)
    elif a.timesteps:
        import gc
        for t in [int(x) for x in a.timesteps.split(",") if x]:
            a.timestep=t
            native(a,device)
            gc.collect()
            if device.type=="cuda": torch.cuda.empty_cache()
    elif a.mode=="generation": differentiable_generation(a,device)
    elif a.mode=="saved": saved_panel(a,device)
    else: native(a,device)

if __name__=="__main__": main()
