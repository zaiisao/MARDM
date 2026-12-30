"""Checkpoint, objective, indexing, zero-residual and local-path preflight."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/human-rewrite-gradient-conflict"))
sys.path.insert(0, str(ROOT / "research/frozen-velocity-counterbalance"))
sys.path.insert(0, str(ROOT / "research/temporal-denoiser-c2"))
import run as training
import run_replay as replay
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.physical_likelihood import physical_nll
from temporal_adapter import make_adapter

CKPT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
EXPECTED = "0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1"
CPIDM = 0.0003890523122530724
SEED_BASE = replay.SEED_BASE


def digest_tensor(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def grad_digest(loss, named_params):
    names, params = zip(*named_params)
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    h = hashlib.sha256()
    norm2 = 0.0
    for name, grad in zip(names, grads):
        h.update(name.encode())
        if grad is None:
            h.update(b"NONE")
        else:
            g = grad.detach().contiguous()
            h.update(g.cpu().numpy().tobytes())
            norm2 += float(g.double().square().sum())
    return h.hexdigest(), math_sqrt(norm2)


def math_sqrt(x):
    return x ** 0.5


def direct_replay_objective(model, ae, post, batch, mean, std, draw):
    captions, motion, lens, _ = batch
    device = motion.device
    b, frames = motion.shape[:2]
    r = model.diffmlps_batch_mul
    with torch.no_grad():
        latent = ae.encode(motion)
        text = model.encode_text(captions)
    seed = int(draw["forward_seed"])
    training.seed(seed)
    recon, pred = model.forward_loss(latent, captions, lens // ae.temporal_stride,
        draw["geometry"], draw["states"], draw["times"], cond_vector=text)
    decoded = ae.decode(pred.reshape(r * b, pred.shape[2], pred.shape[3]).transpose(1, 2))
    diffusion = model.DiffMLPs.train_diffusion
    variance = torch.exp(torch.as_tensor(diffusion.posterior_log_variance_clipped,
        device=device, dtype=torch.float32))
    repeated_lengths = lens.repeat(r)
    repeated_geometry = draw["geometry"].repeat(r, 1)
    repeated_states = draw["states"].repeat(r, 1, 1)
    parts = physical_nll(decoded, repeated_lengths, mean, std, repeated_geometry,
        repeated_states, post.observation_likelihood, variance[draw["times"].reshape(-1)],
        CPIDM, include_air_height=True)
    pred_points = replay.support_points_from_world(
        replay.build_world_motion(decoded, repeated_lengths, mean, std), repeated_lengths, repeated_geometry)
    pred_velocity = replay.selected_velocity(pred_points, repeated_states)
    reference_world = replay.build_world_motion(motion, lens, mean, std)
    ref_points = replay.support_points_from_world(reference_world, lens, draw["geometry"])
    ref_velocity = replay.selected_velocity(ref_points, draw["states"])
    x = pred_velocity.reshape(r, b, 2, frames - 1, 2)
    y = ref_velocity[None].expand(r, -1, -1, -1, -1)
    blocks = replay.candidate_blocks(x.reshape(r * b, 2, frames - 1, 2),
        y.reshape(r * b, 2, frames - 1, 2), repeated_states.reshape(r * b, 2, frames), repeated_lengths)
    sd = float(post.observation_likelihood.scales()["stick_speed_sd"].detach())
    tau = sd * torch.sqrt(variance[draw["times"].reshape(-1)] / CPIDM)
    c2 = replay.amplitude_component(blocks, tau, float(r * b), 1.0,
                                    lambda state: state == 0 or state in (2, 4, 6))
    return recon, parts, c2, pred


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight required; no CPU fallback")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats(device)
    start = time.time()
    if training.sha256_file(CKPT) != EXPECTED:
        raise RuntimeError("checkpoint hash mismatch")
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False, mmap=True)
    if (ck["total_it"], ck["epoch"], ck["offset"]) != (2000, 6, 5440):
        raise RuntimeError("checkpoint update/data position mismatch")
    cfg = json.loads((CKPT.parent / "config.json").read_text())
    if cfg["c_pidm"] != CPIDM or cfg["lr"] != 2e-5 or cfg["betas"] != [0.9, 0.99] or cfg["weight_decay"] != 0.0:
        raise RuntimeError("historical optimizer configuration mismatch")

    mean_np = np.load(training.NORMALIZER / "Mean.npy").astype("float32")
    std_np = np.load(training.NORMALIZER / "Std.npy").astype("float32")
    mean = torch.as_tensor(mean_np, device=device)
    std = torch.as_tensor(std_np, device=device)
    train = training.dataset("train", mean_np, std_np)
    order = np.random.default_rng(3407 + 6 - 1).permutation(len(train))
    ids = order[5440:5504]
    batch = training.batch_at(train, ids, SEED_BASE, device)

    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(training.AE, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.to(device).eval().requires_grad_(False)
    post = ContactModel()
    post.load_state_dict(torch.load(training.POST, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    post.to(device).eval().requires_grad_(False)
    model = MARDM_models["MARDM-DDPM-XL"](ae_dim=ae.output_emb_width, cond_mode="text",
        temporal_stride=ae.temporal_stride, contact_model=post).to(device)
    missing, unexpected = model.load_state_dict(ck["mardm"], strict=False)
    if unexpected or any(not k.startswith("clip_model.") for k in missing):
        raise RuntimeError(f"raw checkpoint load mismatch: {missing}/{unexpected}")
    model.train(); model.clip_model.eval()
    shared = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    # Exact frozen replay draw: posterior is sampled once; mixed native timesteps
    # and the following MAR/noise draws use the replay's reset-and-repeat seed.
    joints = training.recover_from_ric(batch[1] * std + mean, 22)
    b, frames = batch[1].shape[:2]
    with torch.no_grad():
        text = model.encode_text(batch[0])
        torch.manual_seed(SEED_BASE + 1000); torch.cuda.manual_seed_all(SEED_BASE + 1000)
        side = torch.arange(2, device=device).repeat(b)
        geometry, states = post.sample_posterior(
            joints[:, :, [7, 8]].transpose(1, 2).reshape(2 * b, frames, 3),
            joints[:, :, [10, 11]].transpose(1, 2).reshape(2 * b, frames, 3),
            batch[2].repeat_interleave(2), side, text.repeat_interleave(2, 0))
        geometry = geometry.reshape(b, 12); states = states.reshape(b, 2, frames)
        forward_seed = SEED_BASE + 5000
        torch.manual_seed(forward_seed); torch.cuda.manual_seed_all(forward_seed)
        times = torch.randint(model.DiffMLPs.train_diffusion.num_timesteps,
                              (model.diffmlps_batch_mul, b), device=device)
    draw = dict(geometry=geometry, states=states, times=times, forward_seed=forward_seed)

    recon_ref, parts_ref, c2_ref, pred_ref = direct_replay_objective(model, ae, post, batch, mean, std, draw)
    total_ref = (recon_ref + sum(parts_ref.values())) + c2_ref
    ref_grad_hash, ref_grad_norm = grad_digest(total_ref, shared)
    recon_new, terms_new, times_new, trace_new = training.objective(model, ae, post, batch,
        mean, std, CPIDM, 11, include_air_height=True, include_c2=True, fixed_draw=draw)
    total_new = (recon_new + sum(v for k, v in terms_new.items() if k != "C2")) + terms_new["C2"]
    new_grad_hash, new_grad_norm = grad_digest(total_new, shared)
    errors = {"reconstruction": float((recon_ref - recon_new).abs()),
        **{name: float((parts_ref[name] - terms_new[name]).abs()) for name in parts_ref},
        "C2_increment": float((c2_ref - terms_new["C2"]).abs()),
        "total": float((total_ref - total_new).abs()),
        "prediction_hash_equal": digest_tensor(pred_ref) == trace_new["prediction_sha256"],
        "shared_gradient_hash_equal": ref_grad_hash == new_grad_hash,
        "shared_gradient_norm_abs_difference": abs(ref_grad_norm - new_grad_norm),
        "mixed_timestep_sha256": digest_tensor(times),
        "objective_timestep_sha256": digest_tensor(times_new)}
    if max(v for k, v in errors.items() if k in ("reconstruction", "C2_increment", "total", "height", "pitch", "velocity", "penetration", "air_height")) > 1e-6:
        raise RuntimeError(f"new B+C2 objective differs from frozen replay: {errors}")
    if not errors["shared_gradient_hash_equal"] or not errors["prediction_hash_equal"] or not torch.equal(times, times_new):
        raise RuntimeError(f"new B+C2 shared gradients or timesteps differ: {errors}")
    del recon_ref, parts_ref, c2_ref, pred_ref, total_ref, recon_new, terms_new, total_new

    # Adapter capacity, exact zero-residual equivalence, and live local paths.
    adapter_rows = {}
    base = torch.randn(6, 1792, device=device)
    coords = torch.tensor([[0, 1], [0, 2], [0, 3], [0, 5], [0, 8], [1, 3]], device=device)
    for kind in "ABC":
        adapter = make_adapter(kind).to(device)
        count = sum(p.numel() for p in adapter.parameters())
        with torch.no_grad():
            zero = adapter(base, coords, 10)
            adapter.up.weight.normal_(std=1e-3); adapter.up.bias.normal_(std=1e-3)
            out0 = adapter(base, coords, 10)
            # LayerNorm deliberately removes a constant offset across all
            # channels; use a single-feature perturbation to probe the path.
            perturbed = base.clone(); perturbed[3, 0] += 0.1
            out_neighbor = adapter(perturbed, coords, 10)
            far = base.clone(); far[4, 0] += 0.1
            out_far = adapter(far, coords, 10)
            other = base.clone(); other[5, 0] += 0.1
            out_other = adapter(other, coords, 10)
            solo = adapter(base[:1], torch.tensor([[7, 4]], device=device), 10)
            neighbor_delta = float((out_neighbor[2] - out0[2]).norm())
            far_delta = float((out_far[2] - out0[2]).norm())
            group_delta = float((out_other[2] - out0[2]).norm())
            self_delta = float((out_neighbor[3] - out0[3]).norm())
            adapter.up.weight.zero_(); adapter.up.bias.zero_()
        adapter_rows[kind] = {"parameters": count, "zero_residual_max_abs": float(zero.abs().max()),
            "local_neighbor_response_l2": neighbor_delta, "outside_radius_response_l2": far_delta,
            "other_group_response_l2": group_delta, "self_response_l2": self_delta,
            "self_only_finite": bool(torch.isfinite(solo).all())}
        if adapter_rows[kind]["zero_residual_max_abs"] != 0 or not adapter_rows[kind]["self_only_finite"]:
            raise RuntimeError(f"zero/self-only adapter preflight failed: {kind}")
        if kind == "A" and (neighbor_delta or far_delta or group_delta):
            raise RuntimeError("pointwise adapter has cross-token response")
        if kind != "A" and (neighbor_delta <= 0 or far_delta != 0 or group_delta != 0):
            raise RuntimeError(f"temporal mask/local path preflight failed: {kind}: {adapter_rows[kind]}")
        del adapter
    parameter_counts = [adapter_rows[k]["parameters"] for k in "ABC"]
    if (max(parameter_counts) - min(parameter_counts)) / min(parameter_counts) >= 0.05:
        raise RuntimeError(f"adapter parameter mismatch: {parameter_counts}")

    result = {"device": torch.cuda.get_device_name(device), "checkpoint": str(CKPT),
        "checkpoint_sha256": EXPECTED, "total_it": int(ck["total_it"]),
        "epoch": int(ck["epoch"]), "offset": int(ck["offset"]), "optimizer_parameter_count": len(ck["opt_mardm"]["param_groups"][0]["params"]),
        "optimizer_state_count": len(ck["opt_mardm"]["state"]), "replay_objective_errors": errors,
        "adapter_checks": adapter_rows, "elapsed_s": time.time() - start,
        "peak_vram_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    del ck


if __name__ == "__main__":
    main()
