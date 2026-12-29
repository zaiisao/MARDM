"""Short identity, AIR-residual, objective, and matched-generation preflight."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/human-rewrite-gradient-conflict"))
import run as training
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from models.foot_contact.geometry import FootState, support_indices
from models.physical_likelihood import gaussian_nll, physical_nll

CHECKPOINT = Path("/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt")
EXPECTED = "0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1"
AE_PATH = Path(training.AE)
POST_PATH = Path(training.POST)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def tensor_sha(x):
    return sha_bytes(x.detach().cpu().contiguous().numpy().tobytes())


def state_sha(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA preflight is required; refusing CPU substitution")
    torch.cuda.set_device(device)
    torch.set_num_threads(2)

    checkpoint_hash = training.sha256_file(CHECKPOINT)
    if checkpoint_hash != EXPECTED:
        raise RuntimeError(f"checkpoint hash mismatch: {checkpoint_hash}")
    ck = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False, mmap=True)
    if (ck["total_it"], ck["epoch"], ck["offset"]) != (2000, 6, 5440):
        raise RuntimeError("unexpected checkpoint update or data position")
    config_path = CHECKPOINT.parent / "config.json"
    config = json.loads(config_path.read_text())
    expected_config = {
        "c_pidm": 0.0003890523122530724, "lr": 2e-5,
        "betas": [0.9, 0.99], "weight_decay": 0.0, "ema": 0.999,
        "clip_norm": 1.0, "batch_size": 64,
    }
    for key, value in expected_config.items():
        if config[key] != value:
            raise RuntimeError(f"historical config mismatch for {key}: {config[key]}")

    # The same file is independently restored for both arms; record all continuation state.
    init = {
        "checkpoint_sha256": checkpoint_hash,
        "total_it": ck["total_it"], "epoch": ck["epoch"], "offset": ck["offset"],
        "raw_sha256": state_sha(ck["mardm"]),
        "ema_sha256": state_sha(ck["ema_mardm"]),
        "optimizer_parameter_state_count": len(ck["opt_mardm"]["state"]),
        "scheduler": {k: str(v) for k, v in ck["scheduler"].items() if k != "milestones"},
        "rng_cuda_devices": len(ck["rng_cuda"]),
        "optimizer_group": {k: v for k, v in ck["opt_mardm"]["param_groups"][0].items()
                            if k != "params"},
    }
    del ck

    posterior = ContactModel()
    post_ck = torch.load(POST_PATH, map_location="cpu", weights_only=True)
    posterior.load_state_dict(post_ck["state_dict"], strict=True)
    posterior.to(device).eval().requires_grad_(False)
    scales = posterior.observation_likelihood.scales()
    air_mean = float(scales["air_height_mean"].detach().cpu())
    air_sd = float(scales["air_height_sd"].detach().cpu())
    init["air_height_mean_m"] = air_mean
    init["air_height_sd_m"] = air_sd
    init["asset_sha256"] = {
        "ae": training.sha256_file(AE_PATH), "posterior": training.sha256_file(POST_PATH),
        "mean": training.sha256_file(training.NORMALIZER / "Mean.npy"),
        "std": training.sha256_file(training.NORMALIZER / "Std.npy"),
        "train_split": training.sha256_file(training.DATA / "train.txt"),
        "val_split": training.sha256_file(training.DATA / "val.txt"),
    }

    # PDF-defined AIR residual uses support_indices(AIRBORNE) == PAD (index 1).
    states = torch.tensor([0, 1, 5], device=device)
    if support_indices(states).tolist() != [1, 1, 2]:
        raise RuntimeError("state-to-support mapping changed")
    heights = torch.tensor([air_mean, air_mean - 0.03, air_mean + 0.03],
                           device=device, requires_grad=True)
    valid = torch.tensor([True, False, True], device=device)
    airborne = torch.tensor([True, True, False], device=device)
    loss = gaussian_nll(heights - scales["air_height_mean"].detach(),
                        scales["air_height_sd"].detach(), valid & airborne,
                        torch.ones(3, device=device))
    grad = torch.autograd.grad(loss, heights)[0]
    invalid = gaussian_nll(heights, scales["air_height_sd"].detach(),
                           torch.tensor([False, False, False], device=device),
                           torch.ones(3, device=device))
    residual_checks = {
        "gradient_at_mean": float(grad[0]),
        "below_mean_gradient": float(grad[1]),
        "above_mean_gradient": float(grad[2]),
        "non_air_and_invalid_gradient_max_abs": float(grad[1:].abs().max()),
        "masked_nll": float(invalid),
        "air_support_index": int(support_indices(torch.tensor(0)).item()),
    }
    direction_heights = torch.tensor([air_mean - 0.03, air_mean + 0.03],
                                     device=device, requires_grad=True)
    direction_nll = gaussian_nll(direction_heights - scales["air_height_mean"].detach(),
        scales["air_height_sd"].detach(), torch.ones(2, dtype=torch.bool, device=device),
        torch.ones(2, device=device))
    direction_grad = torch.autograd.grad(direction_nll, direction_heights)[0]
    residual_checks["below_mean_gradient"] = float(direction_grad[0])
    residual_checks["above_mean_gradient"] = float(direction_grad[1])
    if abs(residual_checks["gradient_at_mean"]) > 1e-6 or not (
            direction_grad[0] < 0 and direction_grad[1] > 0) or \
            residual_checks["non_air_and_invalid_gradient_max_abs"] != 0 or abs(float(invalid)) > 1e-8:
        raise RuntimeError(f"AIR residual direction/masking failure: {residual_checks}")

    # Compare unchanged function value and decoded-motion gradient with the exact base source.
    old_source = subprocess.check_output(
        ["git", "show", "HEAD:models/physical_likelihood.py"], cwd=ROOT, text=True)
    old_ns = {"__name__": "models._historical_physical_likelihood", "__package__": "models"}
    exec(compile(old_source, "historical_physical_likelihood.py", "exec"), old_ns)
    mean = torch.as_tensor(np.load(training.NORMALIZER / "Mean.npy"), device=device, dtype=torch.float32)
    std = torch.as_tensor(np.load(training.NORMALIZER / "Std.npy"), device=device, dtype=torch.float32)
    torch.manual_seed(2100)
    decoded0 = torch.randn(3, 20, 67, device=device, requires_grad=True)
    decoded1 = decoded0.detach().clone().requires_grad_(True)
    geom = posterior.smpl_mean.reshape(1, 12).expand(3, -1)
    st = torch.tensor([[0,1,2,3,4,5,6,1,0,2,3,5,6,1,0,4,3,2,1,0]] * 3,
                      device=device, dtype=torch.long).reshape(3,1,20).expand(-1,2,-1)
    lengths = torch.tensor([20, 17, 12], device=device)
    variance = torch.linspace(0.1, 1.0, 3, device=device)
    old = old_ns["physical_nll"](decoded0, lengths, mean, std, geom, st,
        posterior.observation_likelihood, variance, 0.0003890523122530724)
    new = physical_nll(decoded1, lengths, mean, std, geom, st,
        posterior.observation_likelihood, variance, 0.0003890523122530724)
    old_total, new_total = sum(old.values()), sum(new.values())
    old_grad = torch.autograd.grad(old_total, decoded0)[0]
    new_grad = torch.autograd.grad(new_total, decoded1)[0]
    control = {"value_abs_error": float((old_total-new_total).abs()),
               "gradient_max_abs_error": float((old_grad-new_grad).abs().max())}
    if control["value_abs_error"] > 1e-6 or control["gradient_max_abs_error"] > 1e-6:
        raise RuntimeError(f"historical control mismatch: {control}")

    # Real batch from the exact next training position, with the two objectives replayed identically.
    train = training.dataset("train", np.load(training.NORMALIZER/"Mean.npy").astype("float32"),
                             np.load(training.NORMALIZER/"Std.npy").astype("float32"))
    order = np.random.default_rng(3407 + 5).permutation(len(train))
    indices = order[5440:5504]
    batch = training.batch_at(train, indices, 102001, device)
    ae = AE_models["AE_Model"](input_width=67)
    ae.load_state_dict(torch.load(AE_PATH, map_location="cpu", weights_only=False)["ae"], strict=True)
    ae.to(device).eval().requires_grad_(False)
    model = MARDM_models["MARDM-DDPM-XL"](
        ae_dim=ae.output_emb_width, cond_mode="text", temporal_stride=ae.temporal_stride,
        contact_model=posterior).to(device)
    ck = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False, mmap=True)
    missing, unexpected = model.load_state_dict(ck["mardm"], strict=False)
    if unexpected or any(not k.startswith("clip_model.") for k in missing):
        raise RuntimeError(f"raw model restore mismatch: {missing}/{unexpected}")
    del ck
    model.train(); model.clip_model.eval()
    c = 0.0003890523122530724
    r0, t0, times0, trace0 = training.objective(model, ae, posterior, batch, mean, std, c,
                                                202001, False, True)
    r1, t1, times1, trace1 = training.objective(model, ae, posterior, batch, mean, std, c,
                                                202001, True, True)
    p0 = r0.double() + sum(v.double() for k,v in t0.items() if k != "air_height")
    p1 = r1.double() + sum(v.double() for v in t1.values())
    air = t1["air_height"]
    parameters = [p for p in model.parameters() if p.requires_grad]
    g0 = torch.autograd.grad(p0, parameters, retain_graph=True, allow_unused=True)
    g1 = torch.autograd.grad(p1, parameters, retain_graph=True, allow_unused=True)
    ga = torch.autograd.grad(air, parameters, allow_unused=True)
    def grad_norm(values):
        return float(sum(x.detach().square().sum() for x in values if x is not None).sqrt())
    identity = {
        "batch_sha256": batch[3], "indices_sha256": sha_bytes(indices.tobytes()),
        "timesteps_equal": bool(torch.equal(times0, times1)),
        "contact_states_equal": trace0["states_sha256"] == trace1["states_sha256"],
        "forward_rng_before_equal": trace0["forward_rng_before"] == trace1["forward_rng_before"],
        "forward_rng_after_equal": trace0["forward_rng_after"] == trace1["forward_rng_after"],
        "p1_minus_p0_abs_error_vs_air": float(((p1-p0)-air.double()).abs().detach()),
        "common_component_max_abs_error": float(max(
            (r1-r0).abs().detach(),
            *[(t1[k]-t0[k]).abs().detach() for k in ("height", "pitch", "velocity", "penetration")]
        )),
        "p0_finite": bool(torch.isfinite(p0)), "p1_finite": bool(torch.isfinite(p1)),
        "air_finite": bool(torch.isfinite(air)), "p0_grad_norm": grad_norm(g0),
        "p1_grad_norm": grad_norm(g1), "air_grad_norm": grad_norm(ga),
        "states_sha256": trace0["states_sha256"],
        "forward_rng_before_sha256": trace0["forward_rng_before"],
        "forward_rng_after_sha256": trace0["forward_rng_after"],
    }
    if not all(identity[k] for k in ("timesteps_equal", "contact_states_equal",
             "forward_rng_before_equal", "forward_rng_after_equal", "p0_finite", "p1_finite", "air_finite")):
        raise RuntimeError(f"matched real batch replay failed: {identity}")
    if identity["p1_minus_p0_abs_error_vs_air"] > 1e-5 or \
            identity["common_component_max_abs_error"] > 1e-5 or identity["air_grad_norm"] <= 0:
        raise RuntimeError(f"AIR objective does not match/add gradients: {identity}")

    # The two arms share the exact initial raw weights. Replay a prescribed plan twice.
    sys.path.insert(0, str(ROOT / "research/prescribed-contact-execution"))
    import run_prescribed_contact as prescribed
    model.eval()
    init_motion_0 = prescribed.generate_one(
        model, ae, posterior, "02_lift_left_early", 2026122901, device,
        (np.load(training.NORMALIZER / "Mean.npy"), np.load(training.NORMALIZER / "Std.npy")))
    init_motion_1 = prescribed.generate_one(
        model, ae, posterior, "02_lift_left_early", 2026122901, device,
        (np.load(training.NORMALIZER / "Mean.npy"), np.load(training.NORMALIZER / "Std.npy")))
    generated_equal = all(np.array_equal(init_motion_0[key], init_motion_1[key])
                          for key in ("native", "world", "states", "geometry"))
    if not generated_equal:
        raise RuntimeError("same-initialization prescribed generation replay differed")
    identity["same_initialization_generation_equal"] = generated_equal
    identity["initial_generated_world_sha256"] = sha_bytes(init_motion_0["world"].tobytes())

    result = {"device": torch.cuda.get_device_name(device), "initialization": init,
              "control_equivalence": control, "air_residual": residual_checks,
              "real_batch_identity": identity,
              "arms": {"P0": "same raw and EMA, optimizer, scheduler, RNG, data position from P checkpoint",
                       "P1": "same checkpoint; include_air_height=True"}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
