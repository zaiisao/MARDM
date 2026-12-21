"""Explicit, hash-bound direct-only profile. Loading never restores an optimizer."""
import hashlib
import json
from pathlib import Path
import torch
from models.PhysMARD import physmard_manuscript
from models.AE import AE_models
from models.foot_contact.frozen_armc import FrozenArmC
from models.foot_contact.lengths import contact_prior_for_lengths

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "configs/physics_ready_direct_armc.json"
ARTIFACTS = {
    "generator": ("/disk3/jaehoon/full_dataset_contact_diffusion_recovery_20261221/step_10000.pt", "model", "ea2e4e2d2f64f53d8f810984f5c78890cfa331291af6cc13b2009f994312a607"),
    "projection": ("/disk1/jaehoon/direct_only_contact_training_20261222/projection_02000.pt", "weight", "b26ac4a8a1a221e4cd244e837881304a86e836982c78157c1a140f5768d22a98"),
    "ae": ("/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar", "ae", "a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79"),
    "teacher": ("/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage1_best_3407.pt", "state_dict", "726e699f5e23e5a8f82e4930884eb3e77be00cd4065241e2380e8c980c3ed51a"),
    "deployment": ("/disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage2_best_3407.pt", "state_dict", "b3b904119a61eb981fae993753019c0290ac07975d564063398e8050c6002949"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_artifact(name):
    path, key, digest = ARTIFACTS[name]
    if sha256(path) != digest:
        raise RuntimeError(f"{name}: checkpoint SHA256 mismatch")
    return torch.load(path, map_location="cpu", weights_only=False)[key]


def checked_load(model, state, allowed_missing=()):
    current = model.state_dict()
    missing = set(current) - set(state)
    unexpected = set(state) - set(current)
    invalid = [k for k in set(current) & set(state)
               if current[k].shape != state[k].shape or current[k].dtype != state[k].dtype]
    if unexpected or invalid or any(not k.startswith(allowed_missing) for k in missing):
        raise RuntimeError(f"checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}, invalid={sorted(invalid)}")
    model.load_state_dict(state, strict=False)


def verify_dependencies(paths=None):
    """Check fixed profile assets, or supplied replacement normalization paths."""
    deps = json.loads((ROOT / "configs/physics_ready_direct_dependencies.json").read_text())
    if paths is not None:
        for local in paths:
            local = Path(local)
            matches = [digest for path, digest in deps.items() if Path(path).name == local.name]
            if len(matches) != 1 or sha256(local) != matches[0]:
                raise RuntimeError(f"normalization dependency mismatch: {local}")
        return
    for path, digest in deps.items():
        if path.endswith(("Mean.npy", "Std.npy", "caption_embs.pt", "finest.tar")):
            continue
        local = ROOT / "models/foot_contact/support_geometry.json" if path.endswith("support_geometry.json") else Path(path)
        if sha256(local) != digest:
            raise RuntimeError(f"dependency hash mismatch: {local}")


def load_profile(name="physics_ready_direct_armc", device="cpu"):
    verify_dependencies()
    config = json.loads(PROFILE.read_text())
    required = dict(representation="ric", features=263, latent_dim=512, fps=20, stride=4,
                    prediction="xstart", diffusion_objective="native", diffusion_schedule="cosine",
                    conditioning="direct_only", contact_features="foot_frame_state_56",
                    geometry="fixed_side_specific_smpl_mean", posterior="armc_stage1_frozen",
                    prior="armc_stage2_frozen", mar_iterations=18, ddpm_steps=50, cfg=1.0,
                    physical_variance="constant", geometry_gradient="detached", penetration=False)
    if any(config.get(k) != v for k, v in required.items()):
        raise RuntimeError("profile configuration differs from the bound checkpoint contract")
    if name != config["identity"]:
        raise ValueError("unknown physics-ready profile")
    model = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart",
        use_kl=False, contact_conditioning=True, contact_attention_mode="aligned_local",
        diffusion_objective=config["diffusion_objective"],
        physical_variance=config["physical_variance"], geometry_gradient=config["geometry_gradient"],
        penetration=config["penetration"])
    base = load_artifact("generator")
    expected_missing = {k for k in model.state_dict() if k.startswith("clip_model.")}
    if set(model.state_dict()) - set(base) != expected_missing:
        raise RuntimeError("base checkpoint missing-key set differs from the CLIP-only contract")
    checked_load(model, base, ("clip_model.",))
    del base
    model.DiffMLPs.net.enable_direct_contact()
    model.enable_direct_only_contact()
    weight = load_artifact("projection")
    target = model.DiffMLPs.net.contact_embed.weight
    if weight.shape != target.shape or weight.dtype != target.dtype:
        raise RuntimeError("direct projection schema mismatch")
    with torch.no_grad():
        target.copy_(weight)
    model.to(device).eval().requires_grad_(False)
    ae = AE_models["AE_Model"](input_width=67)
    checked_load(ae, load_artifact("ae"))
    teacher, deployment = FrozenArmC(), FrozenArmC()
    checked_load(teacher, load_artifact("teacher"))
    checked_load(deployment, load_artifact("deployment"))
    return (model, ae.to(device).eval().requires_grad_(False),
            teacher.to(device).eval().requires_grad_(False),
            deployment.to(device).eval().requires_grad_(False))


def generator_trainable_names(model):
    """Historical full-generator policy, excluding CLIP and bypassed MAR state modules."""
    names = tuple(n for n, _ in model.named_parameters()
                  if not n.startswith("clip_model.")
                  and ".contact_cross_attn." not in n
                  and (not n.startswith("contact_adapter.")
                       or n.startswith(("contact_adapter.geometry_side.",
                                        "contact_adapter.geometry_projection."))))
    if "DiffMLPs.net.contact_embed.weight" not in names:
        raise RuntimeError("direct projection is not installed")
    return names


@torch.no_grad()
def frozen_condition_terms(posterior, ankle, toe, lengths, text):
    from models.foot_contact.chain import chain_log_partition_forward, ffbs_sample
    batch, frames = len(lengths), ankle.shape[1]
    sides = torch.arange(2, device=ankle.device).repeat(batch)
    lens = lengths.repeat_interleave(2)
    geom = posterior.smpl_mean[sides]
    frame, velocity = posterior.compatibility(ankle, toe, geom, lens)
    initial, transition = contact_prior_for_lengths(posterior.contact_prior, text.repeat_interleave(2, 0), geom, sides, frames, lens)
    edge = transition + velocity
    paths = ffbs_sample(initial, frame, edge, lens, 1)[0]
    logz = chain_log_partition_forward(initial, frame, edge, lens)
    zero = logz.new_zeros(())
    covariance = geom.new_zeros((len(geom), 6, 6))
    diagnostics = dict(measurement_log_partition=logz.mean(), geometry_kl_raw=zero,
                       geometry_mean=geom, population_mean=geom,
                       geometry_cholesky=covariance, population_cholesky=covariance)
    return (geom.reshape(batch, 12), paths.reshape(batch, 2, frames),
            -logz.reshape(batch, 2).sum(-1).mean(), zero, diagnostics)


def load_bundle(path, device="cpu"):
    """Load only the exact published weights-only artifact, with strict schemas."""
    verify_dependencies()
    manifest = json.loads((ROOT / "verification/direct_consolidation/weights_manifest.json").read_text())
    if sha256(PROFILE) != manifest["profile_sha256"] or sha256(path) != manifest["sha256"]:
        raise RuntimeError("weights bundle or profile hash mismatch")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if set(bundle) != {"identity", "generator", "autoencoder", "teacher", "deployment"} or bundle["identity"] != "physics_ready_direct_armc":
        raise RuntimeError("unexpected bundle schema")
    model = physmard_manuscript(ae_dim=512, cond_mode="text", prediction="xstart",
        use_kl=False, contact_conditioning=True, contact_attention_mode="aligned_local",
        diffusion_objective="native", physical_variance="constant", geometry_gradient="detached")
    model.DiffMLPs.net.enable_direct_contact()
    model.enable_direct_only_contact()
    ae = AE_models["AE_Model"](input_width=67)
    teacher, deployment = FrozenArmC(), FrozenArmC()
    for module, key in ((model,"generator"),(ae,"autoencoder"),(teacher,"teacher"),(deployment,"deployment")):
        checked_load(module, bundle[key])
        module.to(device).eval().requires_grad_(False)
    return model, ae, teacher, deployment

@torch.no_grad()
def generate_profile(model, deployment, captions, token_lengths, generator=None):
    """Native CFG=1 generation using the separately distilled Stage II prior."""
    device = next(model.parameters()).device
    lengths = torch.as_tensor(token_lengths, device=device, dtype=torch.long)
    if len(captions) != len(lengths) or (lengths < 1).any() or (lengths > 196 // 4).any():
        raise ValueError("invalid profile generation lengths")
    text = model.encode_text(captions)
    geometry, states = deployment.deployment(text, lengths * 4, int(lengths.max()) * 4, generator)
    return model.generate(captions, lengths, 18, 1., geometry=geometry, contact_states=states)


def configure_canonical_objective(model, *, historical_replay=False):
    """Select the superseded DDIM-based objective for historical replay only."""
    if not historical_replay:
        raise ValueError("old shared objective is retired; use load_upstream_aligned_profile")
    config = json.loads((ROOT / "configs/canonical_shared_objective.json").read_text())
    calibration = ROOT / config["calibration"]
    if sha256(calibration) != config["calibration_sha256"]:
        raise RuntimeError("canonical calibration hash mismatch")
    measured = json.loads(calibration.read_text())["coefficient"]
    options = config["model_options"]
    if measured != config["physics_coefficient"] or measured != options["physics_coefficient"]:
        raise RuntimeError("canonical coefficient mismatch")
    if options["joint_objective"] != "shared_prediction_regularized":
        raise RuntimeError("unexpected canonical objective")
    model.joint_objective = options["joint_objective"]
    model.physics_coefficient = measured
    return config


def load_canonical_profile(device="cpu", *, historical_replay=False):
    """Historical compatibility loader, never the active training selection."""
    if not historical_replay:
        raise ValueError("old canonical objective is retired; use load_upstream_aligned_profile")
    bundle = load_profile(device=device)
    configure_canonical_objective(bundle[0], historical_replay=True)
    selected = set(generator_trainable_names(bundle[0]))
    for name, parameter in bundle[0].named_parameters():
        parameter.requires_grad_(name in selected)
    return bundle


def load_upstream_aligned_profile(*, coefficient, device="cpu"):
    """Load the pinned existing weights, select native data loss, no training.

    The old load_canonical_profile requires explicit historical_replay=True.
    No historical calibration coefficient is inherited here.
    """
    import math
    if coefficient is None or not math.isfinite(float(coefficient)) or coefficient < 0:
        raise ValueError("explicit finite nonnegative coefficient required")
    bundle = load_profile(device=device)
    model = bundle[0]
    config = json.loads((ROOT / "configs/upstream_aligned_physmard.json").read_text())
    if (config["features"] != 67 or config["diffusion_samples_per_token"] != model.diffmlps_batch_mul
            or config["diffusion_steps"] != model.DiffMLPs.train_diffusion.num_timesteps
            or config["prediction"] != model.DiffMLPs.prediction):
        raise RuntimeError("upstream-aligned profile does not match checkpoint architecture")
    model.joint_objective = "native_prediction_regularized"
    model.physics_coefficient = float(coefficient)
    model.diffusion_objective = "native"
    model.conditioning_demanding_probability = 0.
    selected = set(generator_trainable_names(model))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in selected)
    return bundle


def upstream_aligned_loss(model, ae, normalized_motion, frame_lengths, captions,
                          geometry, states, *, mean, std, scales):
    """Use upstream's fixed-size, normalized zero-padded AE input.

    Supply the native dataset's normalized motion and valid frame lengths; this
    wrapper validates and reconstructs the original padding convention. The
    frozen AE decoder retains differentiability with respect to its input.
    """
    if getattr(model, "joint_objective", None) != "native_prediction_regularized":
        raise ValueError("load_upstream_aligned_profile must be selected explicitly")
    if normalized_motion.ndim != 3 or normalized_motion.shape[-1] != 67:
        raise ValueError("expected native normalized [B,F,67] motion")
    batch, frames, _ = normalized_motion.shape
    lengths = torch.as_tensor(frame_lengths, device=normalized_motion.device, dtype=torch.long)
    if (lengths.shape != (batch,) or (lengths < 4).any() or (lengths > frames).any()
            or (lengths > 196).any() or (lengths % 4).any() or frames > 196):
        raise ValueError("frame lengths must be valid multiples of four, up to 196")
    if geometry.shape != (batch, 12) or states.shape != (batch, 2, frames) or states.dtype != torch.long:
        raise ValueError("expected [B,12] geometry and matching [B,2,F] int64 states")
    mean = torch.as_tensor(mean, device=normalized_motion.device, dtype=normalized_motion.dtype)
    std = torch.as_tensor(std, device=normalized_motion.device, dtype=normalized_motion.dtype)
    if (mean.shape != (67,) or std.shape != (67,) or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("native mean/std must be finite 67-channel vectors with positive std")
    if ae.training or any(p.requires_grad for p in ae.parameters()):
        raise ValueError("AE must be frozen and in eval mode")
    valid = torch.arange(frames, device=lengths.device)[None] < lengths[:, None]
    normalized_motion = torch.where(valid[..., None], normalized_motion, 0.)
    padded = torch.nn.functional.pad(normalized_motion, (0, 0, 0, 196 - frames))
    states = torch.nn.functional.pad(torch.where(valid[:, None], states, 0), (0, 196-frames))
    with torch.no_grad():
        latents = ae.encode(padded)
    token_lengths = lengths // 4
    return model.forward_loss(latents, captions, token_lengths,
        decoder=lambda z: ae.decode_for_valid_lengths(z, token_lengths),
        mean=mean, std=std, geometry=geometry, contact_states=states,
        contact_calibration=scales, return_terms=True)
