"""Reference Scheme 1 posterior terms and J0--J3 objective composition."""
import torch
import torch.nn.functional as F

from .foot_contact.chain import chain_log_partition_forward, ffbs_sample
from .foot_contact.geometry_distributions import full_covariance_kl, geometry_draw


KL_FLOOR_NATS = 0.1
OBJECTIVE_TERMS = {
    "J0": ("A",),
    "J1": ("A", "B"),
    "J2": ("A", "-C", "D"),
    "J3": ("A", "B", "-C", "D"),
}
EXPECTED_GRADIENT_GROUPS = {
    "A": ("generator", "geometry_posterior"),
    "B": ("generator", "geometry_posterior"),
    "-C": ("geometry_posterior", "contact_prior", "physical_tolerances"),
    "D": ("geometry_posterior", "geometry_population"),
}


def joint_posterior_terms(posterior, ankle, toe, lengths, text,
                          geometry_generator=None, path_generator=None,
                          kl_floor_nats=KL_FLOOR_NATS, geometry_noise=None):
    """Sample reparameterized geometry and FFBS paths; return negative log Z and KL floor."""
    batch, frames = lengths.shape[0], ankle.shape[1]
    sides = torch.arange(2, device=ankle.device).repeat(batch)
    flat_lengths = lengths[:, None].expand(-1, 2).reshape(-1)
    flat_text = text.repeat_interleave(2, dim=0)
    q_mean, q_chol = posterior.geometry_encoder(ankle, toe, flat_lengths, sides)
    if geometry_noise is None:
        noise = torch.randn(q_mean.shape, device=q_mean.device, dtype=q_mean.dtype,
                            generator=geometry_generator)
    else:
        noise = torch.as_tensor(geometry_noise, device=q_mean.device, dtype=q_mean.dtype)
        if noise.shape != q_mean.shape:
            raise ValueError(f"geometry_noise must have shape {tuple(q_mean.shape)}")
    geometry = geometry_draw(q_mean, q_chol, noise)
    p_mean, p_chol = posterior.geometry_population(flat_text, sides)
    kl = full_covariance_kl(q_mean, q_chol, p_mean, p_chol)

    frame, edge_likelihood = posterior.compatibility(ankle, toe, geometry, flat_lengths)
    initial, transition = posterior.contact_prior(flat_text, geometry, sides, frames)
    edge = transition + edge_likelihood
    with torch.no_grad():
        paths = ffbs_sample(
            initial.detach(), frame.detach(), edge.detach(), flat_lengths, 1,
            generator=path_generator,
        )[0]
    log_partition = chain_log_partition_forward(initial, frame, edge, flat_lengths)
    negative_log_measurement = -log_partition.reshape(batch, 2).sum(dim=1).mean()
    kl_floor = F.relu(kl - float(kl_floor_nats)).reshape(batch, 2).sum(dim=1).mean()
    paths = paths.reshape(batch, 2, frames)
    geometry = geometry.reshape(batch, 2, 6).reshape(batch, 12)
    diagnostics = {
        "measurement_log_partition": log_partition.detach().mean(),
        "geometry_kl_raw": kl.detach().mean(),
        "geometry_kl_floor": kl_floor.detach(),
        "state_occupancy": torch.bincount(paths.reshape(-1), minlength=7).float() / paths.numel(),
        "geometry_mean": q_mean,
        "geometry_cholesky": q_chol,
        "population_mean": p_mean,
        "population_cholesky": p_chol,
    }
    return geometry, paths, negative_log_measurement, kl_floor, diagnostics


def compose_joint_objective(arm, native_loss, physics_loss,
                            negative_log_measurement, kl_floor):
    """Compose A, B, -C and D for the four matched Scheme 1 configurations."""
    if arm not in OBJECTIVE_TERMS:
        raise ValueError(f"unknown joint objective {arm!r}")
    values = {"A": native_loss, "B": physics_loss,
              "-C": negative_log_measurement, "D": kl_floor}
    return sum((values[name] for name in OBJECTIVE_TERMS[arm]), native_loss.new_zeros(()))


def joint_parameter_groups(posterior):
    """Return the four posterior parameter groups used for Scheme 1 diagnostics."""
    return {
        "geometry_posterior": list(posterior.geometry_encoder.parameters()),
        "geometry_population": list(posterior.geometry_population.parameters()),
        "contact_prior": list(posterior.contact_prior.parameters()),
        "physical_tolerances": [
            posterior.raw_air_mean, posterior.raw_air_sd, posterior.raw_contact_sd,
            posterior.raw_flat_pitch_sd, posterior.other_pitch_mean,
            posterior.raw_other_pitch_sd, posterior.raw_stick_sd,
            posterior.raw_slide_increment, posterior.raw_free_increment,
        ],
    }


def set_joint_trainability(generator, posterior, arm, generator_parameter_names):
    """Freeze the P0 backbone and enable the reference posterior groups for J2/J3."""
    if arm not in OBJECTIVE_TERMS:
        raise ValueError(f"unknown joint objective {arm!r}")
    selected = set(generator_parameter_names)
    for name, parameter in generator.named_parameters():
        parameter.requires_grad_(name in selected)
    joint = arm in ("J2", "J3")
    for parameter in posterior.parameters():
        parameter.requires_grad_(joint)
    return joint


def joint_optimizer_parameter_groups(generator, posterior, arm, generator_parameter_names,
                                     generator_lr=1e-4, posterior_lr=1e-5,
                                     tolerance_lr=1e-6):
    """Build the original Scheme 1 optimizer groups after applying its trainability policy."""
    joint = set_joint_trainability(generator, posterior, arm, generator_parameter_names)
    posterior_groups = joint_parameter_groups(posterior)
    optimizer_groups = [{
        'params': [value for value in generator.parameters() if value.requires_grad],
        'lr': generator_lr,
        'initial_lr': generator_lr,
    }]
    if joint:
        for name, values in posterior_groups.items():
            lr = tolerance_lr if name == 'physical_tolerances' else posterior_lr
            optimizer_groups.append({'params': values, 'lr': lr, 'initial_lr': lr})
    return {'posterior': posterior_groups, 'optimizer': optimizer_groups}
