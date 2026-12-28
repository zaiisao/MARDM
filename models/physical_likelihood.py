import torch
from torch.distributions import Normal

from models.foot_contact.geometry import (
    FootState,
    STICK,
    classify_contact_transitions,
    foot_measurements,
    horizontal_support_velocities,
    support_indices,
)
from models.foot_contact.likelihood import ObservationLikelihood
from utils.motion_process import recover_from_ric


def gaussian_nll(residual, std, mask, variance_scale):
    while variance_scale.ndim < residual.ndim:
        variance_scale = variance_scale.unsqueeze(-1)
    std = std * variance_scale
    nll = -Normal(0, std).log_prob(residual)
    return (nll * mask).sum() / residual.shape[0]


def physical_nll(
    decoded,
    lengths,
    mean,
    std,
    geometry,
    states,
    observation_likelihood: ObservationLikelihood,
    posterior_variance,
    c_pidm,
    sticking_velocity_nu=None,
):
    batch, frames, _ = decoded.shape

    # Valid motion frames
    lengths = torch.as_tensor(lengths, device=decoded.device)
    valid = torch.arange(frames, device=decoded.device) < lengths[:, None]
    valid = valid[:, None, :].expand(-1, 2, -1)
    states = states[..., :frames]
    flat = (
        (states == FootState.FLAT_STICKING)
        | (states == FootState.FLAT_SLIDING)
    )

    # Recover world-space foot joints
    joints = recover_from_ric(decoded.float() * std + mean, 22)
    ankle = joints[:, :, [7, 8]].transpose(1, 2)
    toe = joints[:, :, [10, 11]].transpose(1, 2)

    # Prevent degenerate foot geometry in padded frames
    ankle = torch.where(valid[..., None], ankle, 0.0)
    unit = torch.zeros_like(ankle)
    unit[..., 0] = 1.0
    toe = torch.where(valid[..., None], toe, ankle + unit)

    # Compute physical foot geometry
    geometry = geometry.reshape(batch * 2, 6)
    ankle = ankle.reshape(batch * 2, frames, 3)
    toe = toe.reshape(batch * 2, frames, 3)

    points, pitch, flat_pitch = foot_measurements(
        ankle, toe, geometry, pitch_mask=(valid & flat).reshape(batch * 2, frames)
    )
    points = points.reshape(batch, 2, frames, 3, 3)

    pitch = pitch.squeeze(-1).reshape(batch, 2, frames)
    flat_pitch = flat_pitch.reshape(batch, 2, 1)

    support_ids = support_indices(states)
    support = points.gather(
        3, support_ids[..., None, None].expand(-1, -1, -1, 1, 3)
    ).squeeze(3)

    scales = observation_likelihood.scales()
    height_sd = torch.as_tensor(
        scales["contact_height_sd"], device=decoded.device
    ).detach()
    pitch_sd = torch.as_tensor(
        scales["flat_pitch_sd"], device=decoded.device
    ).detach()
    speed_sd = torch.as_tensor(
        scales["stick_speed_sd"], device=decoded.device
    ).detach()
    variance_scale = torch.sqrt(posterior_variance / c_pidm)

    # Contact height
    grounded = states != FootState.AIRBORNE
    height_nll = gaussian_nll(
        support[..., 1], height_sd, valid & grounded, variance_scale
    )

    # Flat-foot pitch
    pitch_nll = gaussian_nll(
        pitch - flat_pitch, pitch_sd, valid & flat, variance_scale
    )

    # Ground penetration
    penetration = (-points[..., 1].amin(dim=-1)).relu()
    penetration_nll = gaussian_nll(
        penetration, height_sd, valid, variance_scale
    )

    # Horizontal velocity of the same support point across each transition
    velocities = horizontal_support_velocities(points)
    destination = support_ids[:, :, 1:]
    velocity = velocities.gather(
        3, destination[..., None, None].expand(-1, -1, -1, 1, 2)
    ).squeeze(3)

    sticking = classify_contact_transitions(
        states[..., :-1], states[..., 1:]
    ) == STICK

    valid_edges = valid[..., :-1] & valid[..., 1:]

    if sticking_velocity_nu is None:
        velocity_nll = gaussian_nll(
            velocity, speed_sd, (valid_edges & sticking)[..., None], variance_scale
        )
    else:
        if sticking_velocity_nu <= 0:
            raise ValueError('sticking_velocity_nu must be positive')
        sigma_eff = speed_sd * variance_scale
        while sigma_eff.ndim < velocity.ndim - 1:
            sigma_eff = sigma_eff.unsqueeze(-1)
        q = (velocity / sigma_eff.unsqueeze(-1)).square().sum(dim=-1)
        nu_plus_d = float(sticking_velocity_nu) + 2.0
        student = (nu_plus_d / 2.0) * torch.log1p(q / nu_plus_d)
        velocity_nll = (student * (valid_edges & sticking)).sum() / batch

    return {
        "height": height_nll,
        "pitch": pitch_nll,
        "velocity": velocity_nll,
        "penetration": penetration_nll,
    }
