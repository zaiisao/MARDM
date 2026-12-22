import torch
from torch.distributions import Normal

from models.foot_contact.geometry import (
    FPS,
    FootState,
    STICK,
    classify_contact_transitions,
    support_indices,
    foot_frame,
    support_point_positions,
    flat_ankle_to_toe_angle,
)
from utils.motion_process import recover_from_ric


def gaussian_nll(residual, std, mask):
    nll = -Normal(0, std).log_prob(residual)
    return (nll * mask).sum() / residual.shape[0]


def physical_nll(
    decoded, lengths, mean, std, geometry, states, scales
):
    batch, frames, _ = decoded.shape

    # Valid motion frames
    lengths = torch.as_tensor(lengths, device=decoded.device)
    valid = torch.arange(frames, device=decoded.device) < lengths[:, None]
    valid = valid[:, None, :].expand(-1, 2, -1)
    states = states[..., :frames]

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

    points = support_point_positions(ankle, toe, geometry)
    points = points.reshape(batch, 2, frames, 3, 3)

    pitch = foot_frame(ankle, toe)[-1].reshape(batch, 2, frames)
    flat_pitch = flat_ankle_to_toe_angle(geometry).reshape(batch, 2, 1)

    # Select the support point corresponding to each contact state
    indices = support_indices(states)
    indices = indices[..., None, None].expand(-1, -1, -1, 1, 3)
    support = points.gather(3, indices).squeeze(3)

    # Fixed observation uncertainties
    height_sd = torch.as_tensor(
        scales["contact_height_sd"], device=decoded.device
    ).detach()
    pitch_sd = torch.as_tensor(
        scales["flat_pitch_sd"], device=decoded.device
    ).detach()
    speed_sd = torch.as_tensor(
        scales["stick_speed_sd"], device=decoded.device
    ).detach()

    # Contact height
    grounded = states != FootState.AIR
    height_nll = gaussian_nll(
        support[..., 1], height_sd, valid & grounded
    )

    # Flat-foot pitch
    flat = (
        (states == FootState.FLAT_STICK)
        | (states == FootState.FLAT_SLIDE)
    )
    pitch_nll = gaussian_nll(
        pitch - flat_pitch, pitch_sd, valid & flat
    )

    # Ground penetration
    penetration = (-points[..., 1].amin(dim=-1)).relu()
    penetration_nll = gaussian_nll(
        penetration, height_sd, valid
    )

    # Horizontal velocity of the same support point across each transition
    destination = indices[:, :, 1:]
    previous = points[:, :, :-1].gather(3, destination).squeeze(3)
    current = points[:, :, 1:].gather(3, destination).squeeze(3)

    velocity = (current - previous)[..., [0, 2]] * FPS

    sticking = classify_contact_transitions(
        states[..., :-1], states[..., 1:]
    ) == STICK

    valid_edges = valid[..., :-1] & valid[..., 1:]

    velocity_nll = gaussian_nll(
        velocity, speed_sd, (valid_edges & sticking)[..., None]
    )

    return {
        "height": height_nll,
        "pitch": pitch_nll,
        "velocity": velocity_nll,
        "penetration": penetration_nll,
    }
