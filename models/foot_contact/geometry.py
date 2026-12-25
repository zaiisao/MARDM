"""Anatomical foot support-point geometry and contact states."""
import json
from enum import IntEnum
from pathlib import Path

import torch

FPS = 20.0
GEOMETRY_DIM = 6


class SupportPoint(IntEnum):
    HEEL = 0
    PAD = 1
    TOE_TIP = 2


class FootState(IntEnum):
    AIRBORNE = 0
    FLAT_STICKING = 1
    FLAT_SLIDING = 2
    FOREFOOT_STICKING = 3
    FOREFOOT_SLIDING = 4
    TOE_TIP_STICKING = 5
    TOE_TIP_SLIDING = 6


STICK = 0
SLIDE = 1
FREE = 2


def support_indices(states):
    """Return pad or toe-tip support indices for seven-state contacts."""
    if torch.is_tensor(states):
        return torch.where(states >= 5, 2, 1)
    return 2 if int(states) >= 5 else 1


def classify_contact_transitions(previous, current):
    """Classify broadcastable state pairs as sticking, sliding, or free."""
    if not torch.is_tensor(previous) and not torch.is_tensor(current):
        previous, current = int(previous), int(current)
        if previous == current and current in (1, 3, 5):
            return STICK
        same_region = (
            (1 <= previous <= 2 and 1 <= current <= 2)
            or (3 <= previous <= 4 and 3 <= current <= 4)
            or (5 <= previous <= 6 and 5 <= current <= 6)
        )
        return SLIDE if same_region else FREE

    reference = previous if torch.is_tensor(previous) else current
    previous = torch.as_tensor(previous, device=reference.device, dtype=torch.long)
    current = torch.as_tensor(current, device=reference.device, dtype=torch.long)
    previous, current = torch.broadcast_tensors(previous, current)
    sticking = (previous == current) & (
        (current == 1) | (current == 3) | (current == 5)
    )
    same_region = (
        ((previous >= 1) & (previous <= 2) & (current >= 1) & (current <= 2))
        | ((previous >= 3) & (previous <= 4) & (current >= 3) & (current <= 4))
        | ((previous >= 5) & (previous <= 6) & (current >= 5) & (current <= 6))
    )
    sliding = same_region & ~sticking
    return torch.where(sticking, STICK, torch.where(sliding, SLIDE, FREE))


def foot_frame(ankle, toe, pitch_mask=None):
    """Return ankle-to-toe direction, perpendicular-up direction, length and angle per frame."""
    if ankle.shape != toe.shape or ankle.ndim < 1 or ankle.shape[-1] != 3:
        raise ValueError("ankle and toe must have matching [..., 3] shapes")
    if not torch.isfinite(ankle).all() or not torch.isfinite(toe).all():
        raise ValueError("valid ankle and toe coordinates must be finite")
    d = toe - ankle
    length = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    if (length == 0).any():
        raise ValueError("ankle-to-toe direction is undefined for zero-length feet")
    ankle_to_toe_direction = d / length
    world_up = torch.zeros_like(ankle_to_toe_direction)
    world_up[..., 1] = 1.0
    world_up_component_along_foot = torch.sum(
        world_up * ankle_to_toe_direction, dim=-1, keepdim=True
    )
    world_up_perpendicular_to_foot = (
        world_up - world_up_component_along_foot * ankle_to_toe_direction
    )
    upward_perpendicular_length = torch.linalg.vector_norm(
        world_up_perpendicular_to_foot, dim=-1, keepdim=True
    )
    if (upward_perpendicular_length == 0).any():
        raise ValueError("perpendicular-up direction is undefined for vertical feet")
    upward_perpendicular_direction = world_up_perpendicular_to_foot / upward_perpendicular_length
    # Excluded pitch states use a constant input so asin cannot create masked NaN gradients.
    pitch_y = ankle_to_toe_direction[..., 1:2]
    if pitch_mask is not None:
        pitch_y = torch.where(pitch_mask[..., None], pitch_y, torch.zeros_like(pitch_y))
    ankle_to_toe_angle = torch.asin(pitch_y)
    return ankle_to_toe_direction, upward_perpendicular_direction, length, ankle_to_toe_angle


def foot_measurements(ankle, toe, geometry, pitch_mask=None):
    """Return support points, foot pitch and the geometry's flat-foot pitch."""
    if geometry.shape[-1] != GEOMETRY_DIM or not torch.isfinite(geometry).all():
        raise ValueError("foot geometry must be finite with six coordinates per foot")
    direction, perpendicular, length, pitch = foot_frame(ankle, toe, pitch_mask)
    coefficients = geometry.reshape(-1, 1, 3, 2)
    offset = (
        coefficients[..., 0:1] * direction[:, :, None]
        + coefficients[..., 1:2] * perpendicular[:, :, None]
    )
    points = ankle[:, :, None] + length[:, :, None] * offset
    flat_pitch = flat_ankle_to_toe_angle(geometry)
    return points, pitch, flat_pitch


def horizontal_support_velocities(points):
    """Return horizontal velocities for each support point between adjacent frames."""
    return (points[..., 1:, :, :] - points[..., :-1, :, :])[..., [0, 2]] * FPS


def flat_ankle_to_toe_angle(geom):
    """Ankle-to-toe angle at which the heel and pad are level.

    A point (a, b) sits at height L (a sin(angle) + b cos(angle)) above the ankle, so heel and pad are level when
    tan(angle) = -(b_heel - b_pad) / (a_heel - a_pad).
    """
    if geom.shape[-1] != GEOMETRY_DIM or not torch.isfinite(geom).all():
        raise ValueError("foot geometry must be finite with six coordinates per foot")
    g = geom.view(-1, 3, 2)

    heel_normal, pad_normal = g[:, SupportPoint.HEEL, 1], g[:, SupportPoint.PAD, 1]
    heel_along, pad_along = g[:, SupportPoint.HEEL, 0], g[:, SupportPoint.PAD, 0]

    normal_difference = heel_normal - pad_normal
    along_difference = heel_along - pad_along
    if (along_difference == 0).any():
        raise ValueError("flat pitch is undefined when heel and pad coordinates coincide")

    return torch.atan(-normal_difference / along_difference)


def load_support_geometry():
    cache = Path(__file__).resolve().parent / "support_geometry.json"
    if not cache.exists():
        raise FileNotFoundError(
            f"Support geometry cache not found: {cache}. "
            "Generate it with derive_support_geometry(model_dir=...) and a local SMPL model directory."
        )
    return json.loads(cache.read_text())['geometry']
