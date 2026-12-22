"""Physical observation likelihood for the seven-state foot-contact model."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .geometry import (
    SLIDE,
    STICK,
    classify_contact_transitions,
    foot_measurements,
    horizontal_support_velocities,
    support_indices,
)


class ObservationLikelihood(nn.Module):
    """Learned observation distributions for contact states and transitions."""

    def __init__(self):
        super().__init__()
        self.raw_air_mean = nn.Parameter(torch.tensor(-2.25))
        self.raw_air_sd = nn.Parameter(torch.tensor(-2.8))
        self.raw_contact_sd = nn.Parameter(torch.tensor(-3.5))
        self.raw_flat_pitch_sd = nn.Parameter(torch.tensor(-2.0))
        self.other_pitch_mean = nn.Parameter(torch.tensor(-0.3))
        self.raw_other_pitch_sd = nn.Parameter(torch.tensor(-1.2))
        self.raw_stick_sd = nn.Parameter(torch.tensor(-3.0))
        self.raw_slide_increment = nn.Parameter(torch.tensor(-2.0))
        self.raw_free_increment = nn.Parameter(torch.tensor(-1.0))

    def scales(self):
        stick = F.softplus(self.raw_stick_sd) + 1e-4
        slide = stick + F.softplus(self.raw_slide_increment) + 1e-4
        free = slide + F.softplus(self.raw_free_increment) + 1e-4
        return {
            'air_height_mean': F.softplus(self.raw_air_mean) + 1e-4,
            'air_height_sd': F.softplus(self.raw_air_sd) + 1e-4,
            'contact_height_sd': F.softplus(self.raw_contact_sd) + 1e-4,
            'flat_pitch_sd': F.softplus(self.raw_flat_pitch_sd) + 1e-4,
            'other_pitch_mean': self.other_pitch_mean,
            'other_pitch_sd': F.softplus(self.raw_other_pitch_sd) + 1e-4,
            'stick_speed_sd': stick, 'slide_speed_sd': slide, 'free_speed_sd': free,
        }

    def compatibility(self, ankle, toe, geometry, lengths):
        """Return frame and transition log densities for foot observations."""
        b, t = ankle.shape[:2]
        lengths = torch.as_tensor(lengths, device=ankle.device, dtype=torch.long)
        valid = torch.arange(t, device=ankle.device)[None] < lengths[:, None]
        safe_ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
        unit_x = torch.zeros_like(safe_ankle)
        unit_x[..., 0] = 1.0
        safe_toe = torch.where(valid[..., None], toe, safe_ankle + unit_x)
        points, pitch, flat_pitch = foot_measurements(safe_ankle, safe_toe, geometry)
        support_ids = support_indices(torch.arange(7, device=ankle.device))
        heights = points[..., 1][:, :, support_ids]
        scales = self.scales()
        state = torch.arange(7, device=ankle.device)
        airborne = state == 0
        flat = (state == 1) | (state == 2)
        hdist_air = Normal(scales["air_height_mean"], scales["air_height_sd"])
        hdist_contact = Normal(0.0, scales["contact_height_sd"])
        hll = torch.where(airborne[None, None], hdist_air.log_prob(heights), hdist_contact.log_prob(heights))
        pflat = Normal(flat_pitch[:, None, None], scales["flat_pitch_sd"]).log_prob(pitch)
        pother = Normal(scales["other_pitch_mean"], scales["other_pitch_sd"]).log_prob(pitch)
        pll = torch.where(flat[None, None], pflat.expand(-1, -1, 7), pother.expand(-1, -1, 7))
        frame = hll + pll
        velocities = horizontal_support_velocities(points)[:, :, support_ids]
        prev = torch.arange(7, device=ankle.device)[:, None]
        cur = torch.arange(7, device=ankle.device)[None, :]
        transition_class = classify_contact_transitions(prev, cur)
        stick = transition_class == STICK
        slide = transition_class == SLIDE
        speed_sd = torch.where(
            stick,
            scales["stick_speed_sd"],
            torch.where(slide, scales["slide_speed_sd"], scales["free_speed_sd"]),
        )
        edge_ll = Normal(0.0, speed_sd[None, None, :, :, None]).log_prob(
            velocities[:, :, None]
        ).sum(-1)
        frame = frame * valid[:, :, None]
        valid_edges = torch.arange(t - 1, device=ankle.device)[None] < lengths[:, None] - 1
        edge_ll = edge_ll * valid_edges[:, :, None, None]
        return frame, edge_ll
