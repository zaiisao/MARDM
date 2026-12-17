"""Physical observation likelihood for the seven-state foot-contact model."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions
from .semantics import SLIDE, STICK, classify_contact_transitions


class PhysicalObservationLikelihoodMixin:
    """Root-level likelihood parameters and methods for checkpoint-compatible integration.

    A posterior can inherit this mixin and call
    ``_init_physical_observation_likelihood()`` after ``nn.Module.__init__``.
    The parameters then keep their original root-level state-dict names.
    """

    def _init_physical_observation_likelihood(self):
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

    def compatibility(self, ankle, toe, geometry, lengths, scales=None, ground_height=0.0):
        """Return normalized frame and edge observation log densities for a geometry draw."""
        if ankle.ndim != 3 or toe.shape != ankle.shape or ankle.shape[-1] != 3:
            raise ValueError("ankle and toe must have matching [B, F, 3] shapes")
        b, t = ankle.shape[:2]
        lengths = torch.as_tensor(lengths, device=ankle.device, dtype=torch.long)
        if lengths.shape != (b,) or (lengths < 1).any() or (lengths > t).any():
            raise ValueError("likelihood lengths must be in [1, F]")
        if geometry.shape != (b, 6):
            raise ValueError("geometry must have shape [B, 6]")
        valid = torch.arange(t, device=ankle.device)[None] < lengths[:, None]
        safe_ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
        unit_x = torch.zeros_like(safe_ankle)
        unit_x[..., 0] = 1.0
        safe_toe = torch.where(valid[..., None], toe, safe_ankle + unit_x)
        points = support_point_positions(safe_ankle, safe_toe, geometry)
        _, _, _, pitch = foot_frame(safe_ankle, safe_toe)
        # states 0..4 use ball/pad; states 5..6 use toe tip
        support_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=ankle.device)
        heights = points[..., 1][:, :, support_ids] - float(ground_height)
        sc = self.scales() if scales is None else scales
        state = torch.arange(7, device=ankle.device)
        airborne = state == 0
        flat = (state == 1) | (state == 2)
        hdist_air = Normal(sc['air_height_mean'], sc['air_height_sd'])
        hdist_contact = Normal(0., sc['contact_height_sd'])
        hll = torch.where(airborne[None, None], hdist_air.log_prob(heights), hdist_contact.log_prob(heights))
        flat_target = flat_ankle_to_toe_angle(geometry)
        pflat = Normal(flat_target[:, None, None], sc['flat_pitch_sd']).log_prob(pitch)
        pother = Normal(sc['other_pitch_mean'], sc['other_pitch_sd']).log_prob(pitch)
        pll = torch.where(flat[None, None], pflat.expand(-1, -1, 7), pother.expand(-1, -1, 7))
        frame = hll + pll
        v = (points[:, 1:] - points[:, :-1])[..., [0, 2]] * FPS
        chosen_point = support_ids[None, None, :].expand(b, t - 1, -1)
        vi = torch.gather(v[:, :, None].expand(-1, -1, 7, -1, -1), 3,
                          chosen_point[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
        prev = torch.arange(7, device=ankle.device)[:, None]
        cur = torch.arange(7, device=ankle.device)[None, :]
        transition_class = classify_contact_transitions(prev, cur)
        stick = transition_class == STICK
        slide = transition_class == SLIDE
        sd = torch.where(stick, sc['stick_speed_sd'], torch.where(slide, sc['slide_speed_sd'], sc['free_speed_sd']))
        edge_ll = Normal(0., sd[None, None, :, :, None]).log_prob(vi[:, :, None]).sum(-1)
        # Zero first-frame velocity is represented by no edge term at t=1.
        frame = frame * valid[:, :, None]
        edge_ll = edge_ll * (torch.arange(t - 1, device=ankle.device)[None, :, None, None] + 1 < lengths[:, None, None, None])
        return frame, edge_ll


class PhysicalObservationLikelihood(nn.Module, PhysicalObservationLikelihoodMixin):
    """Standalone likelihood module; parameter names remain unprefixed in its state dict."""

    def __init__(self):
        super().__init__()
        self._init_physical_observation_likelihood()
