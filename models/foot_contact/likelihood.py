"""Physical observation likelihood for the seven-state foot-contact model."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .geometry import FPS, foot_frame, flat_ankle_to_toe_angle, support_point_positions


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

    def compatibility(self, ankle, toe, geometry, lengths):
        """Return normalized frame and edge observation log densities for a geometry draw."""
        b, t = ankle.shape[:2]
        points = support_point_positions(ankle, toe, geometry)
        _, _, _, pitch = foot_frame(ankle, toe)
        # states 0..4 use ball/pad; states 5..6 use toe tip
        support_ids = torch.tensor([1, 1, 1, 1, 1, 2, 2], device=ankle.device)
        heights = points[..., 1][:, :, support_ids]
        sc = self.scales()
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
        # transition class determined by state pair: sticking self-transition, sliding
        # within same region pair, otherwise free. region state pairs are 1/2, 3/4, 5/6.
        prev = torch.arange(7, device=ankle.device)[:, None]
        cur = torch.arange(7, device=ankle.device)[None, :]
        groups = torch.tensor([0, 1, 1, 2, 2, 3, 3], device=ankle.device)
        same_group = groups[:, None] == groups[None, :]
        stick = (prev == cur) & (cur != 0)
        slide = same_group & ~stick & (cur != 0) & (prev != 0)
        sd = torch.where(stick, sc['stick_speed_sd'], torch.where(slide, sc['slide_speed_sd'], sc['free_speed_sd']))
        edge_ll = Normal(0., sd[None, None, :, :, None]).log_prob(vi[:, :, None]).sum(-1)
        # Zero first-frame velocity is represented by no edge term at t=1.
        frame = frame * (torch.arange(t, device=ankle.device)[None, :, None] < lengths[:, None, None])
        edge_ll = edge_ll * (torch.arange(t - 1, device=ankle.device)[None, :, None, None] + 1 < lengths[:, None, None, None])
        return frame, edge_ll


class PhysicalObservationLikelihood(nn.Module, PhysicalObservationLikelihoodMixin):
    """Standalone likelihood module; parameter names remain unprefixed in its state dict."""

    def __init__(self):
        super().__init__()
        self._init_physical_observation_likelihood()
