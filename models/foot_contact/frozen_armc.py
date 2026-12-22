"""Frozen, deterministic SMPL-mean Arm C contact inference."""
import torch
from torch import nn
from .geometry import load_support_geometry
from .likelihood import PhysicalObservationLikelihoodMixin
from .region_prior import FactorPrior
from .lengths import contact_prior_for_lengths
from .chain import ffbs_sample


class FrozenArmC(nn.Module, PhysicalObservationLikelihoodMixin):
    def __init__(self):
        super().__init__()
        anatomy = load_support_geometry()
        mean = torch.tensor([anatomy[s]["mean"] for s in ("left", "right")], dtype=torch.float32)
        cov = torch.tensor([anatomy[s]["covariance"] for s in ("left", "right")], dtype=torch.float32)
        self.register_buffer("smpl_mean", mean)
        self.register_buffer("smpl_cov", cov)
        self.register_buffer("smpl_chol", torch.linalg.cholesky(cov + 1e-6 * torch.eye(6)))
        self.contact_prior = FactorPrior()
        self._init_physical_observation_likelihood()

    @torch.no_grad()
    def posterior(self, ankle, toe, lengths, sides, text, generator=None):
        """Stage I: observation-conditioned paths, deterministic side geometry."""
        geometry = self.smpl_mean[sides]
        frame, edge_ll = self.compatibility(ankle, toe, geometry, lengths)
        init, edge = contact_prior_for_lengths(self.contact_prior, text, geometry, sides, ankle.shape[1], lengths)
        return geometry, ffbs_sample(init, frame, edge + edge_ll, lengths, 1, generator)[0]

    @torch.no_grad()
    def deployment(self, text, lengths, frames, generator=None):
        """Stage II: no motion observations or observation emissions."""
        batch = len(text)
        sides = torch.arange(2, device=text.device).repeat(batch)
        geometry = self.smpl_mean[sides]
        init, edge = contact_prior_for_lengths(self.contact_prior, text.repeat_interleave(2, 0), geometry, sides, frames, lengths.repeat_interleave(2))
        empty = text.new_zeros((2 * batch, frames, 7))
        paths = ffbs_sample(init, empty, edge, lengths.repeat_interleave(2), 1, generator)[0]
        if paths.shape[-1] < frames:
            paths = torch.cat((paths, paths[..., -1:].expand(-1, frames - paths.shape[-1])), -1)
        return geometry.reshape(batch, 12), paths.reshape(batch, 2, frames)
