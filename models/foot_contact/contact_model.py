"""Contact inference with fixed SMPL mean geometry."""
import torch
from torch import nn

from .chain import ffbs_sample
from .geometry import load_support_geometry
from .likelihood import ObservationLikelihood
from .prior import ContactPrior, contact_prior_for_lengths


class ContactModel(nn.Module):
    def __init__(self):
        super().__init__()
        anatomy = load_support_geometry()
        self.register_buffer(
            "smpl_mean",
            torch.tensor(
                [anatomy[side]["mean"] for side in ("left", "right")],
                dtype=torch.float32,
            ),
        )
        self.contact_prior = ContactPrior()
        self.observation_likelihood = ObservationLikelihood()

    @torch.no_grad()
    def sample_posterior(self, ankle, toe, lengths, sides, text, generator=None):
        """Sample contact paths conditioned on foot observations."""
        geometry = self.smpl_mean[sides]
        frame, edge_likelihood = self.observation_likelihood.compatibility(
            ankle, toe, geometry, lengths
        )
        initial, edge = contact_prior_for_lengths(
            self.contact_prior, text, geometry, sides, ankle.shape[1], lengths
        )
        paths = ffbs_sample(
            initial, frame, edge + edge_likelihood, lengths, 1, generator
        )[0]
        return geometry, paths

    @torch.no_grad()
    def sample_prior(self, text, lengths, frames, generator=None):
        """Sample contact paths from text and fixed side geometry."""
        batch = len(text)
        sides = torch.arange(2, device=text.device).repeat(batch)
        geometry = self.smpl_mean[sides]
        foot_text = text.repeat_interleave(2, 0)
        foot_lengths = lengths.repeat_interleave(2)
        initial, edge = contact_prior_for_lengths(
            self.contact_prior,
            foot_text,
            geometry,
            sides,
            frames,
            foot_lengths,
        )
        frame = text.new_zeros((2 * batch, frames, 7))
        paths = ffbs_sample(initial, frame, edge, foot_lengths, 1, generator)[0]
        return geometry.reshape(batch, 12), paths.reshape(batch, 2, frames)