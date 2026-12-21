"""Checkpoint loading and inference helpers for the contact posterior."""
import hashlib
from pathlib import Path

import torch

from .lengths import contact_prior_for_lengths
from .chain import chain_marginals, exact_edge_marginals, ffbs_sample
from .geometry import load_support_geometry
from .posterior import ManuscriptContactPosterior
from .prior import ContactMarkovPrior


FOOT_JOINTS = {"left": (7, 10), "right": (8, 11)}
SIDE_NAMES = tuple(FOOT_JOINTS)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_posterior(checkpoint, device="cpu", expected_sha256=None):
    """Reconstruct and strictly load a posterior checkpoint from an explicit path."""
    checkpoint = Path(checkpoint)
    actual_sha = sha256_file(checkpoint)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"checkpoint SHA-256 mismatch: {actual_sha}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("state_dict", saved)
    anatomy = load_support_geometry()
    anatomical_mean = torch.tensor([anatomy[side]["mean"] for side in SIDE_NAMES])
    anatomical_covariance = torch.tensor([anatomy[side]["covariance"] for side in SIDE_NAMES])
    model = ManuscriptContactPosterior(
        state["geometry_encoder.feature_mean"],
        state["geometry_encoder.feature_sd"],
        anatomical_mean,
        anatomical_covariance,
    )
    model.load_state_dict(state, strict=True)
    model.to(torch.device(device)).eval().requires_grad_(False)
    return model, saved, actual_sha


def load_deployment_prior(checkpoint, device="cpu", expected_sha256=None):
    """Load an Eq. (129) deployment prior, separately from the posterior's internal prior."""
    checkpoint = Path(checkpoint)
    actual_sha = sha256_file(checkpoint)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"deployment-prior SHA-256 mismatch: {actual_sha}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("prior", saved.get("state_dict", saved))
    prior = ContactMarkovPrior()
    prior.load_state_dict(state, strict=True)
    prior.to(torch.device(device)).eval().requires_grad_(False)
    return prior, saved, actual_sha


def recover_world_joints(normalized_motion, lengths, mean, std):
    """Denormalize [B,T,67] HumanML3D RIC motion once and recover padded world joints."""
    if normalized_motion.ndim != 3 or normalized_motion.shape[-1] != 67:
        raise ValueError("expected normalized HumanML3D motion with shape [B,T,67]")
    batch, frames, _ = normalized_motion.shape
    lengths = torch.as_tensor(lengths, device=normalized_motion.device, dtype=torch.long)
    if lengths.shape != (batch,) or (lengths < 2).any() or (lengths > frames).any():
        raise ValueError("motion lengths must be in [2,T]")
    mean = torch.as_tensor(mean, device=normalized_motion.device, dtype=normalized_motion.dtype)
    std = torch.as_tensor(std, device=normalized_motion.device, dtype=normalized_motion.dtype)
    from utils.motion_process import recover_from_ric

    physical_motion = normalized_motion * std[None, None, :] + mean[None, None, :]
    joints = recover_from_ric(physical_motion, 22)
    for batch_index in range(batch):
        length = int(lengths[batch_index])
        if length < frames:
            joints[batch_index, length:] = joints[batch_index, length - 1:length]
    return joints


def feet_from_world_joints(joints):
    """Return ankle/toe tensors [B,2,T,3] and side IDs in left/right order."""
    ankles = torch.stack([joints[:, :, FOOT_JOINTS[side][0]] for side in SIDE_NAMES], dim=1)
    toes = torch.stack([joints[:, :, FOOT_JOINTS[side][1]] for side in SIDE_NAMES], dim=1)
    sides = torch.arange(2, device=joints.device).repeat(joints.shape[0])
    return ankles, toes, sides


@torch.no_grad()
def sample_posterior_geometry_and_states(model, ankle, toe, lengths, sides, text,
                                         generator=None):
    """Sample geometry and a matching contact path from the observed-motion posterior."""
    q_mu, q_chol = model.geometry_encoder(ankle, toe, lengths, sides)
    noise = torch.randn(q_mu.shape, device=q_mu.device, dtype=q_mu.dtype, generator=generator)
    geometry = q_mu + torch.matmul(q_chol, noise.unsqueeze(-1)).squeeze(-1)
    frame, edge_ll = model.compatibility(ankle, toe, geometry, lengths)
    init, edge = contact_prior_for_lengths(model.contact_prior, text, geometry, sides, ankle.shape[1], lengths)
    paths = ffbs_sample(init, frame, edge + edge_ll, lengths, 1, generator=generator)[0]
    return geometry, paths


@torch.no_grad()
def posterior_contact_probabilities(model, ankle, toe, lengths, sides, text,
                                    geometry_samples=16, generator=None):
    """Average exact contact-state marginals over posterior geometry samples."""
    q_mu, q_chol = model.geometry_encoder(ankle, toe, lengths, sides)
    noise = torch.randn((geometry_samples, *q_mu.shape), device=q_mu.device,
                        dtype=q_mu.dtype, generator=generator)
    geometry = q_mu[None] + torch.einsum("bij,nbj->nbi", q_chol, noise)
    total = ankle.new_zeros((len(ankle), ankle.shape[1], 7))
    for sample in range(geometry_samples):
        frame, edge_ll = model.compatibility(ankle, toe, geometry[sample], lengths)
        init, edge = contact_prior_for_lengths(model.contact_prior, text, geometry[sample], sides, ankle.shape[1], lengths)
        marginals, _ = chain_marginals(init, frame, edge + edge_ll, lengths)
        total += marginals / geometry_samples
    return total


@torch.no_grad()
def sample_text_geometry_and_states(model, deployment_prior, text, lengths, frames, generator=None):
    """Sample anatomical-population geometry and plans from a separately distilled prior.

    ``deployment_prior`` is a separately loaded ``ContactMarkovPrior`` checkpoint. The
    posterior's own text/geometry prior remains reserved for posterior inference.
    """
    batch = len(text)
    sides = torch.arange(2, device=text.device).repeat(batch)
    foot_text = text.repeat_interleave(2, dim=0)
    mean, chol = model.geometry_population(foot_text, sides)
    noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
    geometry = mean + torch.matmul(chol, noise.unsqueeze(-1)).squeeze(-1)
    geometry = geometry.reshape(batch, 12)
    lengths = torch.as_tensor(lengths, device=text.device, dtype=torch.long)
    flat_geometry = geometry.reshape(batch * 2, 6)
    flat_lengths = lengths[:, None].expand(-1, 2).reshape(-1)
    flat_text = text.repeat_interleave(2, dim=0)
    sides = torch.arange(2, device=text.device).repeat(batch)
    init, edge = contact_prior_for_lengths(deployment_prior, flat_text, flat_geometry, sides, frames, flat_lengths)
    frame = text.new_zeros((batch * 2, frames, 7))
    paths = ffbs_sample(init, frame, edge, flat_lengths, 1, generator=generator)[0]
    paths = paths.reshape(batch, 2, frames)
    if paths.shape[-1] < frames:
        paths = torch.cat((paths, paths[..., -1:].expand(-1, -1, frames - paths.shape[-1])), dim=-1)
    return geometry, paths


class TextContactPlanSampler:
    """Adapt the text-only P3 population/prior sampler to ``MARDM.generate``."""

    def __init__(self, posterior, deployment_prior, generator=None):
        self.posterior = posterior
        self.deployment_prior = deployment_prior
        self.generator = generator

    @torch.no_grad()
    def __call__(self, text_embedding, latent_lengths, padded_frames):
        frame_lengths = torch.as_tensor(
            latent_lengths, device=text_embedding.device, dtype=torch.long
        ) * 4
        return sample_text_geometry_and_states(
            self.posterior, self.deployment_prior, text_embedding,
            frame_lengths, padded_frames, generator=self.generator,
        )


@torch.no_grad()
def posterior_contact_marginals(model, ankle, toe, geometry, lengths, text, sides):
    """Compute exact state and transition marginals for fixed geometry."""
    frame, edge_ll = model.compatibility(ankle, toe, geometry, lengths)
    init, edge = contact_prior_for_lengths(model.contact_prior, text, geometry, sides, ankle.shape[1], lengths)
    return exact_edge_marginals(init, frame, edge + edge_ll, lengths)
