"""Integrated manuscript contact posterior and weak-state initialization."""
import torch
from torch import nn

from .geometry import FPS, GEOMETRY_DIM, support_point_positions
from .geometry_distributions import (
    GeometryEncoder,
    TextGeometryPopulation,
    full_covariance_kl,
    geometry_draw,
)
from .likelihood import PhysicalObservationLikelihoodMixin
from .prior import ContactMarkovPrior
from .lengths import contact_prior_for_lengths
from .chain import chain_log_partition_forward, path_log_prob as score_path


class ManuscriptContactPosterior(nn.Module, PhysicalObservationLikelihoodMixin):
    """Fixed-floor normalized compatibility chain with Eq. (44)-(50) tolerances."""
    def __init__(self, feature_mean, feature_sd, anatomical_mean, anatomical_covariance, text_dim=512,
                 encoder_kwargs=None, population_kwargs=None, prior_kwargs=None):
        super().__init__()
        self.geometry_encoder = GeometryEncoder(
            feature_mean, feature_sd, anatomical_mean, anatomical_covariance,
            **(encoder_kwargs or {})
        )
        self.geometry_population = TextGeometryPopulation(
            anatomical_mean, anatomical_covariance, text_dim, **(population_kwargs or {})
        )
        self.contact_prior = ContactMarkovPrior(text_dim, **(prior_kwargs or {}))
        self._init_physical_observation_likelihood()

    def path_log_prob(self, init, edge, frame, edge_ll, path, lengths):
        return score_path(init, edge, frame, edge_ll, path, lengths)

    def posterior_terms(self, ankle, toe, lengths, sides, text, weak_path, geometry_draws=4,
                        omega_weak=10.0, generator=None, geometry_noise=None):
        q_mu, q_chol = self.geometry_encoder(ankle, toe, lengths, sides)
        p_mu, p_chol = self.geometry_population(text, sides)
        if geometry_noise is None:
            noise = torch.randn(geometry_draws, len(lengths), 6, device=ankle.device,
                                dtype=ankle.dtype, generator=generator)
        else:
            noise = torch.as_tensor(geometry_noise, device=ankle.device, dtype=ankle.dtype)
            if noise.shape == (len(lengths), 6):
                noise = noise.unsqueeze(0)
            if noise.ndim != 3 or noise.shape[1:] != (len(lengths), 6):
                raise ValueError("geometry_noise must have shape [draws, H, 6] or [H, 6]")
            geometry_draws = noise.shape[0]
        geometry = geometry_draw(q_mu[None], q_chol[None], noise)
        kl = full_covariance_kl(q_mu, q_chol, p_mu, p_chol)
        logz, weak_logq = [], []
        for n in range(geometry_draws):
            frame, edge_ll = self.compatibility(ankle, toe, geometry[n], lengths)
            init, edge = contact_prior_for_lengths(self.contact_prior, text, geometry[n], sides, ankle.shape[1], lengths)
            z = chain_log_partition_forward(init, frame, edge + edge_ll, lengths)
            path_score = self.path_log_prob(init, edge, frame, edge_ll, weak_path, lengths)
            logz.append(z); weak_logq.append(path_score - z)
        logz = torch.stack(logz).mean(0)
        weak_logq = torch.stack(weak_logq).mean(0)
        neg_logz = -logz
        weak_nll = -weak_logq
        weighted_weak_nll = float(omega_weak) * weak_nll
        loss_terms = neg_logz + kl + weighted_weak_nll
        return loss_terms.mean(), {'neg_logz': neg_logz, 'geometry_kl': kl,
                             'weak_nll': weak_nll, 'weighted_weak_nll': weighted_weak_nll,
                             'loss_per_foot': loss_terms, 'omega_weak': float(omega_weak),
                             'q_mu': q_mu, 'q_chol': q_chol,
                             'p_mu': p_mu, 'p_chol': p_chol, 'geometry': geometry}


def weak_contact_states(ankle, toe, lengths, geometry_mean, h_threshold=.025, v_threshold=.12):
    """Sec. 8.3 heuristic states, using prior-mean geometry; never ground-truth labels."""
    with torch.no_grad():
        points = support_point_positions(ankle, toe, geometry_mean)
        b, t = ankle.shape[:2]
        heights = points[..., 1]
        vel = torch.zeros_like(points[..., [0, 2]])
        if t > 1:
            vel[:, 1:] = (points[:, 1:] - points[:, :-1])[..., [0, 2]] * FPS
            vel[:, 0] = vel[:, 1]
        speed = torch.linalg.vector_norm(vel, dim=-1)
        # both heel and ball within the floor band => flat; otherwise ball => forefoot;
        # otherwise toe tip => toe-tip; else airborne.
        heel = heights[..., 0].abs() < h_threshold
        ball = heights[..., 1].abs() < h_threshold
        tip = heights[..., 2].abs() < h_threshold
        region = torch.zeros((b, t), dtype=torch.long, device=ankle.device)
        region = torch.where(tip, torch.full_like(region, 5), region)
        region = torch.where(ball, torch.full_like(region, 3), region)
        region = torch.where(heel & ball, torch.full_like(region, 1), region)
        # use mean speed over the landmarks that define each region
        mean_speed = torch.where(region == 1, (speed[..., 0] + speed[..., 1]) / 2,
                      torch.where(region == 3, speed[..., 1], speed[..., 2]))
        stick = mean_speed < v_threshold
        states = torch.where(region == 1, torch.where(stick, 1, 2),
                 torch.where(region == 3, torch.where(stick, 3, 4),
                 torch.where(region == 5, torch.where(stick, 5, 6), 0)))
        valid = torch.arange(t, device=ankle.device)[None] < lengths[:, None]
        states = torch.where(valid, states, torch.zeros_like(states))
        return states
