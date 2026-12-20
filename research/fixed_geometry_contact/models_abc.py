"""Fixed-Geometry Standalone Contact Model configurations (A, B, C).

Reuses canonical models/foot_contact/ components verbatim:
  - Config A ('A_learned'): Exact ManuscriptContactPosterior (learned text-conditioned
    geometry prior p_eta(g|m), learned posterior q_phi(g|f(x0)), MC draws=4, KL(q||p_eta)).
  - Config B ('B_fixed_smpl_prior'): Fixed SMPL Gaussian prior N(mu_SMPL, Sigma_SMPL),
    trainable posterior q_phi(g|f(x0)), MC draws=4, KL(q||p_SMPL).
  - Config C ('C_det_smpl_mean'): Deterministic SMPL mean geometry g = g_bar_SMPL
    (separate left/right means). Bypasses/removes geometry prior, geometry posterior,
    geometry sampling, geometry KL, and MC integration.
"""

import torch
from torch import nn

from models.foot_contact.chain import chain_log_partition_forward, path_log_prob as score_path
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.geometry_distributions import (
    GeometryEncoder,
    TextGeometryPopulation,
    full_covariance_kl,
    geometry_draw,
)
from models.foot_contact.likelihood import PhysicalObservationLikelihoodMixin
from models.foot_contact.prior import ContactMarkovPrior


def load_smpl_buffers(device="cpu"):
    anatomy = load_support_geometry()
    sides = ("left", "right")
    mean = torch.tensor([anatomy[s]["mean"] for s in sides], dtype=torch.float32, device=device)
    cov = torch.tensor([anatomy[s]["covariance"] for s in sides], dtype=torch.float32, device=device)
    chol = torch.linalg.cholesky(cov + 1e-6 * torch.eye(6, device=device))
    return mean, cov, chol, anatomy


class ContactModelABC(nn.Module, PhysicalObservationLikelihoodMixin):
    def __init__(self, mode: str, feature_mean, feature_sd, anatomical_mean, anatomical_covariance,
                 text_dim: int = 512):
        super().__init__()
        if mode not in ("A_learned", "B_fixed_smpl_prior", "C_det_smpl_mean"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.register_buffer("smpl_mean", anatomical_mean.float().clone())
        self.register_buffer("smpl_cov", anatomical_covariance.float().clone())
        self.register_buffer("smpl_chol", torch.linalg.cholesky(
            anatomical_covariance.float() + 1e-6 * torch.eye(6, device=anatomical_covariance.device)
        ))

        if mode in ("A_learned", "B_fixed_smpl_prior"):
            self.geometry_encoder = GeometryEncoder(
                feature_mean, feature_sd, anatomical_mean, anatomical_covariance
            )
        else:
            self.geometry_encoder = None

        if mode == "A_learned":
            self.geometry_population = TextGeometryPopulation(
                anatomical_mean, anatomical_covariance, text_dim
            )
        else:
            self.geometry_population = None

        self.contact_prior = ContactMarkovPrior(text_dim)
        self._init_physical_observation_likelihood()

    def fixed_geometry_for_sides(self, sides: torch.Tensor) -> torch.Tensor:
        return self.smpl_mean[sides]

    def posterior_terms(self, ankle, toe, lengths, sides, text, weak_path=None,
                        geometry_draws: int = 4, omega_weak: float = 0.0, generator=None):
        """Return (total_loss, diagnostics_dict) for configs A, B, and C."""
        B, T = ankle.shape[:2]
        if self.mode == "C_det_smpl_mean":
            g = self.fixed_geometry_for_sides(sides)  # [B, 6]
            frame, edge_ll = self.compatibility(ankle, toe, g, lengths)
            init, edge = self.contact_prior(text, g, sides, T)
            logz = chain_log_partition_forward(init, frame, edge + edge_ll, lengths)
            neg_logz = -logz
            kl = torch.zeros_like(neg_logz)
            weak_nll = torch.zeros_like(neg_logz)
            if weak_path is not None and omega_weak > 0.0:
                ps = score_path(init, edge, frame, edge_ll, weak_path, lengths)
                weak_nll = -(ps - logz)
            loss_per_foot = neg_logz + float(omega_weak) * weak_nll
            return loss_per_foot.mean(), {
                "neg_logz": neg_logz,
                "geometry_kl": kl,
                "weak_nll": weak_nll,
                "geometry": g.unsqueeze(0),
                "init_log_p": init,
                "edge_log_p": edge,
                "frame_ll": frame,
                "edge_ll": edge_ll,
            }

        # Configs A and B
        q_mu, q_chol = self.geometry_encoder(ankle, toe, lengths, sides)
        if self.mode == "A_learned":
            p_mu, p_chol = self.geometry_population(text, sides)
        else:
            # Fixed SMPL anatomical Gaussian prior (never updated)
            p_mu = self.smpl_mean[sides]
            p_chol = self.smpl_chol[sides]

        noise = torch.randn(geometry_draws, B, 6, device=ankle.device, dtype=ankle.dtype, generator=generator)
        geometry = geometry_draw(q_mu[None], q_chol[None], noise)
        kl = full_covariance_kl(q_mu, q_chol, p_mu, p_chol)

        logz_l, weak_l = [], []
        last_init = last_edge = last_frame = last_ell = None
        for n in range(geometry_draws):
            frame, edge_ll = self.compatibility(ankle, toe, geometry[n], lengths)
            init, edge = self.contact_prior(text, geometry[n], sides, T)
            z = chain_log_partition_forward(init, frame, edge + edge_ll, lengths)
            logz_l.append(z)
            if weak_path is not None and omega_weak > 0.0:
                ps = score_path(init, edge, frame, edge_ll, weak_path, lengths)
                weak_l.append(-(ps - z))
            last_init, last_edge, last_frame, last_ell = init, edge, frame, edge_ll

        neg_logz = -torch.stack(logz_l).mean(0)
        weak_nll = torch.stack(weak_l).mean(0) if weak_l else torch.zeros_like(neg_logz)
        loss_per_foot = neg_logz + kl + float(omega_weak) * weak_nll
        return loss_per_foot.mean(), {
            "neg_logz": neg_logz,
            "geometry_kl": kl,
            "weak_nll": weak_nll,
            "geometry": geometry,
            "q_mu": q_mu,
            "p_mu": p_mu,
            "init_log_p": last_init,
            "edge_log_p": last_edge,
            "frame_ll": last_frame,
            "edge_ll": last_ell,
        }
