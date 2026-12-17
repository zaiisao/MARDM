"""Geometry posterior and text-conditioned geometry population distributions."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import GEOMETRY_DIM, FPS, foot_frame


def _sinusoidal_positions(length: int, width: int, device, dtype):
    pos = torch.arange(length, device=device, dtype=dtype)[:, None]
    scale = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype) * (-math.log(10000.0) / width))
    out = torch.zeros(length, width, device=device, dtype=dtype)
    out[:, 0::2] = torch.sin(pos * scale)
    out[:, 1::2] = torch.cos(pos * scale[:out[:, 1::2].shape[-1]])
    return out


def full_covariance_kl(q_mu, q_chol, p_mu, p_chol):
    """KL[N(q_mu,q_chol q_chol'), N(p_mu,p_chol p_chol')] per batch item."""
    d = q_mu.shape[-1]
    whitened = torch.linalg.solve_triangular(p_chol, q_chol, upper=False)
    delta = torch.linalg.solve_triangular(p_chol, (q_mu - p_mu).unsqueeze(-1), upper=False).squeeze(-1)
    trace = whitened.square().sum(dim=(-2, -1))
    logdet_q = 2.0 * torch.log(torch.diagonal(q_chol, dim1=-2, dim2=-1)).sum(-1)
    logdet_p = 2.0 * torch.log(torch.diagonal(p_chol, dim1=-2, dim2=-1)).sum(-1)
    return 0.5 * (trace + delta.square().sum(-1) - d + logdet_p - logdet_q)


def geometry_draw(mu, chol, epsilon):
    """Reparameterized full-covariance geometry draw used by posterior training."""
    return mu + torch.matmul(chol, epsilon.unsqueeze(-1)).squeeze(-1)


def geometry_features(ankle, toe, lengths, feature_mean, feature_sd):
    """Build standardized 15D encoder features and the valid-frame mask."""
    if ankle.ndim != 3 or toe.shape != ankle.shape or ankle.shape[-1] != 3:
        raise ValueError("ankle and toe must have matching [B, F, 3] shapes")
    lengths = torch.as_tensor(lengths, device=ankle.device, dtype=torch.long)
    if lengths.shape != (ankle.shape[0],) or (lengths < 2).any() or (lengths > ankle.shape[1]).any():
        raise ValueError("geometry encoder lengths must be in [2, F]")
    valid = torch.arange(ankle.shape[1], device=ankle.device)[None] < lengths[:, None]
    safe_ankle = torch.where(valid[..., None], ankle, torch.zeros_like(ankle))
    unit_x = torch.zeros_like(safe_ankle)
    unit_x[..., 0] = 1.0
    safe_toe = torch.where(valid[..., None], toe, safe_ankle + unit_x)
    d, n, _, pitch = foot_frame(safe_ankle, safe_toe)
    velocity = (safe_ankle[:, 1:, :][..., [0, 2]] - safe_ankle[:, :-1, :][..., [0, 2]]) * FPS
    velocity = torch.cat((velocity[:, :1], velocity), dim=1)
    features = torch.cat((safe_ankle, safe_toe, d, n, pitch, velocity), dim=-1)
    features = (features - feature_mean) / feature_sd
    return features, valid


class GeometryEncoder(nn.Module):
    """Shared four-layer full-covariance geometry posterior from Eq. (82), Sec. 8.3."""
    def __init__(self, feature_mean, feature_sd, anatomical_mean, anatomical_covariance,
                 hidden=256, heads=8, layers=4, max_frames=196):
        super().__init__()
        self.register_buffer('feature_mean', torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer('feature_sd', torch.as_tensor(feature_sd, dtype=torch.float32).clamp_min(1e-5))
        self.register_buffer('anatomical_mean', torch.as_tensor(anatomical_mean, dtype=torch.float32))
        self.register_buffer('anatomical_chol', torch.linalg.cholesky(
            torch.as_tensor(anatomical_covariance, dtype=torch.float32) +
            1e-6 * torch.eye(6)[None]
        ))
        self.side_embedding = nn.Embedding(2, 2)
        self.input_projection = nn.Linear(17, hidden)
        block = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=1024, batch_first=True,
                                           norm_first=True, activation='gelu', dropout=0.0)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.mean_head = nn.Linear(hidden, GEOMETRY_DIM)
        self.chol_head = nn.Linear(hidden, GEOMETRY_DIM * (GEOMETRY_DIM + 1) // 2)
        self.max_frames = max_frames
        nn.init.zeros_(self.mean_head.weight); nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.chol_head.weight); nn.init.zeros_(self.chol_head.bias)
        row, col = torch.tril_indices(GEOMETRY_DIM, GEOMETRY_DIM)
        diagonal_rows = row[row == col]
        # inverse-softplus(1) makes the initial posterior Cholesky identity.
        triangular_diagonal = diagonal_rows * (diagonal_rows + 3) // 2
        self.chol_head.bias.data[triangular_diagonal] = math.log(math.expm1(1.0 - 1e-4))

    def forward(self, ankle, toe, lengths, sides):
        features, padding_valid = geometry_features(
            ankle, toe, lengths, self.feature_mean, self.feature_sd
        )
        side = self.side_embedding(sides)[:, None].expand(-1, features.shape[1], -1)
        h = self.input_projection(torch.cat((features, side), dim=-1))
        h = h + _sinusoidal_positions(h.shape[1], h.shape[2], h.device, h.dtype)[None]
        padding = ~padding_valid
        h = self.encoder(h, src_key_padding_mask=padding)
        pooled = (h * (~padding)[..., None]).sum(1) / lengths[:, None].clamp_min(1)
        mu = self.mean_head(pooled)
        raw = self.chol_head(pooled)
        row, col = torch.tril_indices(GEOMETRY_DIM, GEOMETRY_DIM, device=h.device)
        diag = row == col
        values = torch.where(diag, F.softplus(raw) + 1e-4, raw)
        chol = h.new_zeros((len(h), GEOMETRY_DIM, GEOMETRY_DIM))
        chol[:, row, col] = values
        mu = self.anatomical_mean[sides] + torch.matmul(self.anatomical_chol[sides], mu.unsqueeze(-1)).squeeze(-1)
        chol = torch.matmul(self.anatomical_chol[sides], chol)
        return mu, chol


class TextGeometryPopulation(nn.Module):
    """Text-conditioned Gaussian geometry population, initialized to anatomical Gaussians."""
    def __init__(self, anatomical_mean, anatomical_covariance, text_dim=512, hidden=256):
        super().__init__()
        mean = torch.as_tensor(anatomical_mean, dtype=torch.float32)
        cov = torch.as_tensor(anatomical_covariance, dtype=torch.float32)
        self.register_buffer('anatomical_mean', mean)
        self.register_buffer('anatomical_chol', torch.linalg.cholesky(cov + 1e-6 * torch.eye(6)))
        self.net = nn.Sequential(nn.Linear(text_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * (6 + 21)))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self._rows, self._cols = torch.tril_indices(6, 6)
        diagonal_rows = self._rows[self._rows == self._cols]
        diagonal_positions = diagonal_rows * (diagonal_rows + 3) // 2
        inverse_softplus_one = math.log(math.expm1(1.0 - 1e-4))
        with torch.no_grad():
            for side in range(2):
                offset = side * 27 + 6
                self.net[-1].bias[offset + diagonal_positions] = inverse_softplus_one

    def forward(self, text, sides):
        raw = self.net(text)
        raw = raw.view(-1, 2, 27)[torch.arange(len(text), device=text.device), sides]
        mu_delta, lower = raw[:, :6], raw[:, 6:]
        mu = self.anatomical_mean[sides] + mu_delta
        r, c = self._rows.to(text.device), self._cols.to(text.device)
        diag = r == c
        # Positive diagonal is structural, as required by Eq. (42); at zero output
        # it gives an identity relative Cholesky and reproduces the anatomical prior.
        vals = torch.where(diag, F.softplus(lower) + 1e-4, lower)
        eye = torch.eye(6, device=text.device, dtype=text.dtype).expand(len(text), -1, -1)
        rel = torch.zeros_like(eye); rel[:, r, c] = vals
        chol = self.anatomical_chol[sides] @ rel
        return mu, chol
