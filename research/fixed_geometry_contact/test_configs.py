"""Configuration-specific unit tests for fixed-geometry contact campaign (A, B, C)."""

import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.fixed_geometry_contact.models_abc import ContactModelABC, load_smpl_buffers


def _dummy_inputs(B=2, T=24):
    ankle = torch.zeros(B, T, 3)
    ankle[:, :, 1] = 0.08
    toe = ankle.clone()
    toe[:, :, 2] += 0.14
    toe[:, :, 1] = 0.02
    lengths = torch.tensor([T, T - 4], dtype=torch.long)
    sides = torch.tensor([0, 1], dtype=torch.long)
    text = torch.randn(B, 512)
    return ankle, toe, lengths, sides, text


def test_config_b_fixed_anatomical_prior():
    mean, cov, _, _ = load_smpl_buffers()
    m = ContactModelABC("B_fixed_smpl_prior", torch.zeros(15), torch.ones(15), mean, cov)
    assert m.geometry_population is None
    assert m.geometry_encoder is not None
    p_before = m.smpl_mean.clone()
    c_before = m.smpl_chol.clone()
    loss, diag = m.posterior_terms(*_dummy_inputs(), geometry_draws=2)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.equal(m.smpl_mean, p_before)
    assert torch.equal(m.smpl_chol, c_before)
    assert m.raw_stick_sd.grad is not None and torch.isfinite(m.raw_stick_sd.grad)
    assert diag["geometry_kl"].mean().item() >= 0.0


def test_config_c_deterministic_smpl_mean():
    mean, cov, _, _ = load_smpl_buffers()
    m = ContactModelABC("C_det_smpl_mean", torch.zeros(15), torch.ones(15), mean, cov)
    assert m.geometry_population is None
    assert m.geometry_encoder is None
    param_names = [n for n, _ in m.named_parameters()]
    assert not any("geometry_encoder" in n or "geometry_population" in n for n in param_names)
    ankle, toe, lengths, sides, text = _dummy_inputs()
    loss, diag = m.posterior_terms(ankle, toe, lengths, sides, text)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.all(diag["geometry_kl"] == 0.0)
    assert torch.allclose(diag["geometry"][0], mean[sides])
    assert m.raw_stick_sd.grad is not None and torch.isfinite(m.raw_stick_sd.grad)
    assert any(p.grad is not None and p.grad.norm().item() > 0 for p in m.contact_prior.parameters())


def test_config_a_learned_control():
    mean, cov, _, _ = load_smpl_buffers()
    m = ContactModelABC("A_learned", torch.zeros(15), torch.ones(15), mean, cov)
    assert m.geometry_population is not None
    assert m.geometry_encoder is not None
    loss, diag = m.posterior_terms(*_dummy_inputs(), geometry_draws=2)
    loss.backward()
    assert torch.isfinite(loss)
    assert m.raw_stick_sd.grad is not None
    assert any(p.grad is not None for p in m.geometry_population.parameters())
