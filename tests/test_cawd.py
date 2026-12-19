"""Concise unit tests for Continuously Anchored World Displacement (CAWD)."""

from pathlib import Path
import numpy as np
import pytest
import torch

from utils.cawd import (
    CAWDNormalizer,
    DEFAULT_LAMBDA,
    cawd_to_ric,
    cawd_to_world_joints,
    ric_to_cawd,
)
from utils.motion_process import recover_from_ric


def _fixture(T, dtype=np.float64, seed=42):
    rng = np.random.default_rng(seed + T)
    x = rng.normal(0, 0.25, (T, 67)).astype(dtype)
    x[:, 0] *= 0.5
    x[:, 1:3] *= 0.2
    x[:, 3] += 1.0
    return x


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-4)])
@pytest.mark.parametrize("T", [1, 2, 4, 5, 16, 17, 64, 196])
def test_roundtrip_and_world_parity(dtype, tol, T):
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    x = torch.from_numpy(_fixture(T, np_dtype))
    y = ric_to_cawd(x, lam=DEFAULT_LAMBDA)
    xr = cawd_to_ric(y, lam=DEFAULT_LAMBDA)
    w_cawd = cawd_to_world_joints(y, lam=DEFAULT_LAMBDA)
    w_ref = recover_from_ric(x, 22)
    assert torch.max(torch.abs(x - xr)).item() < tol
    assert torch.max(torch.abs(w_cawd - w_ref)).item() < tol


def test_autograd_gradcheck():
    x = torch.from_numpy(_fixture(12, np.float64, seed=9)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: ric_to_cawd(z, lam=0.10), (x,), eps=1e-6, atol=1e-4)
    y = ric_to_cawd(x.detach(), lam=0.10).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: cawd_to_ric(z, lam=0.10), (y,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda z: cawd_to_world_joints(z, lam=0.10), (y,), eps=1e-6, atol=1e-4)


def test_root_foot_cancellation_all_four_phases():
    x = torch.from_numpy(_fixture(24, np.float64, seed=13))
    y = ric_to_cawd(x, lam=0.10).detach().requires_grad_(True)
    j = 7
    # Current-edge world foot velocity wrt d[t] has exact sensitivity:
    # q[t] = (1-lam)*q[t+1] + d[t] - y[t], so p[t+1] - p[t] = q[t+1] - q[t] + d[t] = lam*q[t+1] + y[t]
    # Therefore d(v_t)/d(d_t) == 0 across ALL four temporal phases (t % 4 in {0, 1, 2, 3})!
    p = cawd_to_world_joints(y, lam=0.10)
    for t in (4, 5, 6, 7):
        v = (p[t + 1, j, 0] - p[t, j, 0]) * 20.0
        g = torch.autograd.grad(v, y, retain_graph=True)[0]
        assert abs(g[t, 1].item()) < 1e-10, f"phase {t%4}: {g[t, 1].item()}"
        assert abs(g[t, 4 + (j - 1) * 3].item() - 20.0) < 1e-10


def test_bounded_error_propagation():
    T = 128
    x = torch.from_numpy(_fixture(T, np.float64, seed=21))
    y = ric_to_cawd(x, lam=0.10)
    yp = y.clone()
    # Isolated perturbation at t=80 decays backward like (1 - lam)**(80 - t)
    yp[80, 4 + 3 * 6] += 0.1
    xr = cawd_to_ric(y, lam=0.10)
    xrp = cawd_to_ric(yp, lam=0.10)
    err = torch.max(torch.abs(xrp - xr), dim=-1).values
    assert err[81:].max().item() < 1e-12
    assert err[0].item() < err[40].item() < err[80].item()


def test_variable_lengths_padding_and_normalizer():
    lengths = torch.tensor([13, 16, 20], dtype=torch.long)
    T_max = 20
    singles = [torch.from_numpy(_fixture(int(L), np.float64, seed=50 + int(L))) for L in lengths]
    padded = torch.full((3, T_max, 67), 999.0, dtype=torch.float64)
    for i, (s, L) in enumerate(zip(singles, lengths.tolist())):
        padded[i, :L] = s

    y_b = ric_to_cawd(padded, lengths=lengths, lam=0.10)
    w_b = cawd_to_world_joints(y_b, lengths=lengths, lam=0.10)
    for i, (s, L) in enumerate(zip(singles, lengths.tolist())):
        y_s = ric_to_cawd(s, lam=0.10)
        w_s = cawd_to_world_joints(y_s, lam=0.10)
        assert torch.max(torch.abs(y_b[i, :L] - y_s)).item() < 1e-12
        assert torch.max(torch.abs(w_b[i, :L] - w_s)).item() < 1e-10
        if L < T_max:
            assert torch.max(torch.abs(y_b[i, L:])).item() == 0.0

    norm = CAWDNormalizer(torch.randn((2, 67)), torch.rand((2, 67)) + 0.1)
    y_f = y_b.float()
    yn = norm.normalize(y_f, lengths=lengths)
    yr = norm.denormalize(yn, lengths=lengths)
    for i, L in enumerate(lengths.tolist()):
        assert torch.max(torch.abs(y_f[i, :L] - yr[i, :L])).item() < 1e-5


def test_real_humanml3d_roundtrip():
    hml_dir = Path("/disk4/jaehoon/HumanML3D/new_joint_vecs")
    if not hml_dir.exists():
        pytest.skip("HumanML3D not available")
    for f in sorted(hml_dir.glob("*.npy"))[:5]:
        x = torch.from_numpy(np.load(f)[:, :67]).to(torch.float64)
        y = ric_to_cawd(x, lam=0.10)
        xr = cawd_to_ric(y, lam=0.10)
        w_c = cawd_to_world_joints(y, lam=0.10)
        w_r = recover_from_ric(x, 22)
        assert torch.max(torch.abs(x - xr)).item() < 1e-10
        assert torch.max(torch.abs(w_c - w_r)).item() < 1e-10
