"""Comprehensive verification suite for Blockwise World Displacement Representation (BWDR)."""

from pathlib import Path
import numpy as np
import pytest
import torch

from utils.bwdr import (
    BWDRNormalizer,
    bwdr_to_ric,
    bwdr_to_world_joints,
    ric_to_bwdr,
)
from utils.motion_process import recover_from_ric


def _np_rotate(x, a):
    c = np.cos(2 * a)
    s = np.sin(2 * a)
    y = x.copy()
    y[..., 0] = c * x[..., 0] - s * x[..., 2]
    y[..., 2] = s * x[..., 0] + c * x[..., 2]
    return y


def _np_xform(x):
    aa = np.concatenate([np.zeros_like(x[:1, 0]), np.cumsum(x[:, 0])])
    local = x[:, 4:].reshape(-1, 21, 3)
    d3 = np.zeros((len(x), 3), dtype=x.dtype)
    d3[:, ::2] = x[:, 1:3]
    d = _np_rotate(d3, aa[1:])
    q = _np_rotate(local, aa[:-1, None])
    return aa, d, q


def _np_encode_candidate(x, block=4):
    aa, d, q = _np_xform(x)
    y = x.copy()
    y[:, 1:3] = d[:, ::2]
    for i in range(0, len(x), block):
        b = min(block, len(x) - i)
        sl = slice(i, i + b)
        z = q[sl]
        dd = d[i : i + b - 1]
        hw = x[sl, 3]
        out = np.empty_like(z)
        out[0] = z.sum(0) / np.sqrt(b)
        out[1:] = np.diff(z, axis=0) + dd[:, None]
        y[i, 3] = hw.sum() / np.sqrt(b)
        y[i + 1 : i + b, 3] = np.diff(hw)
        y[sl, 4:] = out.reshape(b, -1)
    out_aligned = y.copy()
    for i in range(0, len(y), block):
        out_aligned[i : i + block, 3:] = np.roll(y[i : i + block, 3:], -1, axis=0)
    return out_aligned


def _fixture(T, dtype=np.float64, seed=42):
    rng = np.random.default_rng(seed + T)
    x = rng.normal(0, 0.25, (T, 67)).astype(dtype)
    x[:, 0] *= 0.5
    x[:, 1:3] *= 0.2
    x[:, 3] += 1.0
    return x


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-10), (torch.float32, 1e-4)])
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 16, 17, 96, 196])
@pytest.mark.parametrize("block_size", [1, 2, 3, 4, 8])
def test_roundtrip_and_recover_from_ric_parity(dtype, tol, T, block_size):
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    x_np = _fixture(T, np_dtype)
    x = torch.from_numpy(x_np)

    y = ric_to_bwdr(x, block_size=block_size)
    x_rec = bwdr_to_ric(y, block_size=block_size)
    w_bwdr = bwdr_to_world_joints(y, block_size=block_size)
    w_ref = recover_from_ric(x, 22)

    assert torch.max(torch.abs(x - x_rec)).item() < tol
    assert torch.max(torch.abs(w_ref - w_bwdr)).item() < tol
    assert torch.max(torch.abs(recover_from_ric(x_rec, 22) - w_bwdr)).item() < tol

    if block_size == 4:
        y_np = _np_encode_candidate(x_np, block=4)
        assert np.max(np.abs(y.numpy() - y_np)) < tol


def test_autograd_gradcheck():
    x = torch.from_numpy(_fixture(12, np.float64, seed=7)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: ric_to_bwdr(z, block_size=4), (x,), eps=1e-6, atol=1e-4)
    y = ric_to_bwdr(x.detach(), block_size=4).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda z: bwdr_to_ric(z, block_size=4), (y,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda z: bwdr_to_world_joints(z, block_size=4), (y,), eps=1e-6, atol=1e-4)


def test_rotating_planted_feet_and_block_isolation():
    T = 196
    x_np = _fixture(T, np.float64, seed=99)
    x_np[:, 0] = 0.035
    x_np[:, 1:3] = [0.035, 0.02]
    aa, d, q = _np_xform(x_np)
    root = np.cumsum(np.r_[np.zeros((1, 3)), d[:-1]], axis=0)
    for j, foot in zip([6, 7, 9, 10], [[0.2, 0.02, 0.1], [-0.2, 0.02, 0.1], [0.2, 0.02, 0.25], [-0.2, 0.02, 0.25]]):
        target = np.broadcast_to(foot, (T, 3)).copy()
        target[:, 0] += (np.maximum(0, np.arange(T) - T // 2) if j in [6, 9] else np.minimum(np.arange(T), T // 2)) * 0.015
        q[:, j] = target - root
    x_np[:, 4:] = _np_rotate(q, -aa[:-1, None]).reshape(T, -1)

    x = torch.from_numpy(x_np)
    y = ric_to_bwdr(x)
    xr = bwdr_to_ric(y)
    p = bwdr_to_world_joints(y)
    ref = recover_from_ric(x, 22)
    assert torch.max(torch.abs(p - ref)).item() < 1e-10
    assert torch.max(torch.abs(xr - x)).item() < 1e-10

    planted = max(
        torch.linalg.norm(torch.diff(p[: T // 2, [7, 10]], dim=0), dim=-1).max().item(),
        torch.linalg.norm(torch.diff(p[T // 2 :, [8, 11]], dim=0), dim=-1).max().item(),
    )
    assert planted < 1e-10

    # Block isolation: perturbation in block 2 (t=9) does not propagate non-root diffs into block 3+ (t>=12)
    for ch in [0, 1, 3, 4, 10]:
        yp = y.clone()
        yp[9, ch] += 0.01
        pp = bwdr_to_world_joints(yp)
        e = pp - p
        assert torch.max(torch.abs(torch.diff(e, dim=0)[12:])).item() < 1e-10
        if ch != 1:
            assert torch.max(torch.abs(e[12:])).item() < 1e-10
        else:
            assert torch.max(torch.abs(e[12:, :, 0] - 0.01)).item() < 1e-10

    # Terminal root channels preserve round-trip without altering world joints
    yp = y.clone()
    yp[-1, :3] += 0.01
    xp = bwdr_to_ric(yp)
    pp = bwdr_to_world_joints(yp)
    assert torch.max(torch.abs(pp - p)).item() < 1e-10
    assert torch.max(torch.abs(ric_to_bwdr(xp) - yp)).item() < 1e-10


def test_interior_vs_boundary_velocity_derivatives():
    x = torch.from_numpy(_fixture(24, np.float64, seed=11))
    y = ric_to_bwdr(x).detach().requires_grad_(True)
    j = 7

    # Interior edge t=5 (within block 4..7): zero derivative wrt y[5, 1], 20.0 wrt y[5, 4+(j-1)*3]
    p = bwdr_to_world_joints(y)
    vel_int = (p[6, j, 0] - p[5, j, 0]) * 20.0
    grad_int = torch.autograd.grad(vel_int, y, retain_graph=True)[0]
    assert abs(grad_int[5, 1].item()) < 1e-10
    assert abs(grad_int[5, 4 + (j - 1) * 3].item() - 20.0) < 1e-10

    # Boundary edge t=7 (between block 4..7 and 8..11): derivative wrt y[7, 1] is 20.0
    vel_bnd = (p[8, j, 0] - p[7, j, 0]) * 20.0
    grad_bnd = torch.autograd.grad(vel_bnd, y)[0]
    assert abs(grad_bnd[7, 1].item() - 20.0) < 1e-10


def test_valid_lengths_padding_and_batch_companion_invariance():
    lengths = torch.tensor([16, 17, 25], dtype=torch.long)
    T_max = 28
    singles = [torch.from_numpy(_fixture(int(L), np.float64, seed=100 + int(L))) for L in lengths]
    padded = torch.zeros((3, T_max, 67), dtype=torch.float64)
    for i, (s, L) in enumerate(zip(singles, lengths.tolist())):
        padded[i, :L] = s
        # Fill garbage in padded tail to ensure zero bleeding
        padded[i, L:] = 999.0

    y_batch = ric_to_bwdr(padded, lengths=lengths)
    x_rec_batch = bwdr_to_ric(y_batch, lengths=lengths)
    w_batch = bwdr_to_world_joints(y_batch, lengths=lengths)

    for i, (s, L) in enumerate(zip(singles, lengths.tolist())):
        y_single = ric_to_bwdr(s)
        w_single = bwdr_to_world_joints(y_single)
        assert torch.max(torch.abs(y_batch[i, :L] - y_single)).item() < 1e-12
        assert torch.max(torch.abs(x_rec_batch[i, :L] - s)).item() < 1e-10
        assert torch.max(torch.abs(w_batch[i, :L] - w_single)).item() < 1e-10
        assert torch.max(torch.abs(y_batch[i, L:])).item() == 0.0
        assert torch.max(torch.abs(x_rec_batch[i, L:])).item() == 0.0


def test_normalizer_phase_specific_roundtrip():
    mean = torch.randn((2, 67), dtype=torch.float32)
    std = torch.rand((2, 67), dtype=torch.float32) + 0.1
    norm = BWDRNormalizer(mean, std, block_size=4, phase_specific=True)
    y = torch.randn((3, 20, 67), dtype=torch.float32)
    lengths = torch.tensor([12, 17, 20], dtype=torch.long)
    yn = norm.normalize(y, lengths=lengths)
    yr = norm.denormalize(yn, lengths=lengths)
    for i, L in enumerate(lengths.tolist()):
        assert torch.max(torch.abs(y[i, :L] - yr[i, :L])).item() < 1e-5
        if L < y.shape[1]:
            assert torch.max(torch.abs(yn[i, L:])).item() == 0.0


def test_real_humanml3d_roundtrip():
    hml_dir = Path("/disk4/jaehoon/HumanML3D/new_joint_vecs")
    if not hml_dir.exists():
        pytest.skip("HumanML3D directory not available")
    files = sorted(hml_dir.glob("*.npy"))[:5]
    assert len(files) > 0
    for f in files:
        x = torch.from_numpy(np.load(f)[:, :67]).to(torch.float64)
        y = ric_to_bwdr(x)
        xr = bwdr_to_ric(y)
        w_bwdr = bwdr_to_world_joints(y)
        w_ref = recover_from_ric(x, 22)
        assert torch.max(torch.abs(x - xr)).item() < 1e-10
        assert torch.max(torch.abs(w_bwdr - w_ref)).item() < 1e-10
