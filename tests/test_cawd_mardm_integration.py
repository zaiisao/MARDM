"""Concise integration tests for CAWD-MARDM adapters, checkpoint parity, and physical likelihood grads."""

from pathlib import Path
import numpy as np
import pytest
import torch

from models.AE import AE_models
from models.MARDM import MARDM_models
from utils.cawd_adapter import CAWDAdapter
from utils.motion_process import recover_from_ric

ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = ROOT / "research" / "cawd_ae" / "results" / "cawd_stats.npz"
CAWD_AE_CKPT = Path("/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt")


def test_adapter_roundtrip_variable_lengths_and_padding():
    if not STATS_PATH.exists():
        pytest.skip("CAWD stats not available")
    adapter = CAWDAdapter(STATS_PATH, lam=0.10)
    rng = np.random.default_rng(7)
    lengths = torch.tensor([64, 65, 67], dtype=torch.long)
    T_max = 68
    ric = torch.zeros((3, T_max, 67), dtype=torch.float32)
    for i, L in enumerate(lengths.tolist()):
        x = rng.normal(0, 0.2, (L, 67)).astype(np.float32)
        x[:, 0] *= 0.3
        x[:, 1:3] *= 0.2
        x[:, 3] += 1.0
        ric[i, :L] = torch.from_numpy(x)
        if L < T_max:
            ric[i, L:] = 999.0  # garbage in padded frames

    cawd_n = adapter.encode_ric_to_cawd_norm(ric, lengths=lengths)
    ric_r = adapter.decode_cawd_norm_to_ric(cawd_n, lengths=lengths)
    w_cawd = adapter.decode_cawd_norm_to_world_joints(cawd_n, lengths=lengths)

    for i, L in enumerate(lengths.tolist()):
        w_ref = recover_from_ric(ric[i, :L], 22)
        assert torch.max(torch.abs(ric_r[i, :L] - ric[i, :L])).item() < 1e-4
        assert torch.max(torch.abs(w_cawd[i, :L] - w_ref)).item() < 1e-4
        if L < T_max:
            assert torch.max(torch.abs(cawd_n[i, L:])).item() == 0.0
            assert torch.max(torch.abs(ric_r[i, L:])).item() == 0.0


def test_cawd_ae_checkpoint_and_physical_likelihood_grad_flow():
    if not STATS_PATH.exists() or not CAWD_AE_CKPT.exists():
        pytest.skip("CAWD AE checkpoint or stats not available")
    adapter = CAWDAdapter(STATS_PATH, lam=0.10)
    ae = AE_models["AE_Model"](input_width=67).eval()
    blob = torch.load(CAWD_AE_CKPT, map_location="cpu", weights_only=False)
    ae.load_state_dict(blob["ae"], strict=True)
    for p in ae.parameters():
        p.requires_grad_(False)

    # Physical likelihood proxy gradient flow: NLL(foot_vel, foot_height) -> world -> CAWD inv -> AE dec -> latent
    z = torch.randn((2, 512, 16), requires_grad=True)
    lens = torch.tensor([16, 12], dtype=torch.long)
    world, _ = adapter.decode_latents_to_world_joints(ae, z, lens)
    feet = [7, 8, 10, 11]
    foot_vel = (world[:, 1:, feet][..., [0, 2]] - world[:, :-1, feet][..., [0, 2]]) * 20.0
    foot_h = world[:, :, feet, 1]
    phys_nll = (foot_vel.square().mean() + foot_h.square().mean())
    phys_nll.backward()

    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    assert z.grad[0, :, :16].abs().sum().item() > 0.0
    assert z.grad[1, :, :12].abs().sum().item() > 0.0
    # Padded latent positions beyond valid length 12 must have zero gradient
    assert z.grad[1, :, 12:].abs().max().item() == 0.0


def test_mardm_forward_backward_smoke():
    mardm = MARDM_models["MARDM-DDPM-XL"](ae_dim=512, cond_mode="text", prediction="xstart")
    z = torch.randn((2, 512, 16))
    m_lens = torch.tensor([16, 12], dtype=torch.long)
    loss = mardm.forward_loss(z, ["a person walks", "a person stands"], m_lens)
    assert torch.isfinite(loss)
    loss.backward()
