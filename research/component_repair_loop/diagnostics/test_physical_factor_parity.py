"""Check fixed-path posterior factors against generated-motion likelihood."""
import torch

from models.PhysMARD import PhysMARD
from models.foot_contact.likelihood import PhysicalObservationLikelihood


def test_fixed_path_factor_parity():
    torch.manual_seed(274)
    dtype = torch.float64
    batch, frames = 3, 19
    likelihood = PhysicalObservationLikelihood().to(dtype=dtype)
    joints = torch.randn(batch, frames, 22, 3, dtype=dtype) * 0.15
    joints[..., 1] += 0.15
    joints.requires_grad_()
    geometry = torch.tensor([0.03, 0.01, 0.14, 0.02, 0.03, 0.01], dtype=dtype)
    geometry = geometry.expand(batch, 2, -1).clone().requires_grad_()
    lengths = torch.tensor([19, 13, 1])
    states = torch.randint(7, (batch, 2, frames))
    scales = likelihood.scales()
    total = torch.zeros(batch, dtype=dtype)
    for foot, (ankle_id, toe_id) in enumerate(((7, 10), (8, 11))):
        frame, edge = likelihood.compatibility(
            joints[:, :, ankle_id], joints[:, :, toe_id], geometry[:, foot], lengths, scales=scales
        )
        s = states[:, foot]
        total = total - frame.gather(-1, s[..., None]).squeeze(-1).sum(-1)
        index = torch.arange(batch)[:, None]
        time = torch.arange(frames - 1)[None, :]
        total = total - edge[index, time, s[:, :-1], s[:, 1:]].sum(-1)
    terms = PhysMARD.contact_sticking_residual(
        joints, geometry, states, lengths, contact_calibration=scales,
        return_terms=True, full_geometry=True,
    )
    generated = terms["height_nll"] + terms["pitch_nll"] + terms["velocity_nll"]
    torch.testing.assert_close(generated, total, rtol=1e-10, atol=1e-8)
    grad_a = torch.autograd.grad(total.sum(), (joints, geometry), retain_graph=True)
    grad_b = torch.autograd.grad(generated.sum(), (joints, geometry))
    for a, b in zip(grad_a, grad_b):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-7)
