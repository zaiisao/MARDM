"""No-training checks for native data-loss parity and shared prediction ownership."""
import pytest
import torch

from models.MARDM import MARDM
from models.foot_contact.geometry import load_support_geometry
from models.upstream_aligned_objective import native_prediction_regularized
from physmard_contract import make_tiny_stack


@pytest.fixture
def example():
    stack = make_tiny_stack(dict(hidden=8, heads=2, latent=4, frames=16,
                                 tokens=4, diffusion_steps=4), seed=101)
    m = stack["generator"]
    m.diffmlps_batch_mul = 4
    m.DiffMLPs.net.enable_direct_contact()
    m.enable_direct_only_contact()
    with torch.no_grad():
        for name, p in m.DiffMLPs.net.named_parameters():
            if "final_layer.linear" in name or "contact_embed" in name:
                p.normal_(0., .1)
    anatomy = load_support_geometry()
    g = torch.tensor([anatomy[side]["mean"] for side in ("left", "right")]).reshape(1, 12).expand(2, -1)
    states = torch.ones(2, 2, 16, dtype=torch.long)
    z = torch.randn(2, 4, 4)
    lengths = torch.tensor([4, 2])
    text = torch.randn(2, 8)
    return m, z, text, lengths, g, states


def native_loss(m, z, text, lengths, g, states, **kwargs):
    return MARDM.forward_loss(m, z, text, lengths, geometry=g, contact_states=states, **kwargs)


def test_capture_preserves_loss_gradient_rng_and_token_layout(example):
    m, z, text, lengths, g, states = example
    weight = m.DiffMLPs.net.contact_embed.weight
    torch.manual_seed(77)
    old = native_loss(*example)
    old_rng = torch.random.get_rng_state().clone()
    old_grad, = torch.autograd.grad(old, weight)

    calls = []
    handle = m.DiffMLPs.net.register_forward_hook(lambda mod, args, output: calls.append(output))
    try:
        torch.manual_seed(77)
        loss, predicted, mask, valid = native_loss(*example, return_prediction=True)
    finally:
        handle.remove()
    assert len(calls) == 1
    assert torch.equal(torch.random.get_rng_state(), old_rng)
    assert torch.equal(loss, old)
    grad, = torch.autograd.grad(loss, weight, retain_graph=True)
    torch.testing.assert_close(grad, old_grad, rtol=0, atol=0)
    assert predicted.shape == (4, *z.shape)
    full = predicted.transpose(-1, -2)
    assert torch.equal(full[:, mask].reshape_as(calls[0]), calls[0])
    assert torch.equal(full[:, valid & ~mask], z.transpose(1, 2)[valid & ~mask].expand(4, -1, -1))
    assert full[:, ~valid].count_nonzero() == 0
    target = z.transpose(1, 2)[mask].repeat(4, 1)
    torch.testing.assert_close(loss, (calls[0] - target).square().mean())


def test_physics_decodes_the_same_native_replicas(example, monkeypatch):
    m, z, text, lengths, g, states = example
    calls, decoded = [], []
    def decoder(x):
        decoded.append(x)
        # Preserve actual tensor values and graph for controlled regularizer.
        return x.transpose(1, 2)
    monkeypatch.setattr(m, "decoder_time_major", lambda x: x)
    monkeypatch.setattr("models.upstream_aligned_objective.generation_regularizers",
                        lambda motion, **kw: {"velocity": motion.square().mean()})
    handle = m.DiffMLPs.net.register_forward_hook(lambda mod, args, output: calls.append(output))
    try:
        loss, terms = native_prediction_regularized(
            *example, decoder=decoder, mean=None, std=None, scales=None, coefficient=.1)
    finally:
        handle.remove()
    assert len(calls) == 1 and len(decoded) == 4
    torch.testing.assert_close(torch.stack(decoded), terms["predicted_replicas"])
    assert torch.equal(terms["predicted_replicas"].transpose(-1, -2)[:, terms["mask"]]
                       .reshape_as(calls[0]), calls[0])
    torch.testing.assert_close(loss, terms["reconstruction"] + .1 * terms["physical"])
    grad, = torch.autograd.grad(terms["physical"], calls[0], retain_graph=True)
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0
    grad, = torch.autograd.grad(loss, m.DiffMLPs.net.contact_embed.weight)
    assert torch.isfinite(grad).all()


def test_zero_physics_is_exact_native_and_does_not_decode(example):
    torch.manual_seed(99)
    base = native_loss(*example)
    torch.manual_seed(99)
    loss, terms = native_prediction_regularized(
        *example, decoder=None, mean=None, std=None, scales=None, coefficient=0)
    assert torch.equal(base, loss)
    assert terms["physical"].item() == 0


def test_reject_missing_coefficient(example):
    with pytest.raises(ValueError):
        native_prediction_regularized(
            *example, decoder=None, mean=None, std=None, scales=None, coefficient=None)
