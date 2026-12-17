import torch

from models.AE import AE


def test_fixed_context_decode_is_length_independent_and_differentiable():
    torch.manual_seed(9921)
    ae = AE(input_width=7, output_emb_width=8, down_t=1, stride_t=2,
            width=8, depth=1, dilation_growth_rate=1).eval()
    before = tuple(ae.state_dict())
    latents = torch.randn(3, 8, 6)
    lengths = torch.tensor([2, 4, 6])

    mixed = ae.decode_for_valid_lengths(latents, lengths)
    for row, n in enumerate(lengths.tolist()):
        alone = ae.decode(latents[row:row+1, :, :n])
        assert torch.allclose(mixed[row:row+1, :2*n], alone, atol=1e-6, rtol=1e-6)

    assert tuple(ae.state_dict()) == before
    probe = latents.detach().requires_grad_(True)
    ae.decode_for_valid_lengths(probe, lengths).square().mean().backward()
    assert probe.grad is not None and torch.isfinite(probe.grad).all()
    assert probe.grad.abs().sum() > 0


def test_decode_for_valid_lengths_rejects_inconsistent_lengths():
    ae = AE(input_width=7, output_emb_width=8, down_t=1, stride_t=2,
            width=8, depth=1, dilation_growth_rate=1)
    x = torch.randn(2, 8, 4)
    for lengths in (torch.tensor([0, 2]), torch.tensor([2]), torch.tensor([2, 5])):
        try:
            ae.decode_for_valid_lengths(x, lengths)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid valid-token lengths must fail explicitly")
