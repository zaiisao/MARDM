"""Independent Gaussian anchors for the production continuous diffusion VLB."""
import math
import torch

from models.nelbo import continuous_token_vlb, reduce_sequence_vlb


class ControlledPosterior:
    def q_posterior_mean_variance(self, x_start, x_t, t):
        mean = 0.6 * x_start + 0.4 * x_t
        log_variance = torch.where(t[..., None] == 0,
            torch.full_like(mean, -1.2), torch.full_like(mean, -0.3))
        return mean, torch.exp(log_variance), log_variance


def _normal_nll(x, mean, logvar):
    return .5 * (math.log(2 * math.pi) + logvar + (x - mean).square() / logvar.exp()).sum(-1)


def _kl(mean_q, lv_q, mean_p, lv_p):
    return .5 * (lv_p - lv_q + (lv_q.exp() + (mean_q - mean_p).square()) / lv_p.exp() - 1).sum(-1)


def test_continuous_terms_timestep_weighting_and_repeated_variable_length_reduction():
    target = torch.tensor([[1., -1.], [.5, 2.], [-.3, .7], [1.2, -.4]], dtype=torch.float64)
    noisy = torch.tensor([[.2, .4], [-.1, .8], [.6, -.2], [.3, .1]], dtype=torch.float64)
    prediction = torch.tensor([[.9, -.5], [.4, 1.], [-.2, .5], [1., -.1]], dtype=torch.float64, requires_grad=True)
    timesteps = torch.tensor([0, 2, 0, 2])
    diffusion = ControlledPosterior()
    actual = continuous_token_vlb(target, noisy, prediction, timesteps, diffusion)

    true_mean = .6 * target + .4 * noisy
    pred_mean = .6 * prediction + .4 * noisy
    true_lv = torch.where(timesteps[:, None] == 0, torch.full_like(target, -1.2),
                         torch.full_like(target, -.3))
    pred_lv = true_lv
    expected = torch.where(timesteps == 0,
        _normal_nll(target, pred_mean, pred_lv),
        _kl(true_mean, true_lv, pred_mean, pred_lv))
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)
    grad = torch.autograd.grad(actual.sum(), prediction)[0]
    assert torch.isfinite(grad).all() and grad[:2].abs().sum() > 0 and grad[2:].abs().sum() > 0

    # Two variable-length sequences (2 and 1 valid tokens) are sampled twice.
    # Repeated samples retain sequence IDs; the reducer averages replicas, multiplies
    # by T for uniform timestep sampling, sums valid tokens, then averages sequences.
    base_terms = actual[:3]
    base_ids = torch.tensor([0, 0, 1])
    repeated_terms = base_terms.repeat(2)
    repeated_ids = base_ids.repeat(2)
    scalar_loss, per_sequence = reduce_sequence_vlb(
        repeated_terms, repeated_ids, num_sequences=2, replicas=2, num_steps=4)
    expected_seq = torch.stack((4 * (base_terms[0] + base_terms[1]),
                                4 * base_terms[2]))
    assert torch.allclose(per_sequence, expected_seq, atol=1e-12, rtol=1e-12)
    assert torch.allclose(scalar_loss, expected_seq.mean(), atol=1e-12, rtol=1e-12)

    # Invalid padded terms are removed by the validity mask before the native reducer.
    padded = torch.cat((repeated_terms, torch.tensor([1e6], dtype=actual.dtype)))
    padded_ids = torch.cat((repeated_ids, torch.tensor([0])))
    valid = torch.arange(len(padded)) < len(repeated_terms)
    _, padded_per_sequence = reduce_sequence_vlb(
        padded[valid], padded_ids[valid], num_sequences=2, replicas=2, num_steps=4)
    assert torch.equal(padded_per_sequence, per_sequence)
