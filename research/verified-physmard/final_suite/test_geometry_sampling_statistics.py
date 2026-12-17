"""Statistical check of production full-covariance geometry reparameterization."""
import torch

from models.foot_contact.geometry_distributions import geometry_draw


def test_empirical_geometry_draw_mean_covariance_and_batch_independence():
    # Explicit correlated triangular factors; analytic moments below are not
    # estimated from the production draw function.
    mu = torch.tensor([
        [0.10, -0.20, 0.30, 0.40, -0.50, 0.60],
        [-0.40, 0.30, 0.20, -0.10, 0.50, -0.60],
    ], dtype=torch.float64)
    chol = torch.tensor([
        [[.7, 0, 0, 0, 0, 0], [.2, .5, 0, 0, 0, 0], [-.1, .15, .6, 0, 0, 0],
         [.05, 0, .1, .4, 0, 0], [0, -.08, .03, .12, .55, 0], [.1, .04, 0, -.05, .2, .65]],
        [[.5, 0, 0, 0, 0, 0], [-.12, .8, 0, 0, 0, 0], [.1, .2, .45, 0, 0, 0],
         [0, .07, -.11, .6, 0, 0], [.03, 0, .2, .1, .7, 0], [-.05, .08, .04, 0, .15, .5]],
    ], dtype=torch.float64)
    expected_cov = chol @ chol.transpose(-1, -2)
    count = 20_000
    generator = torch.Generator(device="cpu").manual_seed(92117)
    epsilon = torch.randn(count, 2, 6, dtype=torch.float64, generator=generator)
    draws = geometry_draw(mu, chol, epsilon)

    # Gaussian sample mean SE and Wishart covariance-element SE, with a
    # predeclared five-standard-error acceptance bound from the specification.
    empirical_mean = draws.mean(0)
    mean_se = torch.sqrt(expected_cov.diagonal(dim1=-2, dim2=-1) / count)
    assert torch.all((empirical_mean - mu).abs() <= 5 * mean_se)
    centered = draws - empirical_mean
    empirical_cov = torch.einsum("nbi,nbj->bij", centered, centered) / (count - 1)
    diag = expected_cov.diagonal(dim1=-2, dim2=-1)
    covariance_se = torch.sqrt(
        (expected_cov.square() + diag[:, :, None] * diag[:, None, :]) / (count - 1)
    )
    assert torch.all((empirical_cov - expected_cov).abs() <= 5 * covariance_se)

    # Each batch row must agree with the same fixed epsilon passed independently.
    for row in range(2):
        separate = geometry_draw(mu[row], chol[row], epsilon[:, row])
        assert torch.equal(draws[:, row], separate)
