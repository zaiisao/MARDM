# NELBO-inspired PhysMARD objective

This objective is a research training pathway. `MARDM.forward_loss()` still defaults to the original native diffusion objective; `PhysMARD.forward_loss()` selects the new objective for the controlled J3 run.

For each selected latent token, sample a uniform diffusion index `t` and Gaussian noise. At `t=0`, use the continuous Gaussian decoder NLL with the direct x0 prediction and the positive endpoint variance `exp(posterior_log_variance_clipped[0])`. At `t>0`, use the Gaussian KL between `q(x[t-1] | x[t], x0)` and the reverse Gaussian induced by direct x0 prediction. Sum latent dimensions and multiply by `T` to obtain an unbiased uniform-timestep estimate of the sum over diffusion terms. Average repeated diffusion draws for each selected token, sum selected tokens per sequence, then average sequences. The parameter-independent terminal prior KL is omitted from optimization.

The generated-motion term is the Gaussian NLL over valid support-point height, pitch and horizontal velocity observations, including each Gaussian log-scale and `0.5 log(2 pi)` normalization. Each clip's valid observations and both feet are summed; clip totals are averaged. The existing fixed calibration, state semantics, residual calculations and two-call differentiable DDIM clean estimate remain in use. `c_PIDM` and inverse diffusion-posterior-variance weighting are not used. This term is an expectation over the sampled estimator timestep and is not multiplied by `T`.

The recorded-motion contact likelihood uses the exact forward recursion per foot. Log likelihoods are summed across valid frames and both feet, then averaged across sequences; no frame normalization is applied. Geometry KL is summed across the six geometry dimensions by the existing KL implementation, the existing per-foot 0.1-nat floor is applied, then foot contributions are summed and sequences averaged. The numerical KL floor is a campaign policy and deviates from the exact NELBO.

The training total is `A + B - C + D`. No additional coefficients, gradient balancing, clipping or movement normalization are applied. Native MARDM training and its checkpoint keys remain unchanged.
