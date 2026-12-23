# `c_pidm` calibration

The active PIDM run was allowed to finish update 100. No further optimizer updates were run. The current update-0, update-20, and update-100 snapshots were evaluated with identical real batch, posterior states, mask corruption, and diffusion noise across timestep sweeps. The timestep sweep covers all 50 DDPM steps and also the saved native random `[replica, motion]` timestep draw. The mean gradient vector over all 50 equally likely steps is included to represent the actual uniform training timestep distribution.

## Gradient evidence

At the current `c_pidm = 0.0003890523122530724`, update-100 fixed-timestep physical/reconstruction norm ratios had medians `0.1946` (predicted clean latents), `0.1494` (diffusion MLP), and `0.0133` (MAR transformer). Timestep ranges were respectively `0.00134–1.402`, `0.00077–3.485`, and `0.00016–2.192`. These norms are not comparable to loss magnitudes alone. MAR’s fixed-timestep cosine median was `−0.968` (range `−0.979–0.992`), indicating a strong directional conflict for most timesteps.

Since the likelihood gradient with respect to the prediction scales linearly with `c_pidm`, `c0 / (||g_phys(c0)|| / ||g_recon||)` gives the coefficient that would make the two measured norms equal for that particular checkpoint, timestep, and parameter group. This is an equal-norm diagnostic only, not a target or statistical calibration. At update 100, its fixed-timestep median and full range were:

| Parameter group | Median diagnostic `c_pidm` | Timestep range |
| --- | ---: | ---: |
| Predicted clean latents | 0.00200 | 0.000278–0.291 |
| Diffusion MLP | 0.00261 | 0.000112–0.506 |
| MAR transformer | 0.0293 | 0.000178–2.456 |

For the actual uniform timestep distribution, the vector-averaged update-100 gradients give diagnostic coefficients `0.1165`, `0.2212`, and `0.9364` for those same groups. Cosines are `0.081`, `0.058`, and `−0.968`: the MAR aggregate nearly opposes reconstruction. The saved native random-timestep draw gives `0.2266`, `0.3252`, and `0.4157`, with MAR cosine `−0.950`. These large differences show that one global scalar cannot make the physical term comparable at every timestep and in every trainable group; scaling cannot resolve direction conflicts. The detailed 50-step and native-draw rows are in [c_pidm_all_timesteps.csv](c_pidm_all_timesteps.csv), and coefficient diagnostics are in [c_pidm_gradient_candidates.csv](c_pidm_gradient_candidates.csv).

## Held-out Gaussian calibration

On the original HumanML3D validation split, update-100 predictions produced 6,708,796 active scalar residuals across height, pitch, velocity, and penetration, with one independently sampled timestep per motion and diffusion replica. Maximizing the normalized Gaussian likelihood under the implemented variance `base_sd² * posterior_variance / c_pidm` gives a pooled plug-in estimate **`c_pidm = 0.0016406`**, 4.22 times the current value. Component estimates differ sharply: height `0.03365`, pitch `0.01373`, velocity `0.0006097`, and penetration `0.05173`. Across timestep-specific pooled estimates, the median is `0.00590`, the 10th–90th percentile is `0.00115–0.0231`, and the range is `0.000151–0.0839`.

The pooled value `0.00164` is the recommended **statistical starting estimate** if a single coefficient is required; it is not a gradient-balancing coefficient. The component and timestep variation indicates that the assumed common posterior-variance schedule is not well calibrated for all four residual families. A global coefficient changes their common scale but cannot fix that mismatch. The MLE treats scalar residuals as independent; temporal and footwise correlations make the nominal residual count overstate effective sample size, so no confidence interval is claimed. The estimate is also conditional on the update-100 model, its posterior contact samples, and the current physical likelihood scales.

The production default remains unchanged by this calibration-only task. The held-out per-timestep estimates and counts are in [c_pidm_heldout_residuals.csv](c_pidm_heldout_residuals.csv).
