# Current PhysMARD physical variance calibration

Offline calibration on production commit `d13d9a819499547e2cd69ab05a7f78b3c32e2b7b`. No production code or training state was changed.

## Method

The collector used the current `MARDM.forward_loss()` path, the frozen AE and independently trained posterior contact model, and the current 50-step DDPM schedule. It loaded the update-0, update-20 and update-100 MARDM snapshots. The original HumanML3D `Mean.npy` and `Std.npy` were both 67-dimensional. Each deterministic panel contains 64 source families from `train.txt` and 64 from `val.txt`; source families strip the leading `M` mirror marker. The complete split lists have zero family overlap. The same motion batches, posterior-sampled geometry/contact states and diffusion seeds were used across checkpoints and timesteps. Four MARDM diffusion replicas were retained. Inference used eval mode for deterministic conditioning; the gradient pass used one fixed eight-family validation batch and the same mask/noise seeds across candidates.

The four active production residuals were extracted with the same geometry primitives and masks as `physical_nll()`:

| Component | Active observations |
| --- | --- |
| height | valid non-airborne support-point height |
| pitch | valid flat-sticking or flat-sliding pitch minus flat-foot pitch |
| penetration | valid-frame positive penetration depth |
| velocity | both horizontal axes of valid sticking transitions |

The extraction was compared directly against tensors entering the production `gaussian_nll()` on a matched batch: all four residual arrays and active masks matched exactly (`max absolute residual difference = 0`). With the same variance scale, the independently evaluated Gaussian NLL matched production component terms within `6.2e-5` absolute (float32 summation; the other three terms matched exactly).

For each component and timestep, the fit pairs the clean data residual `R` with the decoded prediction residual `Rhat`. Validation NLL is the expected Gaussian NLL of `U = R + epsilon`, `epsilon ~ N(0,S)`, per active scalar observation. The reported standardized second moment includes the observation-noise contribution. Tail coverage and standardized tails use the clean residual covariance after subtracting `S`; values are blank where that covariance is not positive definite.

Candidates were:

- **PIDM:** one global training-fit `c` in `V_t = posterior_variance[t] * S / c`.
- **Constant:** one optimized isotropic total variance per component, shared over timesteps.
- **Additive:** `S + V_cent(component,t)`, using centered prediction-error covariance.
- **Conditional affine:** `m(Rhat) = a + W Rhat`, `V = S + V_cond(component,t)`.

The Gaussian log determinant, quadratic term, active-scalar count and production batch normalization were retained. `fitted_parameters.json` contains all per-component/per-timestep estimates, including bias, centered covariance, affine coefficients and residual covariance.

## Held-out results

Weighted held-out NLL per active scalar, fit and evaluation at the same checkpoint:

| Model | Fit/eval 0 | Fit/eval 20 | Fit/eval 100 | Three-checkpoint mean |
| --- | ---: | ---: | ---: | ---: |
| Global PIDM | -0.144 | -0.158 | -0.310 | -0.204 |
| Optimized constant | -1.277 | -1.280 | -1.303 | -1.287 |
| Additive | -1.286 | -1.289 | -1.313 | -1.296 |
| Conditional affine | **-1.865** | **-1.866** | **-1.869** | **-1.867** |

Cross-checkpoint transfers were stable. Across all nine fit/evaluation checkpoint pairs, weighted NLL ranges were `[-0.310, -0.127]` for global PIDM, `[-1.303, -1.276]` for constant, `[-1.313, -1.283]` for additive, and `[-1.870, -1.863]` for affine. The full `fit_checkpoint × eval_checkpoint × component × timestep` results are in `results/heldout_cross_checkpoint.csv`.

Mean held-out standardized second moment by component (target 1):

| Model | Height | Pitch | Penetration | Velocity |
| --- | ---: | ---: | ---: | ---: |
| Global PIDM | 0.123 | 0.153 | 0.124 | 2.291 |
| Constant | 0.931 | 0.871 | 0.942 | 0.905 |
| Additive | 0.990 | 1.019 | 1.081 | 1.017 |
| Conditional affine | 0.941 | 1.027 | 0.991 | 0.998 |

Clean-residual 95% coverage averaged over timestep/checkpoint pairs was, by height/pitch/penetration/velocity: additive `0.960/0.927/0.901/0.927`; affine `0.961/0.959/0.959/0.901`. The residual distribution remains heavier-tailed than a Gaussian in several components. Bias, residual variance, `|z| > 2`, `|z| > 3`, and coverage are reported for every component/timestep in the CSV.

The global MLE `c` values were `0.0010615`, `0.0010903` and `0.0014979` at updates 0, 20 and 100. They differ from the historical `0.0003890523122530724`, and a single global proportional schedule still fails badly across components: it under-disperses height/pitch and over-disperses sticking velocity. Re-estimating the historical constant therefore does not fix the schedule shape.

## Matched gradients

The gradient sweep evaluates all 50 timesteps at each checkpoint on the same eight validation motions. Ratios are physical-to-reconstruction gradient norms; cosine is between the two gradients. Median ratios and mean cosine over checkpoint/timestep pairs:

| Model | Clean latent ratio / cosine | Diffusion MLP ratio / cosine | MAR transformer ratio / cosine |
| --- | ---: | ---: | ---: |
| Global PIDM | 0.574 / +0.076 | 0.290 / +0.103 | 0.025 / +0.088 |
| Constant | 1.028 / +0.077 | 0.551 / +0.096 | 0.028 / +0.065 |
| Additive | 1.174 / +0.073 | 0.585 / +0.091 | 0.030 / +0.065 |
| Conditional affine | 0.222 / -0.003 | 0.147 / -0.001 | 0.005 / -0.504 |

The affine likelihood’s statistical gain comes with substantially weaker, often conflicting physics gradients, especially into the MAR transformer. Additive preserves stronger physics gradients and does not show a comparable conflict. Per-timestep and per-component gradient values are in `results/matched_gradients.csv`.

## Recommendation and historical comparison

**For a variance-only implementation that preserves the current physical target mean, use the residual-specific additive covariance `S + V_cent(component,t)`.** It is effectively tied with the optimized constant model in NLL, improves standardized calibration, transfers across all three checkpoints, and retains substantially stronger and more aligned gradients than affine. The proportional PIDM schedule is not statistically satisfactory under the current objective.

The conditional affine model is the held-out NLL winner, mainly because it predicts sticking-velocity residual bias. Its NLL advantage is large enough that additive is not statistically comparable on this panel. However, affine changes the conditional likelihood mean and its measured physics gradients oppose reconstruction through the MAR transformer; that makes it a different optimization behavior from variance-only calibration. If the objective is to maximize this residual-prediction likelihood, affine wins. If the implementation must remain a variance correction around the physical target, additive is the better-supported choice.

This agrees with the historical findings: source-family CV found additive far better than proportional PIDM, affine best in NLL, and additive materially stronger than affine in physics-gradient behavior. Absolute NLL values are not directly comparable because the current DDPM VLB, residual pipeline and active masks differ from those archived experiments.

## Reproduction

```sh
python research/current-physical-variance-calibration/collect_residuals.py
python research/current-physical-variance-calibration/fit_variance_models.py
python research/current-physical-variance-calibration/gradient_audit.py
```

Run with the `MARDM` conda environment on GPU 3. Inputs used here were `/tmp/physmard-gradient-audit/data/HumanML3D`, `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`, `/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt`, and `/tmp/pidm-paired-audit/pidm/snapshots/update_{0000,0020,0100}.pt`. The raw paired residual archive was kept temporary and is not committed; scripts regenerate it from those inputs.
