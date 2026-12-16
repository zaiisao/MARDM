# NELBO-inspired PhysMARD J3 run

## Implementation

The implementation is on `research/nelbo-inspired-loss`, based on `0614f35a414992062a3ea3b43a12d2554de028e0`. The native `MARDM.forward_loss()` path remains the default. `PhysMARD.forward_loss()` selects the new loss for this J3 experiment.

- **A:** DDPM direct-x0 continuous Gaussian decoder NLL at `t=0`; reverse-process Gaussian KL at `t>0`; sum latent dimensions; uniform timestep importance weight `T`; average repeated draws per token; sum selected tokens per clip; average clips. The endpoint uses `exp(posterior_log_variance_clipped[0]) > 0`. The parameter-independent terminal prior KL is omitted.
- **B:** Gaussian NLL for valid support-point height, pitch and horizontal velocity, including log-scale and `0.5 log(2π)` terms. Sum valid observations and feet per clip, then average clips. Removed `c_PIDM` and inverse diffusion variance weighting. The existing fitted scales, residuals, state semantics, and differentiable DDIM estimate are retained; B is not multiplied by `T`.
- **C:** exact forward-recursion contact log-likelihood summed over valid frames and both feet, then averaged over clips.
- **D:** existing KL over six geometry dimensions and each foot, with the existing per-foot `0.1` nat floor; sum feet and average clips. The numerical floor deviates from the exact NELBO.

No additional loss weights, gradient balancing, clipping, or movement normalization were added. Continuous-density terms can be negative in nats.

## Controlled experiment

One J3 run completed 1,000 optimizer updates on the HumanML3D train split using the existing J3 initialization and experiment settings: seed `2026121601`, batch size 4, AdamW (`β=(0.9,0.99)`, weight decay `1e-5`), existing learning rates, 75-step linear warmup, and EMA decay `0.99`. It ran on NVIDIA RTX A6000 (`cuda:0`). There was no clipping (0/1,000 steps); mean and maximum unclipped gradient norms were `45,696.7` and `313,302.3`. All logged terms and gradients were finite.

The logged total matched `A+B−C+D` to maximum absolute float-rounding error `0.00462`. Final-step losses were A `−24,720.89`, B `−1,556.31`, C `1,231.49`, D `9.99`, total `−27,498.70`; the native reconstruction MSE diagnostic was `0.002803`. Full per-step values are in [training.jsonl](results/training.jsonl) and aggregates in [training_summary.json](results/training_summary.json).

The disposable GPU correctness smoke covered a positive endpoint variance, mixed valid sequence lengths, masked/repeated token reduction, finite forward/backward, and one optimizer update. A synthetic physical smoke with the actual P3 checkpoint checked the C/D foot reductions and finite B. No checkpoint binary is tracked; step checkpoints are stored under `/disk4/jaehoon/physmard_nelbo_inspired_20261217/J3`.

## Existing J3 evaluation comparison

Raw and EMA were generated on the existing fixed teacher-conditioned panel: 8 motions, 5 plans, 2 seeds (80 outputs), MAR 18, CFG 4.5, temperature 1. The reference is the already-saved J3 raw/EMA panel; it was not retrained. Physical/kinematic metrics were recomputed with identical definitions over both saved and new motion arrays. The panel FID is the MARDM motion-encoder Fréchet distance for 80 generated motions against the same 256 real dev motions. This is a small fixed-panel FID, not the standard full-test-set FID.

| Metric | Reference raw | New raw | Reference EMA | New EMA |
|---|---:|---:|---:|---:|
| Motion-encoder FID (80 gen / 256 real) ↓ | 20.822 | 9.929 | 18.952 | 9.354 |
| Sticking support speed (m/s) ↓ | 0.828 | 0.612 | 0.897 | 0.619 |
| Sliding support speed (m/s) ↓ | 0.928 | 0.799 | 1.062 | 0.801 |
| Mean ankle/toe penetration (m) ↓ | 0.000611 | 0.000240 | 0.000456 | 0.000156 |
| Max ankle/toe penetration (m) ↓ | 0.03712 | 0.01312 | 0.02832 | 0.01208 |
| Foot samples >1 mm below floor ↓ | 3.09% | 3.81% | 2.68% | 2.03% |
| Non-root joint acceleration RMS (m/s²) ↓ | 8.015 | 4.213 | 8.341 | 4.253 |
| Root horizontal path (m) | 2.751 | 2.298 | 2.898 | 2.285 |
| CLIP alignment ↑ | 0.6640 | 0.6585 | 0.6368 | 0.6566 |

Support speeds are means over state-selected support-point horizontal velocities at 20 fps. Penetration uses ankle/toe joints; jitter is the RMS second finite difference of non-root world joints, scaled by fps²; root path is summed horizontal root displacement. These definitions are explicit in `evaluate_fixed_panel.py` and per-case CSVs.

Mean penetration, maximum penetration, jitter, root path and panel FID improved for both raw and EMA. The >1 mm penetration rate improved for EMA but increased slightly for raw. EMA CLIP alignment improved; raw CLIP alignment decreased slightly. The separately recomputed text-motion matching distances are in the CSVs. They do not reproduce the pre-existing `matching_distance` column exactly, so that field is not used as a direct baseline comparison. No independent contact labels were used.

## Checkpoints and artifacts

SHA-256 identities for P3, S2-B base, P0, AE, baseline J3, and the new step-1000 checkpoint are in [run_manifest.json](results/run_manifest.json). The complete training log, raw/EMA per-case metrics, evaluation summary, and evaluation script are tracked. Raw/EMA generated motion arrays and all checkpoint binaries remain outside Git.
