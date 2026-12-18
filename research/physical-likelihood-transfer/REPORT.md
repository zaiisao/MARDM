# Physical-likelihood transfer diagnostic

## Summary

This inference-only matched comparison tests whether J3's lower training-time physical likelihood transfers to its generated-motion distribution. It compares P0 and J3 using the fixed J3 physical likelihood and identical teacher-conditioned geometry/contact samples. Full generation uses EMA weights. The actual training-time two-call DDIM proxy uses both raw and EMA weights.

The main result is mixed. J3 improves the actual two-call training proxy at every tested diffusion timestep. Under full MAR generation, the paired physical-NLL improvement is clear at CFG 1, with teacher conditions and text-prior conditions. At CFG 4.5, the mean changes remain positive, but paired uncertainty is large and fewer than 55% of motions improve. CFG 1 improvements co-occur with lower root and local-joint movement. The diagnostic therefore does not establish better foot coordination independent of motion suppression, and it does not show reliable transfer at CFG 4.5.

## Design and reproducibility

- 64 motions from the held-out 256-motion panel, selected deterministically by SHA-256 rank within seven categories. There are 9 examples per category and 10 stationary examples. Panel entries 39 (`001212`) and 167 (`M010213`) are included.
- Two paired random seeds per motion. Each motion's teacher-posterior geometry/contact draw and text-prior geometry/contact draw are sampled once and reused across P0/J3, seeds and CFG settings. MAR initial priorities are paired. The native generation pipeline uses MAR 18, DDPM50, temperature 1 and CFG 1 or 4.5.
- The training proxy invokes `PhysMARD.differentiable_physics_proxy`, including its all-valid-latent masking, matched corruption noise, the two-call DDIM `x_t → x_1 → x_0` estimator, and the valid-length frozen-AE decoder. Timesteps are 0, 4, 9, 19, 29, 39 and 49. Raw and EMA generator weights were evaluated.
- All physical results use production likelihood functions and exact production transition semantics. The primary comparison uses common J3 calibration. Separate per-checkpoint calibrations are also included in the per-motion data and aggregate file.
- Confidence intervals resample source motions after averaging the two seeds within each motion. Frames are never resampled as independent observations.
- Execution used CUDA on an NVIDIA RTX A6000. No optimizer update or training was run.

Checkpoint identities and SHA-256 hashes are in `manifest.json`. Physical scales actually loaded from P3 and J3 are in `calibration_parameters.json`. The selected IDs and lengths are in `selected_panel.json`.

## Training-time proxy

Paired differences below are P0 minus J3 physical NLL, in nats per valid observation, under common J3 calibration. Positive values favor J3. All 64 motions improved for EMA at each listed timestep. Raw weights showed the same pattern. The intervals are paired, motion-level bootstrap 95% intervals.

| Timestep | EMA mean difference | 95% interval | Motions improved |
|---:|---:|---:|---:|
| 0 | 0.403 | [0.291, 0.532] | 64/64 |
| 4 | 1.140 | [0.904, 1.405] | 64/64 |
| 9 | 2.171 | [1.776, 2.641] | 64/64 |
| 19 | 3.801 | [3.170, 4.544] | 64/64 |
| 29 | 5.277 | [4.415, 6.173] | 64/64 |
| 39 | 5.752 | [4.652, 6.907] | 64/64 |
| 49 | 3.394 | [2.025, 5.048] | 64/64 |

At timestep 19, the paired mean differences in height, pitch and velocity NLL were 0.598, 0.413 and 6.611 nats per valid observation, respectively. This indicates that proxy improvement is not limited to one physical term, though velocity accounts for the largest change. The timestep curves and residual distributions are provided as plots and machine-readable values.

## Full generation

Differences are P0 minus J3 under the same prescribed conditions and common J3 calibration. Positive physical-NLL differences favor J3. The movement differences use the same sign convention, so positive root or local-joint velocity differences mean J3 moves less.

| Conditions | CFG | Total physical NLL difference, nats/observation (95% CI) | Motions improved | Sticking speed difference, cm/s (95% CI) | Root speed difference, m/s (95% CI) | Local-joint velocity difference, m/s (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Teacher | 1 | 11.13 [5.81, 16.28] | 84.4% | 14.18 [9.53, 19.17] | 0.135 [0.094, 0.181] | 0.087 [0.070, 0.105] |
| Teacher | 4.5 | 7.51 [-7.46, 27.54] | 45.3% | 1.82 [-4.78, 8.42] | 0.056 [0.010, 0.111] | -0.007 [-0.035, 0.020] |
| Text prior | 1 | 14.98 [9.45, 21.53] | 82.8% | 15.86 [11.41, 20.48] | 0.147 [0.103, 0.193] | 0.090 [0.072, 0.108] |
| Text prior | 4.5 | 14.28 [-0.82, 34.91] | 54.7% | 6.21 [-0.19, 13.27] | 0.065 [0.016, 0.127] | 0.010 [-0.018, 0.035] |

The large CFG 4.5 confidence intervals and motion-improvement fractions near one half indicate substantial heterogeneity. The mean alone would overstate the consistency of transfer. At CFG 1, J3 has lower sticking speed on average, but it also has lower root and local-joint velocity. The supplied measures cannot attribute the full physical-NLL change to improved coordination. At CFG 4.5, sticking-speed and local-motion differences are not resolved by these intervals.

Per-motion values include height, pitch and velocity NLLs, quadratic energies without Gaussian normalization, per-frame and per-foot residuals, sticking episode displacement/path, thresholds, support height, root motion, local motion, drift, jitter and cancellation metrics. `category_breakdown.json` contains the category-stratified summaries. `transfer_ratios.json` gives absolute proxy and generation changes for every eligible timestep and the ratio only when the proxy paired improvement clears the stated threshold and its interval excludes zero. Ratios are descriptive scale comparisons because the proxy and generated distributions are different inputs. Text-prior results have no corresponding text-prior training proxy, so no text-prior transfer ratio is defined.

## Recorded motion and AE reconstruction

Under the common teacher conditions, mean total physical NLL per valid observation was -1.013 for recorded motions and -0.997 for their AE reconstructions. This small difference does not show a substantial AE physical-reconstruction limitation for this panel and likelihood. Height, pitch and velocity residuals and quadratic energies are available separately. This comparison uses an independently stored recorded-reference panel, not the archived generated arrays.

## Interpretation of H1–H6

- **H1, objective optimization failure:** contradicted for the measured prediction path. Both raw and EMA J3 weights substantially reduce proxy NLL across all seven timesteps, and all 64 paired motions improve in EMA proxy NLL.
- **H2, training-to-generation transfer failure:** not supported at CFG 1, where a favorable full-generation change remains. At CFG 4.5 the evidence is inconclusive and motion-level improvement is inconsistent. Transfer is therefore conditional on guidance scale, not generally established.
- **H3, CFG interference:** supported as a concern. Teacher-conditioned improvements are robust at CFG 1 and not robust at CFG 4.5. The same pattern appears in the text-prior paired improvement fraction, although its CFG 4.5 mean is positive with a wide interval.
- **H4, motion suppression:** supported as a plausible contributor at CFG 1. Root and root-relative joint velocities decrease alongside better physical NLL. This is an association, not a causal decomposition. Results at CFG 4.5 are weaker and more heterogeneous.
- **H5, representation/reconstruction limitation:** not supported strongly on this panel. Recorded and AE-reconstructed motions have similar physical NLL under the shared prescribed conditions.
- **H6, successful distribution learning:** partially supported at CFG 1 because proxy and generated NLL both improve. It is not established across CFG settings, and the results do not show that improvement is achieved while preserving intended motion. No FID or text-motion quality metrics are part of this targeted transfer experiment.

The two stationary examples remain useful individual cases, not population evidence. In this 64-motion panel, category results vary substantially, especially for running, walking and deliberate-foot-lift motions. Consult the per-motion data rather than generalizing from pooled means.

## Correction to the earlier stationary diagnostic

An audit while assembling this study found that row D in the earlier stationary-contact diagnostic was mislabeled as a recorded reference. Its motion array is the archived Verified J3 generated motion already shown as A. Row D re-encodes that generated motion's geometry for posterior analysis, so its posterior annotations can differ while its motion remains the same. It is not an independent ground-truth/reference comparison. The handoff and report have been corrected, and the annotated videos have been relabeled. This study uses the separately stored recorded-reference panel identified and hashed in `manifest.json`.

## Files

- `run_transfer_diagnostic.py` — complete CUDA inference run.
- `analyze_results.py` — category, transfer-ratio and residual ECDF summaries.
- `manifest.json`, `calibration_parameters.json`, `selected_panel.json` — configuration, hashes, calibrations and panel.
- `per_motion_results.jsonl` — per-motion results for all sources, conditions, seeds and calibrations.
- `frame_level_physical_residuals.npz` — compact per-frame/per-foot residual arrays and validity masks. The full archive, including support-point x/z trajectories, is retained externally at `/disk4/jaehoon/physmard_verified_20261217/physical_likelihood_transfer/frame_level_physical_residuals_full.npz`; both hashes are recorded in the manifest.
- `aggregate_statistics.json`, `category_breakdown.json`, `transfer_ratios.json` — pooled, paired and category summaries.
- `sticking_velocity_ecdf.png`, `physical_residual_energy_ecdf.png`, `training_proxy_by_timestep.png`, `physical_vs_motion_change.png` — distribution and paired-change plots.
- `physical_likelihood_transfer_results.zip` — compact numerical package for offline review.

Large input checkpoints and motion arrays remain external. Their paths and hashes are recorded in the manifest.


### Speed-unit correction

A final audit found that the per-motion `sticking_speed_cm_s` summary field had been calculated in m/s but labeled cm/s. The frame-level speed arrays and exceedance fractions already use cm/s. The saved summary values, aggregates, and paired speed differences have now been converted by 100, and this table has been corrected. This correction changes only the reported speed units and does not affect likelihoods, model outputs, threshold fractions, or selection.
