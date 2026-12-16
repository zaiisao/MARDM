# Matched historical physical evaluation

## Protocol

Evaluated the fixed 256-entry HumanML3D validation panel from `dev_panel_256.json`. All generated motions use its captions, lengths and batch seeds with MAR=18, CFG=4.5 and temperature=1. The original released checkpoint used its native epsilon/DDPM sampler; the 48k direct-x0 initializer array was reused; current J3 used its EMA generator plus the trained text-conditioned geometry population and contact transition prior stored in the step-1000 checkpoint. Current J3 did not use recorded-motion posterior conditions or scripted teacher plans. AE reconstruction and ground-truth arrays were included. No training was run.

The independent historical B6 evaluator and the restored causal-evaluation physical suite were run on the same arrays. B6 state probabilities and metrics derived from them are reported separately from geometry-only measures. B6 labels are learned posterior estimates, not contact ground truth. Standard text-motion metrics use the HumanML3D evaluator. The 256-item FID is a panel diagnostic. The J3 generator uses `ema_contact`; the trained text-conditioned geometry/contact prior is the checkpoint's saved posterior state (the checkpoint does not contain an EMA posterior state).

## Aggregate comparison

| Model | B6 contact coverage | Persistent sticking speed (m/s) | Low-frequency drift (cm/s) | High-frequency jitter (cm) | Contact episode displacement (cm) | Geometric near-ground speed (m/s) | Root-foot cancellation | Joint-center penetration >1 mm | FID | R-precision @1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth | 0.812 | 0.019 | 13.87 | 0.389 | 4.73 | 0.058 | 0.831 | 0.000% | 0.000* | 0.172 |
| AE reconstruction | 0.812 | 0.023 | 14.38 | 0.427 | 5.02 | 0.077 | 0.743 | 0.520% | 0.590 | 0.176 |
| Original released MARDM | 0.709 | 0.035 | 28.56 | 0.671 | 9.78 | 0.280 | 0.573 | 0.936% | 1.221 | 0.152 |
| Reconstructed 48k initializer | 0.716 | 0.038 | 28.91 | 0.700 | 9.85 | 0.247 | 0.572 | 1.643% | 0.810 | 0.137 |
| Current J3 EMA, step 1000 | 0.776 | 0.038 | 28.08 | 0.709 | 10.65 | 0.264 | 0.521 | 2.367% | 1.107 | 0.156 |

`*` Ground-truth FID is the panel compared with itself; the small negative stored floating-point result is numerical roundoff around zero. The penetration rate is the historical four ankle/toe joint-center statistic; B6-inferred support proxies are reported separately. Current J3 had the lowest low-frequency drift of the generated models, while its high-frequency jitter remained close to the released and 48k models. Its mean contact coverage was between ground truth and the other generated systems. The J3 joint-center penetration rate and maximum depth were higher than the original model on this panel; these rare deep values are retained in the per-motion result files.

The full result files include transition/state occupancy, B6 contact coverage and confidence, persistent and general contact support speeds, episode durations/displacements, low/high frequency components, penetration thresholds, clearance, airborne durations, root/body motion, geometric near-ground speed, root-foot cancellation, caption-stratified values, per-motion text-motion quality, and paired per-motion differences. The summary separates B6-conditioned quantities from geometry-only quantities.

## Standard text-motion quality

| Model | FID | R-precision @1 / @2 / @3 | Matching distance | Diversity | CLIP alignment |
|---|---:|---|---:|---:|---:|
| Ground truth | 0.000* | 0.172 / 0.285 / 0.418 | 2.914 | 10.272 | 0.659 |
| AE reconstruction | 0.590 | 0.176 / 0.301 / 0.371 | 2.951 | 10.287 | 0.658 |
| Original released MARDM | 1.221 | 0.152 / 0.266 / 0.324 | 3.072 | 9.663 | 0.651 |
| Reconstructed 48k initializer | 0.810 | 0.137 / 0.223 / 0.301 | 3.054 | 9.617 | 0.656 |
| Current J3 EMA, step 1000 | 1.107 | 0.156 / 0.234 / 0.305 | 3.099 | 9.266 | 0.645 |

## Video review

Twelve cases were fixed from category/caption metadata before generated motion outcomes were inspected: three walking, two running, three dancing, two jumping and two stationary, with distinct source motion IDs. Each clip is synchronized at 20 fps, uses shared A/B camera bounds, and includes full-body and foot close-up views over the same fixed ground grid. A/B assignments vary by clip. The answer key is stored separately from the anonymous video package.

## Artifacts

- `results/evaluation_summary.json`: aggregates, caption strata, semantic quality and paired deltas.
- `results/*_per_motion.json`: machine-readable physical metrics for each panel item.
- `results/historical_physical_metrics.json`: restored historical evaluator output, including state and penetration summaries.
- `results/generation_manifest.json`: checkpoint, panel and sampler provenance.
- `results/video_selection_preregistered.json`: outcome-blind video selection.
- `results/blinded_video_package.zip`, `results/videos/clip_manifest.json`, `results/videos/ANSWER_KEY.json`: video package and separate key.
- Large generated motion arrays and a complete transfer archive are outside Git at the path recorded in `results/generation_manifest.json`.
