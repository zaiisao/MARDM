# Matched reconstruction-NLL-only control

Completed exactly 25 updates. Initial generated evaluation rows matched the archived baseline exactly. The existing derived DDPM reconstruction NLL, including endpoint, timestep weighting and reduction, was used unchanged. The physical term was computed and logged, but only the reconstruction term was backpropagated. Contact conditioning, frozen components, initialization, schedule, optimizer, clipping and EMA follow the derived-NLL-plus-physics runner. The existing derived-NLL regression contracts passed (10 tests).

## Update 25

Moving-source raw results below use paired source-level comparisons. Full raw/EMA, all-source and moving-source differences and 95% bootstrap intervals across the four arms are in [four_arm_paired_25.json](four_arm_paired_25.json).

| Metric | Derived NLL only | Difference vs derived NLL + physics [95% CI] | n |
|---|---:|---:|---:|
| Root speed, m/s | 0.481 | +0.164 [0.111, 0.227] | 32 |
| Swing speed, m/s | 1.178 | +0.325 [0.221, 0.429] | 31 |
| Body speed, m/s | 0.789 | +0.231 [0.174, 0.295] | 32 |
| Root travel, m | 2.305 | +0.770 [0.570, 0.981] | 32 |
| Sticking speed, cm/s | 41.13 | +15.17 [10.45, 20.42] | 30 |
| Episode drift, cm | 18.81 | +7.28 [4.51, 10.49] | 30 |
| Event F1 | 0.306 | +0.026 [-0.038, 0.097] | 32 |
| Penetration, cm | 0.345 | +0.047 [0.024, 0.077] | 32 |
| Text cosine | 0.537 | +0.020 [-0.033, 0.062] | 32 |

Relative to initialization, root and swing speeds increased from 0.432 and 1.112 m/s to 0.481 and 1.178 m/s. Sticking speed was essentially unchanged (41.04 to 41.13 cm/s). Relative to native MSE only at update 25, root and swing increased by 0.079 m/s [0.035, 0.136] and 0.168 m/s [0.077, 0.267]. Relative to native MSE plus physics they increased by 0.337 m/s [0.230, 0.474] and 0.773 m/s [0.589, 0.969]. This single matched trajectory supports a contribution from physical supervision to suppression at this budget. It does not establish long-run behavior or identify a unique mechanism.

## Artifacts

The requested updates 0, 1, 5, 10 and 25 were evaluated with matched native generation. Intermediate raw/EMA paired summaries and per-source outputs, training log, test log, configuration and baseline parity are in this directory. [outcome.json](outcome.json) contains final paired comparisons; [checkpoint_manifest.json](checkpoint_manifest.json) records the server checkpoint and hash. Larger visualization artifacts remain in the server output directory. No extra training arms were launched.
