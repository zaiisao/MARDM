# Five-objective continuation D — full-panel evaluation complete

Checkpoint `762a979db3a5c4764716a14a652f4a5a77c9593b50885ac23f206c392a17db71`, EMA, update 2,100 after 100 joint-correction updates from historical B_physics update 2,000 (~14,100 cumulative from the z0u_A 12k base).

Completed 4648/4,648 caption-expanded HumanML3D test entries with no duplicated or omitted dataset indices. Seed 3407, MAR18, CFG4.5, temperature1, native contact-conditioned DDPM50, deployment prior, retrieval groups32; GPUs1–3. Evaluator wall time 999.0s. GPU0 training was left untouched.

| Physical metric | Generated mean | Ground truth mean | Difference |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.385097 | 0.32498 | 0.0601172 |
| Root path (m) | 2.52802 | 2.15911 | 0.36891 |
| Joint velocity (m/s) | 0.547114 | 0.439725 | 0.107389 |
| Joint acceleration (m/s²) | 4.12765 | 2.76368 | 1.36397 |
| Jerk RMS (m/s³) | 133.938 | 82.264 | 51.6737 |
| Foot sliding geometric proxy (m/s) | 0.280618 | 0.124964 | 0.155654 |
| Geometric contact proxy fraction (fraction) | 0.649891 | 0.740128 | -0.0902374 |
| Proxy episode duration (s) | 0.832194 | 2.15485 | -1.32266 |
| Joint-center penetration fraction (fraction) | 0.0346267 | 0 | 0.0346267 |

FID **0.63284**; R-Precision 0.48042/0.67728/0.77711; matching distance 3.35499; diversity 10.23661; CLIP alignment 0.63160.

Contact coverage/duration and foot sliding are geometric proxies from joint positions, not HumanML3D contact labels.

Against the other 100-update continuations from the same physical checkpoint, the aggregate quality/physical results are close; the D arm is not a stage-matched vanilla MARDM baseline. See `comparison_summary.csv` and the source-clustered paired files for the complete table.
