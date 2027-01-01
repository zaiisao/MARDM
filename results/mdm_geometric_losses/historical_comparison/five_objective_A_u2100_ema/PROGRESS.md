# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base). Evaluation uses the matched 4,648-entry panel, seed 3407, MAR18, CFG4.5, temperature1, native contact-conditioned DDPM50 and deployment prior.

Physical scoring currently covers **1536/4,648 (33.05%)**. These are the first 48 of 146 deterministic retrieval groups, so means are preliminary. Global FID and retrieval metrics are pending.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3888 |
| Root path (m) | 2.5607 |
| Joint velocity (m/s) | 0.5558 |
| Joint acceleration (m/s²) | 4.2671 |
| Jerk RMS (m/s³) | 139.26 |
| Foot sliding geometric proxy (m/s) | 0.2868 |
| Geometric contact proxy fraction | 0.6416 |
| Joint-center penetration fraction | 0.0341 |

Contact and sliding values are geometric proxies, not ground-truth contact labels. Full per-motion rows are in `per_motion.csv`.
