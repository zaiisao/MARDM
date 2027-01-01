# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base). Evaluation uses the matched 4,648-entry panel, seed 3407, MAR18, CFG4.5, temperature1, native contact-conditioned DDPM50 and deployment prior.

Physical scoring currently covers **768/4,648 (16.52%)**. This is the prefix of deterministic retrieval-group order, so means are preliminary and not a full-panel estimate. Global FID and retrieval metrics are pending until all shards finish.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3926 |
| Root path (m) | 2.6163 |
| Joint velocity (m/s) | 0.5603 |
| Joint acceleration (m/s²) | 4.3393 |
| Jerk RMS (m/s³) | 142.07 |
| Foot sliding geometric proxy (m/s) | 0.2851 |
| Geometric contact proxy fraction | 0.6419 |
| Joint-center penetration fraction | 0.0346 |

Contact and sliding values are geometric proxies, not ground-truth contact labels. Full per-motion rows are in `per_motion.csv`.
