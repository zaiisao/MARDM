# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base). Evaluation uses the matched 4,648-entry panel, seed 3407, MAR18, CFG4.5, temperature1, native contact-conditioned DDPM50 and deployment prior.

Physical scoring currently covers **384/4,648 (8.26%)**. This is a preliminary prefix of the deterministic retrieval-group ordering, so the displayed sample means are not a final full-panel estimate. Global FID and retrieval metrics are pending until all shards finish.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3848 |
| Root path (m) | 2.5747 |
| Joint velocity (m/s) | 0.5467 |
| Joint acceleration (m/s²) | 4.1564 |
| Jerk RMS (m/s³) | 135.96 |
| Foot sliding geometric proxy (m/s) | 0.2869 |
| Geometric contact proxy fraction | 0.6542 |
| Joint-center penetration fraction | 0.0380 |

Contact and sliding values are geometric proxies, not ground-truth contact labels. More details and per-motion rows are in `summary.json` and `per_motion.csv`.
