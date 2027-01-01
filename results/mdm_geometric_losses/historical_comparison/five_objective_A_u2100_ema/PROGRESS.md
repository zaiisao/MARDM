# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base). Evaluation protocol matches the other full-panel comparisons.

Physical scoring: **2304/4,648 (49.57%)**, first 72 of 146 retrieval groups. Means are preliminary. Global FID and retrieval metrics are pending.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3930 |
| Root path (m) | 2.5581 |
| Joint velocity (m/s) | 0.5585 |
| Joint acceleration (m/s²) | 4.2555 |
| Jerk RMS (m/s³) | 138.47 |
| Foot sliding geometric proxy (m/s) | 0.2859 |
| Geometric contact proxy fraction | 0.6441 |
| Joint-center penetration fraction | 0.0350 |

Contact/sliding are geometric proxies, not contact labels.
