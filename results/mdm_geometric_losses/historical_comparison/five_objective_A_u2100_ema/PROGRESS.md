# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base).

Physical scoring: **3456/4,648 (74.35%)**; incremental values are not final. Global FID and retrieval metrics are pending.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3895 |
| Root path (m) | 2.5522 |
| Joint velocity (m/s) | 0.5523 |
| Joint acceleration (m/s²) | 4.1745 |
| Jerk RMS (m/s³) | 135.52 |
| Foot sliding geometric proxy (m/s) | 0.2846 |
| Geometric contact proxy fraction | 0.6471 |
| Joint-center penetration fraction | 0.0341 |

Contact/sliding are geometric proxies, not contact labels.
