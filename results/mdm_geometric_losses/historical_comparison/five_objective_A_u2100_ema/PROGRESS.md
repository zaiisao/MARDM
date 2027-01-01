# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base).

Physical scoring: **4224/4,648 (90.88%)**. Values remain incremental until the full panel and pooled FID complete.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3870 |
| Root path (m) | 2.5363 |
| Joint velocity (m/s) | 0.5490 |
| Joint acceleration (m/s²) | 4.1435 |
| Jerk RMS (m/s³) | 134.91 |
| Foot sliding geometric proxy (m/s) | 0.2826 |
| Geometric contact proxy fraction | 0.6491 |
| Joint-center penetration fraction | 0.0343 |

Contact/sliding are geometric proxies, not contact labels.
