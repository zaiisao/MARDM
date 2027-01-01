# Five-objective continuation C — evaluation in progress

Checkpoint `6947d8ee258a122a8e4cef7c85b342b1493c29d8a5ad89c89f88eec0cf6bdaae`, EMA, global update 2,100; 100 arithmetic-correction continuation updates from B_physics u2000 (~14,100 cumulative from the 12k base).

Physical scoring: **1536/4,648 (33.05%)**; FID/retrieval await global embedding aggregation.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3888 |
| Root path (m) | 2.5613 |
| Joint velocity (m/s) | 0.5558 |
| Joint acceleration (m/s²) | 4.2674 |
| Jerk RMS (m/s³) | 139.19 |
| Foot sliding geometric proxy (m/s) | 0.2862 |
| Geometric contact proxy fraction | 0.6413 |
| Joint-center penetration fraction | 0.0341 |

Contact/sliding are geometric proxies, not labels.
