# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base). Evaluation uses the matched 4,648-entry panel.

Physical scoring: **2688/4,648 (57.83%)**, first 84 of 146 retrieval groups. Means are preliminary. Global FID and retrieval metrics are pending.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3899 |
| Root path (m) | 2.5525 |
| Joint velocity (m/s) | 0.5534 |
| Joint acceleration (m/s²) | 4.1957 |
| Jerk RMS (m/s³) | 136.35 |
| Foot sliding geometric proxy (m/s) | 0.2855 |
| Geometric contact proxy fraction | 0.6468 |
| Joint-center penetration fraction | 0.0349 |

Contact/sliding are geometric proxies, not contact labels.
