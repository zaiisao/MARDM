# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base).

Physical scoring: **3840/4,648 (82.62%)**; FID and retrieval wait for the global embedding aggregation.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3886 |
| Root path (m) | 2.5533 |
| Joint velocity (m/s) | 0.5515 |
| Joint acceleration (m/s²) | 4.1627 |
| Jerk RMS (m/s³) | 135.57 |
| Foot sliding geometric proxy (m/s) | 0.2834 |
| Geometric contact proxy fraction | 0.6466 |
| Joint-center penetration fraction | 0.0337 |

Contact/sliding are geometric proxies, not contact labels.
