# Five-objective continuation A — evaluation in progress

Checkpoint SHA-256 `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, global update 2,100 after 100 ordinary AdamW continuation updates from historical B_physics update 2,000 (~14,100 cumulative from the 12k base). Evaluation uses the matched 4,648-entry panel.

Physical scoring: **3072/4,648 (66.09%)**, first 96 of 146 retrieval groups. Means are preliminary. Global FID and retrieval metrics are pending.

| Metric | Partial generated mean |
|---|---:|
| Root horizontal speed (m/s) | 0.3868 |
| Root path (m) | 2.5306 |
| Joint velocity (m/s) | 0.5507 |
| Joint acceleration (m/s²) | 4.1859 |
| Jerk RMS (m/s³) | 136.24 |
| Foot sliding geometric proxy (m/s) | 0.2855 |
| Geometric contact proxy fraction | 0.6490 |
| Joint-center penetration fraction | 0.0342 |

Contact/sliding are geometric proxies, not contact labels.
