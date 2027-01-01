# Five-objective continuation A — full-panel evaluation complete

Checkpoint `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, EMA, update 2,100 after 100 ordinary AdamW updates from historical B_physics update 2,000 (~14,100 cumulative from z0u_A update12k). Protocol: 4,648 HumanML3D caption-expanded test entries, seed3407, MAR18, CFG4.5, temperature1, native contact-conditioned DDPM50, deployment prior, retrieval groups32. GPU1–3; evaluator wall 991.5s; GPU0 training was untouched. The global metrics below were calculated once from pooled embeddings.

| Metric | Generated | Ground truth | Difference |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3850 | 0.3250 | 0.0600 |
| Root path (m) | 2.5270 | 2.1591 | 0.3679 |
| Joint velocity (m/s) | 0.5470 | 0.4397 | 0.1073 |
| Joint acceleration (m/s²) | 4.1271 | 2.7637 | 1.3634 |
| Jerk RMS (m/s³) | 133.98 | 82.26 | 51.72 |
| Foot sliding proxy speed (m/s) | 0.2807 | 0.1250 | 0.1558 |
| Geometric contact proxy fraction | 0.6499 | 0.7401 | -0.0902 |
| Proxy episode duration (s) | 0.8339 | 2.1549 | -1.3210 |
| Joint-center penetration fraction | 0.0346 | 0.0000 | 0.0346 |

FID **0.6318**; R-Precision 0.4796/0.6771/0.7775; matching distance 3.3548; diversity 10.2355; CLIP 0.6316.

Full per-motion data and paired source-cluster tables are included. Contact and sliding values are geometric proxies, not contact-label measurements.
