# Five-objective continuation C — full-panel evaluation complete

Checkpoint `6947d8ee258a122a8e4cef7c85b342b1493c29d8a5ad89c89f88eec0cf6bdaae`, EMA, update 2,100 after 100 arithmetic-averaging updates from historical B_physics update 2,000 (~14,100 cumulative from z0u_A update12k). Same 4,648-entry test panel, seed3407, MAR18, CFG4.5, temperature1, native contact-conditioned DDPM50, deployment prior and retrieval groups32. Evaluator wall time 997.0s on GPUs1–3; GPU0 training remained untouched.

| Metric | Generated | Ground truth | Difference |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3850 | 0.3250 | 0.0601 |
| Root path (m) | 2.5276 | 2.1591 | 0.3685 |
| Joint velocity (m/s) | 0.5471 | 0.4397 | 0.1074 |
| Joint acceleration (m/s²) | 4.1279 | 2.7637 | 1.3642 |
| Jerk RMS (m/s³) | 133.96 | 82.26 | 51.69 |
| Foot sliding proxy speed (m/s) | 0.2808 | 0.1250 | 0.1559 |
| Geometric contact proxy fraction | 0.6498 | 0.7401 | -0.0903 |
| Proxy episode duration (s) | 0.8328 | 2.1549 | -1.3220 |
| Joint-center penetration fraction | 0.0346 | 0.0000 | 0.0346 |

FID **0.6321**; R-Precision 0.4809/0.6779/0.7782; matching distance 3.3542; diversity 10.2360; CLIP 0.6315. Contact and sliding results are geometric proxies, not contact labels.
