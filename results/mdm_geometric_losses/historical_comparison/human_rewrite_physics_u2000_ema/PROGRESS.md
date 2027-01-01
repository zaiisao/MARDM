# Human-rewrite PhysMARD update-2,000 full-panel evaluation — complete

Checkpoint `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`, EMA, update 2,000 in a separate human-rewrite physics trajectory initialized from z0u_A update 12,000 (~14,000 cumulative exposures). This is not 2,000 updates from scratch and is distinct from historical-optimizer B_physics.

Evaluation covered all **4,648/4,648** HumanML3D test entries with no duplicated or omitted dataset indices. Settings: native contact-conditioned DDPM, deployment contact prior, MAR18, CFG4.5, temperature1, 50 token steps, seed3407, retrieval groups32. Elapsed evaluator wall time: **991.3s**; pooled FID was calculated once from all samples.

| Metric | Generated | Ground truth | Difference |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3600 | 0.3250 | 0.0351 |
| Root path (m) | 2.3640 | 2.1591 | 0.2049 |
| Joint velocity (m/s) | 0.5171 | 0.4397 | 0.0774 |
| Joint acceleration (m/s²) | 3.7702 | 2.7637 | 1.0065 |
| Jerk RMS (m/s³) | 117.176 | 82.264 | 34.912 |
| Foot sliding proxy speed (m/s) | 0.2854 | 0.1250 | 0.1605 |
| Geometric contact proxy fraction | 0.6761 | 0.7401 | -0.0640 |
| Proxy episode duration (s) | 0.7415 | 2.1549 | -1.4133 |
| Joint-center penetration fraction | 0.0296 | 0.0000 | 0.0296 |

FID: **0.7457**; R-Precision top1/2/3: 0.4587/0.6607/0.7648; matching distance 3.4313; diversity 10.0601; CLIP 0.6282.

The contact fraction, proxy duration, and foot sliding are geometric proxies, not measurements against actual contact labels. See `summary.json`, `evaluation_manifest.json`, `per_motion.csv`, and source-cluster paired tables for full results.
