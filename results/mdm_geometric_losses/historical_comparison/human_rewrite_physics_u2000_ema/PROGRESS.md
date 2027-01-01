# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update 2,000, EMA. Distinct human-rewrite trajectory, about 14,000 cumulative exposure from z0u_A update12,000. Protocol: full HumanML3D test panel, seed3407, MAR18, CFG4.5, T=1, native DDPM 50 steps, deployment prior. Correct 67-feature normalizer. GPU0 training untouched.

As of 2027-01-01T09:33:52+09:00, physical metrics cover **1,536/4,648 (33.05%)**; FID pending.

| Metric | Generated | Ground truth |
|---|---:|---:|
| Root speed (m/s) | 0.3684 | 0.3339 |
| Root path (m) | 2.4278 | 2.2461 |
| Joint velocity (m/s) | 0.5310 | 0.4522 |
| Joint acceleration (m/s²) | 3.8900 | 2.8338 |
| Jerk RMS (m/s³) | 120.7503 | 84.3385 |
| Foot sliding proxy (m/s) | 0.2987 | 0.1281 |
| Geometric contact proxy fraction | 0.6644 | 0.7288 |
| Geometric contact episode duration (s) | 0.6833 | 1.9974 |
| Joint-center penetration fraction | 0.0282 | 0.0000 |

Contact and sliding are geometric proxies, not contact labels. Paired tables match dataset indices and cluster caption/crop variants by underlying motion ID.
