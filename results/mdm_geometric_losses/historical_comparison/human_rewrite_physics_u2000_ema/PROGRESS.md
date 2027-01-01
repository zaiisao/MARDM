# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update 2,000, EMA. Distinct human-rewrite trajectory; about 14,000 cumulative exposure from z0u_A update12,000. Protocol: 4,648 HumanML3D test entries, seed3407, MAR18, CFG4.5, T=1, native DDPM 50 steps, deployment prior, 67-feature normalizer.

As of 2027-01-01T09:35:01+09:00, physical scores cover **1,920/4,648 (41.31%)**; FID pending.

| Metric | Generated | Ground truth |
|---|---:|---:|
| Root speed (m/s) | 0.3658 | 0.3339 |
| Root path (m) | 2.3912 | 2.2302 |
| Joint velocity (m/s) | 0.5286 | 0.4513 |
| Joint acceleration (m/s²) | 3.8922 | 2.8354 |
| Jerk RMS (m/s³) | 120.6378 | 84.6104 |
| Foot sliding proxy (m/s) | 0.2955 | 0.1274 |
| Geometric contact proxy fraction | 0.6662 | 0.7315 |
| Geometric contact episode duration (s) | 0.6818 | 2.0106 |
| Joint-center penetration fraction | 0.0292 | 0.0000 |

Contact and sliding are geometric proxies, not contact labels. Paired tables match common indices and cluster crop/caption variants by underlying HumanML3D motion ID.
