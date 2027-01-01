# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update2,000, EMA. Separate mature human-rewrite trajectory (~14,000 cumulative updates from z0u_A update12,000). Full test-panel protocol: 4,648 caption entries; seed3407, MAR18, CFG4.5, temperature1; native DDPM 50 steps; deployment prior; checkpoint-compatible 67-feature normalizer.

As of 2027-01-01T09:36:43+09:00, physical metrics cover **2,304/4,648 (49.57%)**. FID pending.

| Metric | Generated | Ground truth |
|---|---:|---:|
| Root speed (m/s) | 0.3682 | 0.3334 |
| Root path (m) | 2.4002 | 2.2098 |
| Joint velocity (m/s) | 0.5285 | 0.4492 |
| Joint acceleration (m/s²) | 3.8702 | 2.8262 |
| Jerk RMS (m/s³) | 119.8386 | 84.7549 |
| Foot sliding proxy (m/s) | 0.2944 | 0.1250 |
| Geometric contact proxy fraction | 0.6694 | 0.7361 |
| Geometric contact episode duration (s) | 0.6963 | 2.0692 |
| Joint-center penetration fraction | 0.0293 | 0.0000 |

Contact and sliding are geometric proxies, not contact labels. Paired tables match common dataset indices and cluster caption/crop variants by underlying motion ID.
