# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`, update 2,000, EMA. Distinct mature human-rewrite trajectory, about 14,000 cumulative exposures from z0u_A update12,000. Protocol: 4,648 HumanML3D test caption entries, seed3407, MAR18, CFG4.5, T=1, native DDPM 50 token steps, text-conditioned deployment prior; checkpoint-compatible 67-feature normalizer. GPU0 training untouched.

As of 2027-01-01T09:32:54+09:00, physical metrics cover **1,152/4,648 (24.78%)**. FID pending.

| Metric | Generated | Ground truth (same partial entries) |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3683 | 0.3308 |
| Root path length (m) | 2.4331 | 2.2253 |
| Mean joint velocity (m/s) | 0.5335 | 0.4510 |
| Mean joint acceleration (m/s²) | 3.9679 | 2.8770 |
| Joint jerk RMS (m/s³) | 123.7463 | 86.3084 |
| Foot sliding proxy (m/s) | 0.2988 | 0.1262 |
| Geometric contact proxy fraction | 0.6601 | 0.7263 |
| Geometric contact proxy episode duration (s) | 0.6869 | 2.0069 |
| Joint-center penetration fraction | 0.0278 | 0.0000 |

Contact and sliding are geometric proxies, not contact labels. Paired tables match common indices and source-cluster caption/crop variants by HumanML3D ID; they are partial.
