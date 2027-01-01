# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint SHA-256: `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`, global update 2,000, EMA. This is a distinct mature-human-rewrite trajectory from B_physics, with about 14,000 cumulative exposure from z0u_A at update 12,000.

Protocol: 4,648 HumanML3D test caption entries, seed 3407, MAR18, CFG4.5, temperature1, native DDPM 50 token steps, deployment prior (not oracle labels). Checkpoint-compatible 67-feature normalizer. GPU0 training untouched; evaluation GPUs1–3.

As of 2027-01-01T09:29:49+09:00, physical scoring covers **384/4,648 (8.26%)**. FID remains pending. These early values are partial, not final checkpoint estimates.

| Metric | Generated | Ground truth, same partial entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3628 | 0.3264 |
| Root path length (m) | 2.4266 | 2.2807 |
| Mean joint velocity (m/s) | 0.5239 | 0.4433 |
| Mean joint acceleration (m/s²) | 3.8849 | 2.7315 |
| Joint jerk RMS (m/s³) | 122.6157 | 80.6388 |
| Foot sliding proxy speed (m/s) | 0.2986 | 0.1208 |
| Geometric contact proxy fraction | 0.6752 | 0.7452 |
| Geometric contact proxy episode duration (s) | 0.7313 | 2.2354 |
| Joint-center penetration fraction | 0.0304 | 0.0000 |

The sliding and contact measures are geometric proxies, not contact labels. Per-motion rows are merged by dataset index; paired tables match the available indices and cluster caption/crop variants by underlying motion ID.
