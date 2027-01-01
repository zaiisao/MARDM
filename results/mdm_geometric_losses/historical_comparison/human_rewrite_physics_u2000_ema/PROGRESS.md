# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`, global update 2,000, EMA. This is a distinct human-rewrite trajectory from B_physics with about 14,000 cumulative exposure from z0u_A update 12,000.

Protocol: full HumanML3D test caption panel (4,648 entries), seed3407, MAR18, CFG4.5, temperature1, native DDPM 50 token steps, frozen text-conditioned deployment prior. Checkpoint-compatible 67-feature normalizer. GPU0 training untouched; GPUs1–3 run inference.

As of 2027-01-01T09:31:03+09:00, physical scores cover **768/4,648 (16.52%)**. FID pending.

| Metric | Generated | Ground truth (same scored entries) |
|---|---:|---:|
| Root speed (m/s) | 0.3727 | 0.3290 |
| Root path (m) | 2.4878 | 2.2487 |
| Joint velocity (m/s) | 0.5374 | 0.4492 |
| Joint acceleration (m/s²) | 3.9857 | 2.8438 |
| Jerk RMS (m/s³) | 124.5617 | 85.0687 |
| Foot sliding proxy (m/s) | 0.3018 | 0.1276 |
| Geometric contact proxy fraction | 0.6643 | 0.7305 |
| Geometric contact episode duration (s) | 0.6715 | 2.0731 |
| Joint-center penetration fraction | 0.0286 | 0.0000 |

Contact and sliding values are geometric proxies, not contact-label measurements. Pair tables match common dataset indices and bootstrap underlying motion sources (caption/crop variants clustered by source ID). Partial values are not final full-panel estimates.
