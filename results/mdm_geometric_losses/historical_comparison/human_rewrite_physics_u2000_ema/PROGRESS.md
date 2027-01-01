# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update2,000, EMA; separate human-rewrite trajectory (~14k cumulative exposure). Protocol: 4,648 HumanML3D test entries, seed3407, MAR18, CFG4.5, T=1, native DDPM50, deployment prior, 67-feature normalizer.

As of 2027-01-01T09:40:36+09:00, physical scoring covers **3,456/4,648 (74.35%)**; FID pending.

| Metric | Generated | GT |
|---|---:|---:|
| Root speed (m/s) | 0.3636 | 0.3294 |
| Root path (m) | 2.3822 | 2.1932 |
| Joint velocity (m/s) | 0.5220 | 0.4440 |
| Joint acceleration (m/s²) | 3.8089 | 2.7888 |
| Jerk RMS (m/s³) | 118.3710 | 83.5584 |
| Foot slide proxy (m/s) | 0.2902 | 0.1245 |
| Contact proxy fraction | 0.6736 | 0.7361 |
| Proxy episode duration (s) | 0.7198 | 2.0829 |
| Joint-center penetration fraction | 0.0292 | 0.0000 |

Contact and sliding values are geometric proxies; the paired tables cluster caption/crop variants by motion ID.
