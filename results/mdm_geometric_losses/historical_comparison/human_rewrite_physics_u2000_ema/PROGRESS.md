# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, global update 2,000, EMA; separate human-rewrite trajectory (~14,000 cumulative exposures). Protocol: 4,648 HumanML3D test entries, seed3407, MAR18, CFG4.5, T=1, native DDPM50, deployment prior, checkpoint-compatible 67-feature normalizer.

As of 2027-01-01T09:39:06+09:00, physical scoring covers **3,072/4,648 (66.09%)**. FID pending.

| Metric | Generated | GT same scored set |
|---|---:|---:|
| Root speed (m/s) | 0.3619 | 0.3278 |
| Root path (m) | 2.3701 | 2.1794 |
| Joint velocity (m/s) | 0.5212 | 0.4431 |
| Joint acceleration (m/s²) | 3.8173 | 2.7987 |
| Jerk RMS (m/s³) | 118.6695 | 84.1440 |
| Foot slide proxy (m/s) | 0.2915 | 0.1249 |
| Contact proxy fraction | 0.6741 | 0.7385 |
| Proxy episode duration (s) | 0.7097 | 2.1005 |
| Joint-center penetration fraction | 0.0292 | 0.0000 |

Contact and sliding values are geometric proxies. Paired intervals cluster caption/crop variants by underlying motion ID.
