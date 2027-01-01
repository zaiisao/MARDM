# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update2,000, EMA; distinct human-rewrite trajectory (~14k cumulative exposure). Protocol: HumanML3D test panel, 4,648 entries, seed3407, MAR18, CFG4.5, temp1, native DDPM50, deployment prior, 67-feature normalizer.

As of 2027-01-01T09:41:57+09:00, physical scoring covers **3,840/4,648 (82.62%)**; FID pending.

| Metric | Generated | GT |
|---|---:|---:|
| Root speed (m/s) | 0.3624 | 0.3279 |
| Root path (m) | 2.3816 | 2.1851 |
| Joint velocity (m/s) | 0.5207 | 0.4426 |
| Joint acceleration (m/s²) | 3.7992 | 2.7709 |
| Jerk RMS (m/s³) | 118.5181 | 82.6321 |
| Foot slide proxy (m/s) | 0.2884 | 0.1242 |
| Contact proxy fraction | 0.6732 | 0.7366 |
| Proxy episode duration (s) | 0.7182 | 2.1012 |
| Joint-center penetration fraction | 0.0288 | 0.0000 |

Contact/sliding are geometric proxies, not contact labels. Paired tables cluster caption/crop variants by underlying motion ID.
