# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update2,000, EMA; distinct human-rewrite trajectory (~14k cumulative). Test panel 4,648; seed3407, MAR18, CFG4.5, temperature1, native DDPM50, deployment prior, 67-feature normalizer.

As of 2027-01-01T09:44:06+09:00, physical scoring covers **3,968/4,648 (85.37%)**; global FID is pending.

| Metric | Generated | GT |
|---|---:|---:|
| Root speed (m/s) | 0.3622 | 0.3282 |
| Root path (m) | 2.3789 | 2.1856 |
| Joint velocity (m/s) | 0.5203 | 0.4429 |
| Joint acceleration (m/s²) | 3.7980 | 2.7729 |
| Jerk RMS (m/s³) | 118.4527 | 82.6374 |
| Foot slide proxy (m/s) | 0.2878 | 0.1244 |
| Contact proxy fraction | 0.6730 | 0.7364 |
| Proxy episode duration (s) | 0.7163 | 2.1018 |
| Joint-center penetration fraction | 0.0290 | 0.0000 |

Contact/sliding measures are geometric proxies; paired intervals cluster caption/crop variants by source motion ID.
