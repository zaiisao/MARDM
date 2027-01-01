# Human-rewrite physics checkpoint evaluation (in progress)

Checkpoint SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf6f98426c8927fa8`, update2,000, EMA; distinct human-rewrite trajectory at about14k cumulative exposures. Protocol: test panel4,648, seed3407, MAR18, CFG4.5, temp1, native DDPM50, deployment prior, 67-feature normalizer.

As of 2027-01-01T09:37:38+09:00, physical rows: **2,688/4,648 (57.83%)**. FID pending.

| Metric | Generated | GT |
|---|---:|---:|
| Root speed m/s | 0.3648 | 0.3318 |
| Path m | 2.3935 | 2.2067 |
| Joint velocity m/s | 0.5237 | 0.4465 |
| Joint acceleration m/s² | 3.8232 | 2.8058 |
| Jerk RMS m/s³ | 118.4093 | 83.8454 |
| Foot slide proxy m/s | 0.2930 | 0.1259 |
| Contact proxy fraction | 0.6722 | 0.7372 |
| Proxy episode duration s | 0.7027 | 2.0893 |
| Joint-center penetration fraction | 0.0293 | 0.0000 |

Contact and sliding are geometric proxies. Paired intervals cluster caption/crop rows by underlying motion ID.
