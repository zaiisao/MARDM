# Physical panel comparison: update 46,343 EMA

All checkpoints use the same 256-prompt panel, panel-paired generation seeds, 18 sampler steps, CFG 4.5, and temperature 1.0. Values are source-balanced means. Percent changes compare update 46,343 against update 8,809 and vanilla MARDM.

| Metric | Update 46,343 | Update 31,406 | Update 8,809 | Vanilla 191,500 | vs 8,809 | vs vanilla |
|---|---:|---:|---:|---:|---:|---:|
| Root horizontal speed (m/s) | 0.7718 | 0.5662 | 0.4386 | 0.5329 | +76.0% | +44.8% |
| Root horizontal path (m) | 5.5615 | 4.0358 | 3.1366 | 3.4908 | +77.3% | +59.3% |
| Joint velocity mean (m/s) | 1.1296 | 0.9021 | 0.9435 | 0.7713 | +19.7% | +46.5% |
| Joint acceleration mean (m/s²) | 13.9434 | 12.3035 | 19.4871 | 5.9002 | -28.4% | +136.3% |
| Jitter: joint jerk RMS (m/s³) | 569.4546 | 495.8215 | 778.6036 | 168.5813 | -26.9% | +237.8% |
| Foot sliding proxy speed (m/s) | 0.9006 | 0.7827 | 1.0494 | 0.3379 | -14.2% | +166.5% |
| Geometric contact proxy fraction | 0.2573 | 0.2907 | 0.1074 | 0.5004 | +139.5% | -48.6% |
| Geometric contact proxy duration (s) | 0.0853 | 0.0828 | 0.0606 | 0.4972 | +40.9% | -82.8% |
| Foot joint-center penetration fraction | 0.0249 | 0.0238 | 0.0435 | 0.0122 | -42.8% | +103.7% |

The contact and sliding measures are geometric proxies, not ground-truth contact labels. Candidate contact edges are contiguous distal foot-joint (indices 10/11) intervals with height below 0.08 m and absolute vertical speed below 0.10 m/s. Penetration is the fraction of ankle and distal-foot joint centers below the ground plane. Jitter is defined as RMS norm of the 20 Hz finite-difference jerk over all 22 recovered joints. Joint velocity and acceleration are mean vector norms over all recovered joints at 20 Hz.

The update-46,343 checkpoint SHA-256 is `ff88e33c6474efa7b93da85ec188ae123e807d195cb8107b12b80d68bab23acc`. The full four-checkpoint identities, motion archive paths and hashes are in `update_46343_manifest.json`; aggregate values are in `update_46343_comparison.csv`, and paired per-motion values are in `update_46343_per_motion_comparison.csv`. Generated motion tensors remain on the research server for offline analysis.
