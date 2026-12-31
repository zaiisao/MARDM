# Physical panel comparison: latest saved EMA checkpoint

All three checkpoints were evaluated on the same 256-prompt panel with the panel's paired generation seeds, 18 sampler steps, CFG 4.5, and temperature 1.0. Values below are source-balanced means over 256 motions. Percentages are relative changes of update 31,406 against the indicated checkpoint.

| Metric | Update 31,406 | Update 8,809 | Vanilla MARDM 191,500 | vs 8,809 | vs vanilla |
|---|---:|---:|---:|---:|---:|
| Root horizontal speed (m/s) | 0.5662 | 0.4386 | 0.5329 | +29.1% | +6.2% |
| Root horizontal path (m) | 4.0358 | 3.1366 | 3.4908 | +28.7% | +15.6% |
| Joint velocity mean (m/s) | 0.9021 | 0.9435 | 0.7713 | -4.4% | +17.0% |
| Joint acceleration mean (m/s²) | 12.3035 | 19.4871 | 5.9002 | -36.9% | +108.5% |
| Jitter: joint jerk RMS (m/s³) | 495.8215 | 778.6036 | 168.5813 | -36.3% | +194.1% |
| Foot sliding proxy speed (m/s) | 0.7827 | 1.0494 | 0.3379 | -25.4% | +131.6% |
| Geometric contact proxy fraction | 0.2907 | 0.1074 | 0.5004 | +170.7% | -41.9% |
| Geometric contact proxy duration (s) | 0.0828 | 0.0606 | 0.4972 | +36.6% | -83.4% |
| Foot joint-center penetration fraction | 0.0238 | 0.0435 | 0.0122 | -45.3% | +94.8% |

The contact and sliding measures are proxies: candidate contact intervals are contiguous distal foot-joint (indices 10/11) intervals with height below 0.08 m and absolute vertical speed below 0.10 m/s. They are not ground-truth contact labels. Penetration is the fraction of ankle and distal-foot joint centers below the ground plane, not a mesh-level penetration volume. Jitter is defined here as RMS norm of the 20 Hz finite-difference jerk over all 22 recovered joints.

The additional joint velocity, acceleration, and jerk measures were computed from recovered world-space joints at 20 Hz. The extended update-8,809 run reproduces the previously saved root, path, sliding proxy, contact proxy, and penetration means exactly.

Checkpoint and decoded-tensor identities, full precision values, and file hashes are in `three_checkpoint_manifest.json` and `three_checkpoint_comparison.csv`. Per-motion matched measurements are in `three_checkpoint_per_motion_comparison.csv`. Compressed decoded motion tensors remain on the research server at the paths and hashes in the manifest.
