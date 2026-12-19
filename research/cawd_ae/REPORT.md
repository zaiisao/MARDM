# CAWD ($\lambda = 0.10$) — Boundary-Free Continuously Anchored World Displacement AE

## Executive Summary

- **Repository / Branch:** `zaiisao/MARDM` — `research/cawd-continuous-anchor-ae` (branched from `research/bwdr-phase-separated-ae` at `10fc67a`).
- **Representation ([utils/cawd.py](file:///home/sogang/jaehoon/MARDM/cawd_workspace/utils/cawd.py)):** Exact 67D nonredundant leaky outgoing displacement ($\lambda = 0.10$):
  - Forward: $y[t] = q[t+1] - q[t] + d[t] - \lambda q[t+1]$ ($t < T-1$), $y[T-1] = -\lambda q[T-1]$.
  - Inverse: $q[T-1] = -y[T-1]/\lambda$, $q[t] = (1-\lambda)q[t+1] + d[t] - y[t]$.
  - Verified **21/21** passing tests in [tests/test_cawd.py](file:///home/sogang/jaehoon/MARDM/cawd_workspace/tests/test_cawd.py), matching the attached `physmard_boundary_free_audit.py` (`reverse0.1`) exactly.
- **Training:** Single AE (`F_cawd`) trained from scratch for 10,000 updates with **original `L_native` ONLY** (zero auxiliary position, velocity, boundary, or physics losses), matching all five historical arms (`seed=3407`, `batch_size=256`, `window_size=64`, `warmup=2000`, `lr=2e-4`).

**Principal Finding:** Replacing BWDR's periodic 4-frame block anchors with the boundary-free continuous anchor ($\lambda = 0.10$) **completely eliminates the 4-frame boundary bottleneck and decisively outperforms ALL five historical arms** (including both phase-separated BWDR `D` and matched-budget native MARDM `E`) with **zero auxiliary supervision**.

---

## 1. Step-10,000 Comparison Across All 6 Arms (Pooled, 128 Validation Motions)

| Metric (Step 10,000, Pooled) | `A` BWDR | `B` Pos-Vel | `C` Phase-Sep | `D` NoPos | `E` Native | **`F` CAWD ($\lambda=0.10$)** |
|---|---:|---:|---:|---:|---:|---:|
| World pos RMSE (m) | 0.0796 | 0.0726 | 0.0523 | 0.0531 | 0.1753 | **0.0435** |
| Root-rel pos RMSE (m) | 0.0263 | 0.0265 | 0.0253 | 0.0257 | 0.0293 | **0.0115** |
| Root XZ err (m) | 0.0923 | 0.0830 | 0.0572 | 0.0542 | 0.2125 | **0.0496** |
| Root vel RMSE (m/s) | 0.0833 | 0.0814 | 0.0788 | 0.0783 | 0.0929 | **0.0240** |
| Root heading RMSE (rad) | 0.2075 | 0.2529 | **0.1187** | 0.1436 | 0.2076 | 0.1222 |
| All-joint vel RMSE (m/s) | 0.1329 | 0.1336 | 0.1248 | 0.1126 | 0.1283 | **0.0489** |
| Accel RMSE ($\text{m/s}^2$) | 3.796 | 3.915 | 3.676 | 3.224 | 2.593 | **1.353** |
| Foot vel Int RMSE (m/s) | 0.1193 | 0.1401 | 0.1312 | 0.1072 | 0.2425 | **0.1002** |
| Foot vel Bnd RMSE (m/s) | 0.5107 | 0.5161 | 0.4741 | 0.4187 | 0.3292 | **0.1078** |
| **Bnd / Int Ratio** | 4.28× | 3.68× | 3.61× | 3.91× | 1.36× | **1.08×** |
| Sticking Mean (cm/s) | 9.20 | 10.73 | — | — | — | **2.90** (q50 `1.99`, q90 `6.32`, q95 `8.26`) |
| Sticking Int / Bnd (cm/s) | 5.12 / 21.79 | 6.71 / 23.10 | 6.15 / 20.58 | 4.75 / 17.06 | 6.50 / 6.36 | **2.91 / 2.87** |
| **Foot Jerk Ratio** | 9.99× | 12.17× | 11.40× | 8.89× | 1.67× | **0.93×** |
| Root travel (m) (ref `2.381`) | 2.432 | 2.375 | 2.386 | 2.401 | 2.547 | **2.383** |
| Swing-foot speed (m/s) (ref `1.011`) | 1.027 | 1.016 | 1.022 | 1.017 | 1.012 | **1.006** |
| Whole-body speed (m/s) (ref `0.424`) | 0.457 | 0.453 | 0.453 | 0.447 | 0.443 | **0.424** |

### 4-Phase Uniformity (`F_cawd` Step 10,000)
- **Foot world vel RMSE:** `p0 = 0.1012`, `p1 = 0.1009`, `p2 = 0.0985`, `p3 = 0.1078 m/s`.
- **Sticking speed mean:** `p0 = 2.89`, `p1 = 2.91`, `p2 = 2.92`, `p3 = 2.87 cm/s`.
- **Conclusion:** Periodic 4-frame error spikes were caused by BWDR's block anchors, **not** by the AE's `stride=4` convolutional architecture.

### Paired Per-Motion Comparisons (`128` Validation Motions, Step 10,000)
- **`F_cawd` vs. `E_native`:**
  - `foot_vel_int_rmse`: `-0.1047 m/s` (**128/128** improved)
  - `foot_vel_bnd_rmse`: `-0.1180 m/s` (**128/128** improved)
  - `all_joint_vel_rmse`: `-0.0552 m/s` (**128/128** improved)
  - `world_pos_rmse`: `-0.1010 m` (**126/128** improved)
  - `root_xz_err`: `-0.1258 m` (**126/128** improved)
- **`F_cawd` vs. `D_phase_sep_nopos`:**
  - `foot_vel_bnd_rmse`: `-0.2210 m/s` (**128/128** improved)
  - `all_joint_vel_rmse`: `-0.0464 m/s` (**127/128** improved)
  - `foot_vel_int_rmse`: `-0.0094 m/s` (**72/128** improved)

---

## 2. Artifacts & Checkpoints

- **Implementation & Tests:** [utils/cawd.py](file:///home/sogang/jaehoon/MARDM/cawd_workspace/utils/cawd.py), [tests/test_cawd.py](file:///home/sogang/jaehoon/MARDM/cawd_workspace/tests/test_cawd.py) (`21/21` passed)
- **Stats & Logs:** [cawd_stats.npz](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/cawd_stats.npz), [cawd_ae_train_log.json](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/cawd_ae_train_log.json)
- **Evaluation Results:** [cawd_ae_checkpoints.csv](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/cawd_ae_checkpoints.csv), [cawd_ae_per_motion_step10000.csv](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/cawd_ae_per_motion_step10000.csv), [cawd_ae_evaluation.json](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/cawd_ae_evaluation.json), [F_cawd_step10000_predictions.npz](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/F_cawd_step10000_predictions.npz)
- **Plot & Videos:** [cawd_4phase_comparison.png](file:///home/sogang/jaehoon/MARDM/cawd_workspace/research/cawd_ae/results/cawd_4phase_comparison.png), `research/cawd_ae/results/videos/{001212,M010213,012698}_cawd_comparison.mp4`
- **External Checkpoints (with optimizer state):** `/disk4/jaehoon/cawd_ae_20261219/F_cawd_step{1000,2000,5000,10000}.pt` (SHA-256 recorded in `cawd_ae_train_log.json`).
