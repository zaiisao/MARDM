# PhysMARD — BWDR Position–Velocity AE Reconstruction Recovery

## Executive Summary

- **Repository / Branch:** `zaiisao/MARDM` — `research/bwdr-position-velocity-ae` (branched from `research/blockwise-world-displacement` at `d55ec54`).
- **Objective Implemented ([utils/bwdr_losses.py](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/utils/bwdr_losses.py)):**
  - `L_total = L_native + 0.2732215 * L_position + 0.009281855 * L_displacement`
  - `L_position`: MSE of 22-joint world positions relative to per-frame horizontal root `(x, z)` (preserving vertical `y`), divided by `0.151263659**2`.
  - `L_displacement`: MSE of consecutive-frame 22-joint world displacements (m/frame, including all block boundaries), divided by `0.021623733**2`.
  - **Essential checks ([tests/test_bwdr_posvel_loss.py](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/tests/test_bwdr_posvel_loss.py)):** `101/101` tests passed across `test_bwdr.py` and `test_bwdr_posvel_loss.py` (zero loss when identical, isolated boundary error detection, finite gradients through decoder, nonzero velocity preservation, and padding invariance).
- **Controlled 10,000-Update Experiment (`128` held-out validation motions):**
  - **What improved in Arm B (`B_posvel_bwdr` vs `A_baseline_bwdr` at 10k):**
    - Pooled world-joint position RMSE improved from `0.0796 m` to **`0.0726 m`** (`-8.8%`; per-motion `0.0600 -> 0.0575 m`).
    - Pooled root XZ trajectory error improved from `0.0923 m` to **`0.0830 m`** (`-10.0%`; root 3D `0.0780 -> 0.0700 m`).
    - Anchor boundary error energy dropped by **19.0%** (`0.1947 -> 0.1578 m^2/s^2`), and boundary-to-interior ratio narrowed from `4.28×` to **`3.68×`** (`0.3846 -> 0.3704 m/s` per-motion boundary foot velocity RMSE).
    - Motion preservation remained faithful (`root_travel = 2.375 m` vs reference `2.381 m`; `swing_foot_speed = 1.016 m/s` vs reference `1.011 m/s`).
  - **What did NOT improve:**
    - Because `||∇(0.00928 * L_displacement)||` (`0.0106–0.0168`) remained ~15–25× smaller than `||∇(0.2732 * L_position)||` (`0.2077–0.2723`) and `||∇L_native||` (`0.2670–0.3450`) from step 5,000 to 10,000, Arm B traded off displacement accuracy (`disp_energy: 0.0630 -> 0.1027 m^2/s^2`; interior foot vel RMSE `0.1193 -> 0.1401 m/s`) for anchor/position accuracy.
    - As a result, pooled boundary foot velocity RMSE (`0.5161` vs `0.5107 m/s`) and boundary sticking speed (`23.10` vs `21.79 cm/s`) are **essentially tied** at 10,000 updates, and both BWDR arms still exhibit a ~3.7–4.3× boundary-to-interior error gap compared to the 50k-trained native AE (`0.0477 m/s` boundary, `1.87 cm/s` sticking).
  - **Recommendation:** Do **not** start diffusion training yet. Training longer (`2k -> 10k`) reduced boundary sticking by ~2× in both arms (`44.5 -> 21.8 cm/s`), and `L_position` + `L_displacement` reduced anchor energy by `19%`, but `W_DISPLACEMENT` (`0.00928`) is too weak relative to `L_position` and `L_native` in the late training regime to eliminate the displacement/boundary residual.

---

## 1. Checkpoint Progression (`1,000 -> 10,000` Updates, Pooled Metrics)

| Arm | Step | World Pos RMSE (m) | Root XZ Err (m) | Root Vel RMSE (m/s) | All-Joint Vel RMSE (m/s) | Foot Vel Int (m/s) | Foot Vel Bnd (m/s) | Bnd/Int Ratio | Stick Int / Bnd (cm/s) | Anchor / Disp / Root Energy ($\text{m}^2/\text{s}^2$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_baseline_bwdr` | 1,000 | 0.1308 | 0.1216 | 0.1674 | 0.3992 | 0.4222 | 1.5483 | 3.67× | 15.59 / 64.67 | 3.253 / 0.758 / 0.122 |
| `A_baseline_bwdr` | 2,000 | 0.1411 | 0.1570 | 0.1366 | 0.2790 | 0.2603 | 1.0757 | 4.13× | 9.85 / 44.47 | 1.146 / 0.273 / 0.089 |
| `A_baseline_bwdr` | 5,000 | 0.0810 | 0.0842 | 0.0947 | 0.1763 | 0.1630 | 0.6861 | 4.21× | 6.50 / 29.56 | 0.397 / 0.114 / 0.053 |
| `A_baseline_bwdr` | 10,000 | 0.0796 | 0.0923 | 0.0833 | **0.1329** | **0.1193** | **0.5107** | 4.28× | **5.12 / 21.79** | 0.195 / **0.063** / 0.052 |
| `B_posvel_bwdr` | 1,000 | **0.1074** | **0.0957** | **0.1395** | **0.3152** | 0.5011 | **1.1353** | **2.27×** | 17.18 / **56.49** | **2.016** / 1.067 / 0.119 |
| `B_posvel_bwdr` | 2,000 | 0.1497 | 0.1620 | 0.1355 | 0.2850 | 0.3039 | 1.1046 | **3.64×** | 12.08 / 50.27 | **1.050** / 0.435 / 0.103 |
| `B_posvel_bwdr` | 5,000 | **0.0666** | **0.0624** | 0.1019 | 0.1975 | 0.2002 | 0.7403 | **3.70×** | 9.20 / 33.90 | 0.398 / 0.217 / **0.048** |
| `B_posvel_bwdr` | 10,000 | **0.0726** | **0.0830** | **0.0814** | 0.1336 | 0.1401 | 0.5161 | **3.68×** | 6.71 / 23.10 | **0.158** / 0.103 / **0.050** |

*(Contextual reference from previous evaluation: 50k-trained `Ref_pretrained_native` AE achieved `world_pos_rmse = 0.0115 m`, `foot_vel_int = 0.0448 m/s`, `foot_vel_bnd = 0.0477 m/s`, `sticking_bnd = 1.87 cm/s`.)*

---

## 2. Step-10,000 Detailed Comparison: Pooled vs Per-Motion, Motion Preservation, & Gradient Norms

| Metric (Step 10,000) | `A_baseline_bwdr` (Pooled / Per-Motion Mean ± SD) | `B_posvel_bwdr` (Pooled / Per-Motion Mean ± SD) | Reference |
|---|---:|---:|---:|
| World pos RMSE (m) | 0.0796 / 0.0600 ± 0.0508 | **0.0726 / 0.0575 ± 0.0427** | 0 |
| Root-rel pos RMSE (m) | **0.0263 / 0.0180 ± 0.0186** | 0.0265 / 0.0183 ± 0.0184 | 0 |
| Root XZ err (m) | 0.0923 / 0.0688 ± 0.0600 | **0.0830 / 0.0652 ± 0.0500** | 0 |
| Root heading RMSE (rad) | **0.2075 / 0.1472 ± 0.1462** | 0.2529 / 0.1717 ± 0.1856 | 0 |
| Accel RMSE ($\text{m/s}^2$) | **3.796 / 2.866 ± 2.478** | 3.915 / 2.873 ± 2.660 | 0 |
| Foot vel Bnd RMSE (m/s) | **0.5107** / 0.3846 ± 0.3314 | 0.5161 / **0.3704 ± 0.3556** | 0 |
| Root travel (m) | 2.432 | **2.375** | 2.381 |
| Swing-foot speed (m/s) | 1.027 | **1.016** | 1.011 |
| Whole-body speed (m/s) | 0.457 | **0.453** | 0.424 |
| Upper-body speed (m/s) | 0.516 | **0.509** | 0.484 |
| Foot penetration mean (m) / frac | **0.00010 / 2.21%** | 0.00013 / 2.38% | — |

- **Boundary Error Cross-Covariance (`energy_matrix_m2_s2`, rows/cols = `[Anchor, Displacement, Root]`):**
  - `A_baseline_bwdr` (10k): `[[0.1947, -0.0217, 0.0083], [-0.0217, 0.0630, -0.0109], [0.0083, -0.0109, 0.0517]]` (total `0.2608 m^2/s^2`).
  - `B_posvel_bwdr` (10k): `[[0.1578, -0.0231, 0.0095], [-0.0231, 0.1027, -0.0082], [0.0095, -0.0082, 0.0496]]` (total `0.2664 m^2/s^2`).
  - Sticking horizontal error energy (`sticking_horizontal_error_energy_matrix_m2_s2`): Anchor horizontal energy dropped from `0.0882` (`A`) to **`0.0651`** (`B`), while displacement horizontal energy rose from `0.0579` (`A`) to `0.1054` (`B`).
- **Observed Gradient Norms (`B_posvel_bwdr`):**
  - Step 1: `L_native = 0.0155`, `0.2732*L_pos = 0.0086`, `0.00928*L_disp = 0.0013`
  - Step 5,000: `L_native = 0.2670`, `0.2732*L_pos = 0.2723`, `0.00928*L_disp = 0.0106`
  - Step 10,000: `L_native = 0.3450`, `0.2732*L_pos = 0.2077`, `0.00928*L_disp = 0.0168`

---

## 3. Artifacts & Checkpoints

- **Loss & Tests:** [utils/bwdr_losses.py](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/utils/bwdr_losses.py), [tests/test_bwdr_posvel_loss.py](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/tests/test_bwdr_posvel_loss.py)
- **Experiment Script & Summaries:** [run_posvel_ae.py](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/run_posvel_ae.py), [posvel_ae_summary.json](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/posvel_ae_summary.json), [posvel_ae_checkpoints.csv](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/posvel_ae_checkpoints.csv), [A_baseline_bwdr_per_motion_step10000.csv](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/A_baseline_bwdr_per_motion_step10000.csv), [B_posvel_bwdr_per_motion_step10000.csv](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/B_posvel_bwdr_per_motion_step10000.csv)
- **Raw Prediction Arrays (128 val motions, step 10k):** [A_baseline_bwdr_step10000_predictions.npz](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/A_baseline_bwdr_step10000_predictions.npz), [B_posvel_bwdr_step10000_predictions.npz](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/B_posvel_bwdr_step10000_predictions.npz)
- **Plots & 5 Matched Videos:** [posvel_ae_curves_and_boundary.png](file:///home/sogang/jaehoon/MARDM/bwdr_posvel_workspace/research/bwdr_posvel_ae/results/posvel_ae_curves_and_boundary.png), `research/bwdr_posvel_ae/results/videos/{001212,M010213,012698,012808,013022}_posvel_comparison.mp4`
- **External Checkpoints (GPU server):** `/disk4/jaehoon/bwdr_posvel_ae_20261219/{A_baseline_bwdr,B_posvel_bwdr}_step{1000,2000,5000,10000}.pt` (SHA-256 recorded in `posvel_ae_summary.json`).
