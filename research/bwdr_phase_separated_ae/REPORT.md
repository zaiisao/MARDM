# PhysMARD — Phase-Separated BWDR AE Training (5-Arm Comparison)

## Executive Summary

- **Repository / Branch:** `zaiisao/MARDM` — `research/bwdr-phase-separated-ae` (branched from `research/bwdr-phase-gradient-calibration` at `98000f1`).
- **Arms Compared (10,000 updates each, matched `seed=3407`, `batch_size=256`, `window_size=64`, `warmup=2000`, `lr=2e-4`, evaluated on 128 held-out `HumanML3D/val.txt` motions):**
  - `A_baseline_bwdr`: `L_native` (reused from `/disk4/jaehoon/bwdr_posvel_ae_20261219/`).
  - `B_posvel_bwdr`: `L_native + 0.2732215 * L_position + 0.009281855 * L_disp_pooled` (reused).
  - `C_phase_sep`: `L_native + 0.5 * L_position + 0.4 * L_interior + 0.015 * L_boundary`.
  - `D_phase_sep_nopos`: `L_native + 0.4 * L_interior + 0.015 * L_boundary`.
  - `E_native`: Native 67D RIC representation + `L_native`.
- **Unit Tests:** `104/104` passed (`tests/test_bwdr.py`, `tests/test_bwdr_posvel_loss.py`, `tests/test_bwdr_phase_sep_loss.py`).

**Verdict & Checkpoint Recommendation:**
- **Best BWDR Arm:** **`D_phase_sep_nopos` (step 10,000)**. It is the only BWDR arm that simultaneously improves **both** boundary AND interior reconstruction over `A` and `B` (`foot_vel_bnd`: `0.4187 m/s` vs `0.5107` `A` / `0.5161` `B`; `foot_vel_int`: `0.1072 m/s` vs `0.1193` `A` / `0.1401` `B`; `sticking_bnd`: `17.06 cm/s` vs `21.79` `A` / `23.10` `B`; `sticking_int`: `4.75 cm/s` vs `5.12` `A` / `6.71` `B`).
- **vs. Matched-Budget Native `E_native` (10k):** Clear trade-off.
  - `D_phase_sep_nopos` strongly outperforms `E_native` on world position (`0.0531` vs `0.1753 m`), root XZ trajectory (`0.0542` vs `0.2125 m`), root velocity (`0.0783` vs `0.0929 m/s`), root heading (`0.1436` vs `0.2076 rad`), all-joint velocity (`0.1126` vs `0.1283 m/s`), interior foot velocity (`0.1072` vs `0.2425 m/s`), and interior sticking (`4.75` vs `6.50 cm/s`).
  - `E_native` still outperforms all BWDR arms on boundary foot velocity (`0.3292` vs `0.4187 m/s`), boundary sticking speed (`6.36` vs `17.06 cm/s`), acceleration RMSE (`2.59` vs `3.22 m/s^2`), and foot jerk ratio (`1.67×` vs `8.89×`).

---

## 1. Step-10,000 Pooled Comparison (`five_arm_checkpoints.csv`)

| Metric (Step 10,000, Pooled) | `A` Baseline BWDR | `B` Pos-Vel BWDR | `C` Phase-Sep BWDR | **`D` Phase-Sep NoPos** | `E` Native Control |
|---|---:|---:|---:|---:|---:|
| World pos RMSE (m) | 0.0796 | 0.0726 | **0.0523** | 0.0531 | 0.1753 |
| Root-rel pos RMSE (m) | 0.0263 | 0.0265 | **0.0253** | 0.0257 | 0.0293 |
| Root XZ err (m) | 0.0923 | 0.0830 | 0.0572 | **0.0542** | 0.2125 |
| Root vel RMSE (m/s) | 0.0833 | 0.0814 | 0.0788 | **0.0783** | 0.0929 |
| Root heading RMSE (rad) | 0.2075 | 0.2529 | **0.1187** | 0.1436 | 0.2076 |
| All-joint vel RMSE (m/s) | 0.1329 | 0.1336 | 0.1248 | **0.1126** | 0.1283 |
| Accel RMSE ($\text{m/s}^2$) | 3.796 | 3.915 | 3.676 | 3.224 | **2.593** |
| Foot vel Int RMSE (m/s) | 0.1193 | 0.1401 | 0.1312 | **0.1072** | 0.2425 |
| Foot vel Bnd RMSE (m/s) | 0.5107 | 0.5161 | 0.4741 | 0.4187 | **0.3292** |
| Bnd / Int ratio | 4.28× | 3.68× | 3.61× | 3.91× | **1.36×** |
| Sticking Int mean (cm/s) | 5.12 | 6.71 | 6.15 | **4.75** | 6.50 |
| Sticking Bnd mean / q90 / q95 (cm/s) | 21.79 / 45.55 / 70.80 | 23.10 / 47.68 / 73.87 | 20.58 / 41.72 / 70.75 | 17.06 / 35.40 / 56.54 | **6.36 / 11.44 / 14.01** |
| Foot jerk ratio (`pred / ref`) | 9.99× | 12.17× | 11.40× | 8.89× | **1.67×** |
| Root travel (m) | 2.432 | 2.375 | 2.386 | 2.401 | 2.547 |
| Swing-foot speed (m/s) | 1.027 | 1.016 | 1.022 | 1.017 | 1.012 |
| Whole-body speed (m/s) | 0.457 | 0.453 | 0.453 | 0.447 | 0.443 |
| Foot pen mean (m) | 0.00010 | 0.00013 | 0.00004 | 0.00009 | **0.00003** |

---

## 2. Artifacts & Checkpoints

- **Training & Evaluation Script:** [run_phase_sep_ae.py](file:///home/sogang/jaehoon/MARDM/bwdr_phase_sep_workspace/research/bwdr_phase_separated_ae/run_phase_sep_ae.py)
- **Unit Tests:** [test_bwdr_phase_sep_loss.py](file:///home/sogang/jaehoon/MARDM/bwdr_phase_sep_workspace/tests/test_bwdr_phase_sep_loss.py) (`104/104` total passing)
- **Aggregate Results & CSVs:** [five_arm_evaluation.json](file:///home/sogang/jaehoon/MARDM/bwdr_phase_sep_workspace/research/bwdr_phase_separated_ae/results/five_arm_evaluation.json), [five_arm_checkpoints.csv](file:///home/sogang/jaehoon/MARDM/bwdr_phase_sep_workspace/research/bwdr_phase_separated_ae/results/five_arm_checkpoints.csv), [five_arm_per_motion_step10000.csv](file:///home/sogang/jaehoon/MARDM/bwdr_phase_sep_workspace/research/bwdr_phase_separated_ae/results/five_arm_per_motion_step10000.csv)
- **Logs & Prediction NPZs (pushed incrementally):** `{C_phase_sep,D_phase_sep_nopos,E_native}_{train_log.json,step10000_predictions.npz}`
- **Plot & 5 Videos:** [phase_sep_5arm_comparison.png](file:///home/sogang/jaehoon/MARDM/bwdr_phase_sep_workspace/research/bwdr_phase_separated_ae/results/phase_sep_5arm_comparison.png), `research/bwdr_phase_separated_ae/results/videos/{001212,M010213,012698,012808,013022}_5arm_comparison.mp4`
- **External Checkpoints (with optimizer state):** `/disk4/jaehoon/bwdr_phase_sep_ae_20261219/{C_phase_sep,D_phase_sep_nopos,E_native}_step{1000,2000,5000,10000}.pt` (SHA-256 recorded in each arm's `*_train_log.json`).
