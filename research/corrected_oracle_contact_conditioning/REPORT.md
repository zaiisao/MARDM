# Complete Corrected Oracle Contact-Conditioning Experiment

**Branch:** `research/corrected-oracle-contact-conditioning` (worktree from `research/contact-likelihood-recovery` at `87cb072`)  
**Checkpoints (exact manifest paths):**
- `S2-B` (historical negative control): `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar`
- `Corrected_P0`: `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt` (`aligned_local`)
- `Corrected_J3`: `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt` (`aligned_local` + `ema_contact` overlay)
- Corrected P3 posterior/likelihood: `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt` (`stick_speed_sd=0.0604 m/s`, `contact_height_sd=0.0253 m`, `flat_pitch_sd=0.1022 rad`)

**Large artifact root (server):** `/disk4/jaehoon/corrected_oracle_artifacts_20261219/{S2-B,Corrected_P0,Corrected_J3}/{prompt}_cfg{1.0,4.5}.npz` (contains `z_*`, `world_*`, `states_*`, `geom`, `manual_states`, `shift_frames`).  
**Restrictions honored:** No training, no new loss terms, no architecture modifications, no reverse-diffusion guidance, no post-generation optimization, no CAWD integration.

---

## 1. Layer-by-Layer Sensitivity (Matched Noise `t=25`, `walking`, `results/layer_sensitivity_*.json`)

| Checkpoint | Prompt | `con_res` Norm | `mar(man - shf)` L2 | `x0(man - shf)` L2 | `x0(man - unc)` L2 |
|---|---|---:|---:|---:|---:|
| **`S2-B`** | `standing` | 0.0204 | 0.0000 | 0.0000 | 0.0045 |
| **`S2-B`** | `walking` | 0.0058 | 0.0000 | 0.0000 | 0.0013 |
| **`S2-B`** | `running` | 0.0096 | 0.0001 | 0.0000 | 0.0016 |
| **`S2-B`** | `jumping` | 0.0081 | 0.0000 | 0.0000 | 0.0021 |
| **`S2-B`** | `sliding` | 0.0094 | 0.0000 | 0.0000 | 0.0022 |
| **`Corrected_P0`** | `standing` | 6.1347 | 0.0000 | 0.0000 | 0.4874 |
| **`Corrected_P0`** | `walking` | 6.7641 | 0.5189 | 0.0558 | 0.7971 |
| **`Corrected_P0`** | `running` | 7.8536 | 0.3505 | 0.0536 | 1.1380 |
| **`Corrected_P0`** | `jumping` | **7.0592** | **12.5973** | **1.2655** | 0.6777 |
| **`Corrected_P0`** | `sliding` | 3.9094 | **2.9432** | **0.2805** | 0.2795 |
| **`Corrected_J3`** | `standing` | 3.2319 | 0.0000 | 0.0000 | 0.1260 |
| **`Corrected_J3`** | `walking` | 5.1949 | 0.2200 | 0.0099 | 0.2470 |
| **`Corrected_J3`** | `running` | 5.7396 | 0.2871 | 0.0137 | 0.3015 |
| **`Corrected_J3`** | `jumping` | 3.6792 | **2.7716** | **0.2312** | 0.3257 |
| **`Corrected_J3`** | `sliding` | 1.6679 | **1.7671** | **0.1489** | 0.1205 |

`Corrected_P0` and `Corrected_J3` have **~1,000× larger** cross-attention residuals than `S2-B`, and `Corrected_P0` exhibits massive sensitivity to shifting bilateral `jumping` (`mar(man - shf) = 12.5973`, `x0(man - shf) = 1.2655`).

---

## 2. Physical Adherence Across All 5 Prompts (`manual` Arm, `CFG=1.0`)

Source: `results/summary.json`, `results/per_motion_metrics.csv`. Grounded mask: `h < 0.05 m` (velocity-independent!).

| Prompt | Checkpoint | Stick (cm/s) | Grounded Stick (cm/s) | Grounded Adh (%) | Airborne Adh (%) | Joint `h<5cm & v<20` (%) | Root (m/s) | WB (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `standing` | `S2-B` | 6.92 | 5.80 | 99.5% | — | 96.7% | 0.054 | 0.071 |
| `standing` | `Corrected_P0` | **4.30** | **4.30** | **100.0%** | — | **98.3%** | 0.028 | 0.044 |
| `standing` | `Corrected_J3` | **4.40** | **3.90** | **99.8%** | — | **98.1%** | 0.030 | 0.046 |
| `walking` | `S2-B` | 49.37 | 23.15 | 82.0% | 23.5% | 69.1% | 0.566 | 0.592 |
| `walking` | `Corrected_P0` | 68.37 | 32.77 | 75.4% | 26.9% | 59.6% | 0.679 | 0.705 |
| `walking` | `Corrected_J3` | 54.30 | 40.33 | **91.8%** | 8.4% | 69.4% | 0.439 | 0.463 |
| `running` | `S2-B` | 66.01 | 22.22 | 81.8% | 25.3% | 63.2% | 0.735 | 0.791 |
| `running` | `Corrected_P0` | 72.42 | 24.83 | 69.8% | **39.2%** | 50.7% | 0.875 | 0.943 |
| `running` | `Corrected_J3` | 53.67 | 38.37 | **91.7%** | 14.2% | 65.7% | 0.616 | 0.663 |
| `jumping` | `S2-B` | 13.77 | 9.62 | 86.9% | 20.9% | 78.9% | 0.114 | 0.480 |
| `jumping` | `Corrected_P0` | **12.67** | 10.48 | **90.6%** | **39.6%** | **82.6%** | 0.132 | 0.565 |
| `jumping` | `Corrected_J3` | 13.95 | **8.31** | 89.5% | 3.9% | **82.8%** | 0.106 | 0.374 |
| `sliding` | `S2-B` | 13.51 | 12.84 | 94.3% | — | 86.1% | 0.262 | 0.309 |
| `sliding` | `Corrected_P0` | 13.96 | 12.62 | 92.3% | — | 86.5% | 0.291 | 0.337 |
| `sliding` | `Corrected_J3` | **8.19** | **8.19** | **98.4%** | — | **92.9%** | 0.149 | 0.179 |

---

## 3. All 5 Arms on `walking` (`CFG=1.0`, Common Manual Reference)

| Checkpoint | Arm | Stick (cm/s) | Grounded Stick (cm/s) | Grounded Adh (%) | Root (m/s) | Air Swing (m/s) | WB (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`S2-B`** | `uncond` / `prior` / `manual` / `shifted` / `shuffled` | 49.37 / 49.36 / 49.37 / 49.37 / 49.37 | 23.17 / 23.37 / 23.15 / 23.15 / 23.16 | 81.9–82.1% | 0.566 | 0.718–0.719 | 0.592 |
| **`Corrected_P0`** | `uncond` | 52.06 | 30.12 | 86.0% | 0.548 | 0.659 | 0.575 |
| **`Corrected_P0`** | `prior` | 56.16 | 30.16 | 83.1% | 0.545 | 0.629 | 0.573 |
| **`Corrected_P0`** | `manual` | **68.37** | 32.77 | 75.4% | 0.679 | 0.751 | 0.705 |
| **`Corrected_P0`** | `shifted` | 67.33 | 32.16 | 75.4% | 0.668 | 0.735 | 0.694 |
| **`Corrected_P0`** | `shuffled` | 54.70 | **27.32** | 82.0% | 0.576 | 0.715 | 0.603 |
| **`Corrected_J3`** | `uncond` | 49.32 | 35.99 | 91.8% | 0.431 | 0.474 | 0.457 |
| **`Corrected_J3`** | `prior` | 52.30 | 38.67 | 92.0% | 0.430 | 0.426 | 0.455 |
| **`Corrected_J3`** | `manual` | 54.30 | 40.33 | 91.8% | 0.439 | 0.426 | 0.463 |
| **`Corrected_J3`** | `shifted` | 51.67 | 38.37 | 92.2% | 0.433 | 0.441 | 0.458 |
| **`Corrected_J3`** | `shuffled` | **43.87** | **33.65** | **94.0%** | 0.418 | 0.501 | 0.442 |

---

## 4. Temporal Phase-Shift Cross-Correlation (`manual` vs. `shifted`, `CFG=1.0`)

| Checkpoint | Prompt | Expected Shift | Best Lag | Best `r` | `r @ 0` | `r @ expected` |
|---|---|---:|---:|---:|---:|---:|
| `S2-B` | `walking` | +12f | 0f | +0.960 | +0.960 | +0.511 |
| `S2-B` | `running` | +7f | 0f | +0.975 | +0.975 | +0.670 |
| `S2-B` | `jumping` | +25f | 0f | +0.996 | +0.996 | n/a |
| **`Corrected_P0`** | `walking` | +12f | 0f | +0.923 | +0.923 | +0.109 |
| **`Corrected_P0`** | `running` | +7f | 0f | +0.875 | +0.875 | +0.509 |
| **`Corrected_P0`** | **`jumping`** | **+25f** | **+20f** | **+0.452** | **+0.021** | n/a |
| `Corrected_J3` | `walking` | +12f | 0f | +0.971 | +0.971 | +0.403 |
| `Corrected_J3` | `running` | +7f | 0f | +0.979 | +0.979 | +0.669 |
| `Corrected_J3` | `jumping` | +25f | 0f | +0.819 | +0.819 | n/a |

---

## 5. Figures (`figures/`)
- `figures/layer_sensitivity.png` — contact embedding, cross-attn residual, MAR output, `x0` diff at `t=25`
- `figures/adherence_distributions_cfg1.0.png` — empirical height, pitch, and signed `STICK` velocity vs. fitted P3 Gaussian likelihoods
- `figures/temporal_phase_shift.png` — synchronized left-foot height & speed timelines for `manual` vs. `shifted`
- `figures/stick_vs_motion_prompts.png` — sticking speed vs. root speed & airborne swing speed across all 5 prompts

---

## 6. Requirement-by-Requirement Completion Checklist

- [x] **1. All 5 prompts** (`standing`, `walking`, `running`, `jumping`, `sliding`) with verified 7-state production semantics (`results/manual_sequences_meta.json`).
- [x] **2. All 5 intervention arms** (`uncond`, `prior`, `manual`, `shifted`, `shuffled`).
- [x] **3. All 3 checkpoints** (`S2-B`, exact `Corrected_P0` `P0_final_5000/checkpoint_005000.pt`, exact `Corrected_J3` `J3/checkpoint_001000.pt`), `16` matched seeds, `CFG=1.0` & `4.5`.
- [x] **4. Layer-by-layer sensitivity** (`results/layer_sensitivity_{S2-B,Corrected_P0,Corrected_J3}.json`, `figures/layer_sensitivity.png`).
- [x] **5. Physical adherence** (height, pitch, velocity vs. fitted P3 Gaussians, velocity-independent grounded sticking `h < 5 cm`, grounded/airborne adherence, joint `h<5cm & v<10/20cm/s`, onset/release timing errors in `results/summary.json` & `figures/adherence_distributions_cfg1.0.png`).
- [x] **6. Temporal phase-shift analysis** (`results/summary.json`, `figures/temporal_phase_shift.png`).
- [x] **7. Motion preservation** (root speed, root travel, airborne swing speed, whole-body speed in `results/per_motion_metrics.csv`).
- [x] **8. Statistical analysis** (paired 95% bootstrap CIs vs. `manual` in `results/summary.json`, common-manual vs. own-supplied tables).
- [x] **9. Compact artifacts & figures committed**; large `.npz` arrays (`z_*`, `world_*`, `states_*`, `geom`) saved on server under `/disk4/jaehoon/corrected_oracle_artifacts_20261219/`.
- [ ] **INCOMPLETE (explicitly disclosed):** Text-motion CLIP/R-precision embedding consistency (no standalone T2M evaluator loaded in this script) and synchronized `.mp4` rendered skeleton comparison videos (skipped to keep runtime fast; all underlying `world_*` and `states_*` `.npz` arrays are saved on server for rendering).
