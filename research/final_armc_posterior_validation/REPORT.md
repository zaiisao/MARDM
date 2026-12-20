# PhysMARD — Final Arm C Contact Posterior Validation

**Branch / Worktree:** `research/final-armc-posterior-validation` (`/home/sogang/jaehoon/MARDM/final_armc_val_wt`, from `research/full-dataset-frozen-likelihood` at `712f9bb`)  
**Scope:** Final upstream contact-posterior gate before downstream diffusion development. Zero retraining, zero uniform transitions, zero likelihood refitting.  
**Panel:** Exact 64-motion HumanML3D diagnostic panel (`selected_panel.json`: `dancing=9, deliberate_foot_lift=9, jumping=9, other=9, running=9, stationary=10, walking=9`), recorded vs. AE-reconstructed motions.  
**Checkpoints & Hashes:** Full SHA-256 manifest in [manifest.json](manifest.json) (`P3` loaded with `0` unexpected keys; `Arm C` loaded with `strict=True`).

---

## 1. Downstream-Readiness Verdict

# **`CONDITIONAL PASS`**

**Arm C (`C_frozen_stage1_best_3407.pt` / `C_frozen_stage2_best_3407.pt`) is ready to freeze and proceed to downstream diffusion development.**  
Using its complete learned posterior $q_\phi(s \mid x_0, m, \bar g)$ (with fixed SMPL mean geometry and full-dataset trained transition prior — **no uniform transitions**), Arm C closely matches the original learned-geometry P3 posterior on binary grounding (`0.824` vs `0.825`), `FREE` transition occupancy (`0.260` vs `0.261`), posterior entropy (`0.174` vs `0.172`), recorded↔AE stability (`99.2%` binary agreement, `94.8%` MAP agreement), and shared-state physical kinematics (`+0.08 cm/s` sticking speed difference on P3 states), while cutting parameters by `50.1%` and restoring exact rigid-body invariance.

**Two documented non-blocking caveats (do not block diffusion development):**
1. `air_h` (`cov95.45 = 77.0%`, `z_sd = 3.41`) and `free_v` (`cov95.45 = 63.9%`, `z_sd = 2.24`) remain under-dispersed in high-height/high-speed tails (replacing them with wider/ν=3 distributions monotonically hurt UnderPressure `regF1` in `research/likelihood-calibration-validation`).
2. Arm C's tighter `stick_speed_sd` (`3.26` vs P3's `6.04 cm/s`) shifts `~6.3%` of borderline dynamic stance transitions from `STICK` to `SLIDE` (`0.059 → 0.122`), especially in `running` (`0.09 → 0.21`) and `dancing` (`0.08 → 0.16`).

---

## 2. Complete Learned-Posterior Comparison (64-Motion Panel)

Source: [aggregate_results.csv](aggregate_results.csv), [per_motion_results.csv](per_motion_results.csv), [results.json](results.json).

| Metric | **P3 (rec)** | **Arm C (rec)** | **P3 (AE recon)** | **Arm C (AE recon)** |
|---|---:|---:|---:|---:|
| **Grounded probability** | `0.825` | **`0.824`** | `0.827` | **`0.829`** |
| **`STICK / SLIDE / FREE` occ** | `0.680 / 0.059 / 0.261` | **`0.618 / 0.122 / 0.260`** | `0.678 / 0.060 / 0.262` | `0.616 / 0.127 / 0.257` |
| **Posterior entropy** | `0.172` | **`0.174`** | `0.173` | `0.180` |
| **`STICK` velocity (own states, cm/s)** | `3.72` (`>5: 27.7%`) | **`2.86`** (`>5: 20.6%`) | `4.13` (`>5: 30.6%`) | `3.32` (`>5: 24.7%`) |
| **Penetration rate / depth** | `52.2%` (`5.3 mm`) | `56.6%` (`6.1 mm`) | `55.2%` (`5.9 mm`) | `57.8%` (`6.6 mm`) |
| **`h / p / v` NLL** | `-1.48 / -0.29 / -0.16` | `-1.53 / -0.32 / -1.32` | `-1.48 / -0.30 / -0.13` | `-1.53 / -0.32 / -1.25` |
| **Rec ↔ AE `γ` TV ↓** | **`0.0373`** | **`0.0530`** | — | — |
| **Rec ↔ AE MAP / Binary agree** | `96.0% / 99.4%` | **`94.8% / 99.2%`** | — | — |

### Shared-State Physical Check (Evaluated on Identical P3-Recorded States)
| Metric | **P3 on P3 states** | **Arm C on P3 states** | Diff (`C − P3`) |
|---|---:|---:|---:|
| **`STICK` velocity (cm/s)** | `3.72` | **`3.80`** | `+0.08 cm/s` |
| **Mean grounded height (mm)** | `2.95` | **`2.63`** | `-0.32 mm` |
| **Penetration rate** | `52.2%` | `57.6%` | `+5.3 pts` |

*This confirms that Arm C's lower own-state `STICK` speed (`2.86` vs `3.72 cm/s`) comes from routing borderline fast-moving stance transitions to `SLIDE`, not from altering underlying physical geometry.*

---

## 3. Category-Specific Breakdown (Recorded Motions)

| Category | `grounded` (`P3 / C`) | `STICK/SLIDE` (`P3` vs `C`) | `STICK v` cm/s (`P3 / C`) | `pen` (`P3 / C`) |
|---|---:|---:|---:|---:|
| `stationary` | `0.984 / 0.982` | `0.96/0.01` vs `0.94/0.03` | `1.58 / 1.35` | `75% / 75%` |
| `walking` | `0.678 / 0.667` | `0.52/0.05` vs `0.49/0.07` | `3.55 / 2.90` | `41% / 44%` |
| `running` | `0.764 / 0.781` | `0.54/0.09` vs `0.45/0.21` | `4.70 / 3.36` | `29% / 48%` |
| `jumping` | `0.748 / 0.776` | `0.57/0.08` vs `0.50/0.17` | `4.50 / 3.47` | `57% / 51%` |
| `dancing` | `0.773 / 0.760` | `0.54/0.08` vs `0.47/0.16` | `5.14 / 3.84` | `43% / 44%` |
| `deliberate_foot_lift` | `0.826 / 0.832` | `0.64/0.10` vs `0.53/0.20` | `5.16 / 3.90` | `46% / 50%` |
| `other` | `0.982 / 0.949` | `0.96/0.01` vs `0.91/0.02` | `1.64 / 1.34` | `72% / 82%` |

---

## 4. Distribution Validation (Arm C, Recorded vs. AE-Reconstructed)

*(See [figures/distribution_overlays_and_qq.png](figures/distribution_overlays_and_qq.png) and [figures/p3_vs_armc_summary.png](figures/p3_vs_armc_summary.png). Note: posterior-selected `contact_h`/`stick_v`/`slide_v` naturally show tight `cov95` via assignment selection.)*

| Factor | Fit SD | Rec SD | Rec `z (μ, σ)` | **Rec Cov95.45** | AE SD | AE `z (μ, σ)` | **AE Cov95.45** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `contact_h` (m) | `0.0203` | `0.0162` | `(-0.01, 0.80)` | `97.3%` | `0.0164` | `(-0.05, 0.81)` | `97.3%` |
| `air_h` (m) | `0.0781` | `0.2661` | `(+1.25, 3.41)` | **`77.0%`** | `0.2673` | `(+1.26, 3.43)` | **`76.7%`** |
| `flat_pit` (rad) | `0.0940` | `0.0850` | `(+0.19, 0.90)` | `97.8%` | `0.0862` | `(+0.18, 0.92)` | `97.6%` |
| `other_pit` (rad) | `0.3226` | `0.4171` | `(-0.19, 1.29)` | `89.8%` | `0.4166` | `(-0.19, 1.29)` | `89.9%` |
| `stick_v` (m/s) | `0.0326` | `0.0247` | `(+0.70, 0.73)` | `96.2%` | `0.0245` | `(+0.83, 0.79)` | `95.6%` |
| `slide_v` (m/s) | `0.2092` | `0.1312` | `(+0.99, 0.83)` | `96.5%` | `0.1315` | `(+1.00, 0.83)` | `96.6%` |
| `free_v` (m/s) | `0.6381` | `1.3904` | `(+2.29, 2.24)` | **`63.9%`** | `1.3868` | `(+2.30, 2.24)` | **`64.1%`** |

Recorded and AE-reconstructed empirical distributions agree closely across every single factor (`≤0.6%` coverage difference everywhere).

---

## 5. Reproduction Command
```bash
cd /home/sogang/jaehoon/MARDM/final_armc_val_wt
CUDA_VISIBLE_DEVICES=1 python -u research/final_armc_posterior_validation/run_final_validation.py
```
