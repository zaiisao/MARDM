# PhysMARD — Physical Likelihood Calibration and Validation

**Branch / Worktree:** `research/likelihood-calibration-validation` (`/home/sogang/jaehoon/MARDM/likelihood_calib_wt`, from `research/full-dataset-frozen-likelihood` at `712f9bb`)  
**Base Checkpoint:** Arm C `C_frozen_stage1_best_3407.pt` (SHA-256 verified: `726e699f5e23e5a8f82e4930884eb3e77be00cd4065241e2380e8c980c3ed51a`).  
**Constraints Respected:** Zero diffusion/contact retraining, zero architectural changes, zero UnderPressure supervision, official test split untouched.

---

## 1. Phase 1 — Train-Only Calibration (`calibrate_on_server.py`)

`--self-test` passed (numerical integration verified `<1e-7`). Fitted strictly on HumanML3D `train` (`18,810` motions, `9,405` sources, `37,620` foot entries; inverse source multiplicity weighting; zero test/pressure data).

### Fitted Parameters (Train Only)
- **Airborne height (`teacher`):**
  - `gaussian`: `μ = 0.2208 m`, `σ = 0.2595 m`
  - `robust (ν=3)`: `μ = 0.1267 m` (fixed), `σ_L = 0.0781 m` (fixed), **`σ_R = 0.1354 m`**
- **Airborne height (`withheld`):**
  - `gaussian`: `μ = 0.1382 m`, `σ = 0.2069 m`
  - `robust (ν=3)`: `σ_R = 0.0642 m`
- **Free velocity (`teacher`):**
  - `gaussian`: `σ = 1.2572 m/s`
  - `robust (ν=3)`: **`local_sd = 0.5655 m/s`**
- **Free velocity (`withheld`):**
  - `gaussian`: `σ = 1.1767 m/s`
  - `robust (ν=3)`: `local_sd = 0.3324 m/s`

### Held-Out HumanML3D Validation (`1,134` motions, `567` sources, Target = `95.45%`)
| Factor | Candidate | `teacher` NLL ↓ | `teacher` Cov | `withheld` NLL ↓ | `withheld` Cov |
|---|---|---:|---:|---:|---:|
| **Airborne height** | `frozen` (orig) | `+6.6542` | `71.85%` | `+3.0064` | `85.19%` |
| **Airborne height** | `teacher_gaussian` | `+0.2033` | `87.51%` | `+0.0085` | `95.08%` |
| **Airborne height** | **`teacher_robust` (ν=3)** | **`-0.1328`** | **`87.20%`** | **`-0.3914`** | **`94.67%`** |
| **Free velocity** | `frozen` (orig) | `+4.7271` | `67.83%` | `+4.2831` | `74.31%` |
| **Free velocity** | `teacher_gaussian` | `+3.2714` | `91.99%` | `+3.1570` | `92.08%` |
| **Free velocity** | **`teacher_robust` (ν=3)** | **`+2.9697`** | **`93.40%`** | **`+2.6124`** | **`93.29%`** |

*(See [figures/density_overlays_and_qq.png](figures/density_overlays_and_qq.png) for empirical densities and PIT Q-Q plots.)*

---

## 2. Phase 2 — Contact Model Validation (`phase2_validation.json`)

Evaluated on independent retargeted UnderPressure (`uniform7`, level-ground, `605` windows, evaluation-only) and held-out HumanML3D `val` (Arm C prior).

| Candidate | UP `binF1` ↑ | UP `bal_acc` ↑ | **UP `regF1` ↑** | **UP `NLL` ↓** | HML `own_tv` ↓ | HML `STICK / SLIDE / FREE` |
|---|---:|---:|---:|---:|---:|---:|
| **`frozen_orig`** | **`0.9266`** | **`0.7915`** | **`0.7428`** | **`0.2803`** | **`0.4412`** | `0.757 / 0.067 / 0.176` |
| `robust_height_only` | `0.9207` | `0.7696` | `0.7270` (`-1.6 pts`) | `0.3146` (`+12%`) | `0.4420` | `0.758 / 0.069 / 0.174` |
| `robust_free_only` | `0.9183` | `0.7634` | `0.7210` (`-2.2 pts`) | `0.3048` (`+9%`) | `0.4416` | `0.758 / 0.069 / 0.173` |
| `robust_both` | `0.9119` | `0.7398` | `0.7033` (`-4.0 pts`) | `0.3421` (`+22%`) | `0.4422` | `0.758 / 0.071 / 0.171` |
| `gauss_both` (refit) | `0.9059` | `0.7162` | `0.6765` (`-6.6 pts`) | `0.3951` (`+41%`) | `0.4437` | `0.760 / 0.076 / 0.163` |

**Source of the calibration-vs.-accuracy conflict:** Every wider or heavy-tailed alternative raises the `AIRBORNE` / `FREE` density **near the grounded contact boundary** (`h ≈ 0–5 cm`, `v ≈ 10–30 cm/s`), allowing those states to steal posterior mass from real contact frames in UnderPressure. Accordingly, the widest Gaussian (`gauss_both`) suffers the **largest** regression (`regF1: 0.7428 → 0.6765`, `NLL: +41%`), while the sharper-peaked heavy-tailed model (`robust_both`) degrades less (`0.7033`).

*(See [figures/validation_tradeoff.png](figures/validation_tradeoff.png).)*

---

## 3. Phase 3 — Physical Gradient Validation (`phase3_gradients.json`)

Evaluated on identical held-out HumanML3D motions, SMPL mean geometry, and fixed MAP contact paths from `frozen_orig`.  
**Unchanged terms (`pitch`, `stick_speed`, `slide_speed`) parity:** **`max_diff = 0.0e+00`** across all 5 candidates.

| Candidate | `cos` vs. orig | `air_nll` | `free_nll` | `air_y_g` RMS | `free_xz_g` RMS | `stk_xz_g` RMS |
|---|---:|---:|---:|---:|---:|---:|
| **`frozen_orig`** | `1.0000` | `-0.332` | `+4.948` | `0.0025` | `0.0029` | `0.0055` |
| `gauss_both` | `0.9997` | `-0.232` | `+3.328` | `0.0024` | `0.0028` | `0.0055` |
| `robust_height_only` | `1.0000` | `-0.762` | `+4.948` | `0.0026` | `0.0029` | `0.0055` |
| `robust_free_only` | `0.9997` | `-0.332` | `+3.075` | `0.0024` | `0.0028` | `0.0055` |
| `robust_both` | `0.9996` | `-0.762` | `+3.075` | `0.0024` | `0.0028` | `0.0055` |

- Gradient **directions** are virtually identical (`cos = 0.9996–1.0000`) and RMS magnitudes barely change (`air_y_g: 0.0025 → 0.0024`, `free_xz_g: 0.0029 → 0.0028`, `stk_xz_g: 0.0055` exact).
- The main effect in Phase 3 is lowering the **NLL level** on legitimate airborne/free frames (`air_nll: -0.332 → -0.762`, `free_nll: +4.948 → +3.075`).

---

## 4. Phase 4 — Decision

# **NOT READY TO REPLACE `frozen_orig` IN THE CONTACT POSTERIOR / DIFFUSION OBJECTIVE**

- **Airborne-height correction (`teacher_robust`):** **REJECT for immediate promotion.** Improves HumanML3D NLL (`+6.65 → -0.13`) and coverage (`71.9% → 87.2%` / `94.7%` withheld), but degrades UnderPressure `regF1` (`0.7428 → 0.7270`), `bal_acc` (`0.7915 → 0.7696`), and `NLL` (`0.2803 → 0.3146`).
- **Free-velocity correction (`teacher_robust`):** **REJECT for immediate promotion.** Improves HumanML3D NLL (`+4.73 → +2.97`) and coverage (`67.8% → 93.4%`), but degrades UnderPressure `regF1` (`0.7428 → 0.7210`), `bal_acc` (`0.7915 → 0.7634`), and `NLL` (`0.2803 → 0.3048`).
- **Do not** silently decouple posterior and diffusion likelihoods.
- **Recommended path:** Keep **`frozen_orig` (Arm C)** as the single consistent likelihood if proceeding to controlled downstream evaluation; to resolve the HumanML3D-tail vs. UnderPressure-boundary trade-off later, use a bounded/lower-truncated airborne-height or upper-tail-only free-velocity model that leaves density near `h ≈ 0` / `v ≈ 0` unchanged.

## 5. Reproduction Commands
```bash
cd /home/sogang/jaehoon/MARDM/likelihood_calib_wt
python research/likelihood_calibration_validation/calibrate_on_server.py --self-test
CUDA_VISIBLE_DEVICES=2 python -u research/likelihood_calibration_validation/calibrate_on_server.py --repo .
CUDA_VISIBLE_DEVICES=2 python -u research/likelihood_calibration_validation/validate_and_grads.py
```
