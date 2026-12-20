# Fixed-Geometry Standalone Contact Model Campaign

**Branch:** `research/fixed-geometry-contact` (worktree from `research/physmard-consolidated` at `ec3700b`)  
**Scope:** Standalone contact model only (no MARDM / diffusion training, no UnderPressure supervision).  
**Dataset:** HumanML3D (`512` train motions / `1,024` feet; `128` val motions / `256` feet), 3 matched seeds (`3407, 3408, 3409`), `400` Stage I steps (`batch_size=16`, `lr=1e-3`, AdamW) + `150` Stage II exact-marginal distillation steps (`lr=5e-4`, Adam).  
**Anatomical Reference:** Reused exact SMPL buffer (`models/foot_contact/support_geometry.json`).  
**Checkpoints (server):** `/disk3/jaehoon/fixed_geometry_contact_20261220/{A_learned,B_fixed_smpl_prior,C_det_smpl_mean}_seed{3407,3408,3409}.pt` (Stage I checkpoints unmodified).  
**Unit Tests:** `pytest -q tests/ research/fixed_geometry_contact/test_configs.py` → **`6 passed`**.

---

## 1. Pilot Stage I Comparison (Mean ± SD across 3 Matched Seeds)

Source: `results/abc_results.json`. Transition-regime occupancy (`STICK`/`SLIDE`/`FREE`) is kept distinct from 7-state frame occupancy.

| Metric | **A — Learned Geometry** | **B — Fixed SMPL Prior** | **C — Deterministic SMPL Mean** |
|---|---:|---:|---:|
| **Trainable Parameters** | `6,622,870` | `6,477,664` | **`3,307,073` (-50.1%)** |
| **Mean Training Time (s)** | `134.3 s` | `120.6 s` | **`28.7 s` (4.7× faster)** |
| **`-log Z` / frame (lower=better)** | **`-3.837 ± 0.047`** | `-2.902 ± 0.006` | `-2.661 ± 0.053` |
| **Geometry KL (nats/foot)** | `14.264 ± 2.153` | `8.183 ± 1.133` | **`0.000 ± 0.000`** |
| **STICK Transition Occupancy (%)** | `68.8 ± 0.3%` | `66.6 ± 1.4%` | `66.3 ± 1.2%` |
| **FREE Transition Occupancy (%)** | `22.1 ± 0.4%` | `23.2 ± 0.3%` | `23.4 ± 0.2%` |
| **MAP Stick Speed (cm/s)** | `2.09 ± 0.01` | `2.05 ± 0.03` | **`2.02 ± 0.04`** |
| **MAP Contact Height (m)** | `+0.0032 ± 0.0013` | `-0.0007 ± 0.0005` | `-0.0009 ± 0.0004` |
| **Fitted `stick_speed_sd` (m/s)** | `0.0334` | `0.0327` | `0.0328` |
| **Fitted `contact_height_sd` (m)** | `0.0210` | `0.0203` | `0.0204` |

> **Important correction from pilot:** Deterministic SMPL mean geometry (`C_det_smpl_mean`) eliminates geometry *estimation* and *geometry train–inference distribution mismatch* (`KL = 0`), **not** *anatomical approximation error*. Across 500 draws from the SMPL covariance around the mean (`eval_complete.py`), anatomical approximation error is:
> - Support-point position shift: **`3.2 mm`** mean (`q95 = 5.9 mm`)
> - Support-point height shift: **`1.4 mm`** mean (vs. fitted `contact_height_sd = 20.4 mm`)
> - Support-point horizontal velocity shift: **`0.02 cm/s`** mean (vs. fitted `stick_speed_sd = 3.28 cm/s`)

---

## 2. Corrected Evaluation Suite (`eval_complete.py`)

Source: `results/complete_eval_results.json`.

### 2.1 Common-Random-Numbers (CRN) Rigid-Transform Invariance
Evaluated using deterministic posterior mean `q_mu` (Configs A/B) or fixed `smpl_mean` (Config C) with zero sampling noise.

| Config | `+2 m` X Translation (`γ` TV) | `+90°` Y Yaw (`γ` TV) |
|---|---:|---:|
| **A — Learned Geometry** | `5.829e-02 ± 2.497e-02` | `5.152e-02 ± 1.641e-02` |
| **B — Fixed SMPL Prior** | `9.656e-03 ± 3.116e-03` | `4.456e-03 ± 3.884e-04` |
| **C — Deterministic SMPL Mean** | **`1.741e-06 ± 2.154e-07`** | **`0.000e+00 ± 0.000e+00`** |

### 2.2 Source-Motion-Level Caption Derangement (`100%` changed captions)
Fixed the pilot's paired-foot batch roll so every source motion receives a different motion's caption (`roll(2, dims=0)`).

| Config | CE (Correct) | CE (Deranged) | Text Advantage (`Der - Cor`) |
|---|---:|---:|---:|
| **A — Learned Geometry** | `0.3110 ± 0.0070` | `0.3903 ± 0.0070` | `+0.0793 ± 0.0003` |
| **B — Fixed SMPL Prior** | **`0.2932 ± 0.0123`** | `0.4067 ± 0.0401` | **`+0.1135 ± 0.0351`** |
| **C — Deterministic SMPL Mean** | `0.3015 ± 0.0212` | `0.4145 ± 0.0265` | **`+0.1130 ± 0.0052`** |

### 2.3 Seven-State Synthetic Validation (Macro-F1 across 4 Conditions)

| Config | `exact_smpl_mean` | `perturbed_smpl_shape` | `offset_plus_2cm` | `kinematic_noise_5mm` |
|---|---:|---:|---:|---:|
| **A — Learned Geometry** | **`0.498 ± 0.152`** | **`0.509 ± 0.143`** | **`0.610 ± 0.000`** | **`0.441 ± 0.061`** |
| **B — Fixed SMPL Prior** | `0.433 ± 0.039` | `0.433 ± 0.039` | `0.474 ± 0.035` | `0.290 ± 0.036` |
| **C — Deterministic SMPL Mean** | `0.365 ± 0.059` | `0.365 ± 0.059` | `0.365 ± 0.090` | `0.245 ± 0.010` |

**Interpretation:** On synthetic 7-state fixtures, Config A achieves higher Macro-F1 (especially under `+2 cm` vertical offset, where learned geometry can absorb height bias—though with high seed-to-seed variance: `0.601, 0.610, 0.283` on `exact_smpl_mean`).

### 2.4 UnderPressure Binary Loading Validation (`64` matched motions)
> **Disclosure:** Historical project exposure exists on the UnderPressure benchmark. The cache (`/disk4/jaehoon/physmard_sensor_research/cache/underpressure_t2m_humanml3d_train_v1.npz`) is HumanML3D train-aligned and was used strictly for frozen evaluation (zero UnderPressure supervision).

| Config | Binary F1 | Precision | Recall | Brier | Log Loss |
|---|---:|---:|---:|---:|---:|
| **A — Learned Geometry** | `0.9403 ± 0.0030` | `0.9552 ± 0.0004` | `0.9258 ± 0.0059` | `0.1061 ± 0.0047` | `1.0379 ± 0.0428` |
| **B — Fixed SMPL Prior** | `0.9395 ± 0.0006` | `0.9563 ± 0.0000` | `0.9232 ± 0.0011` | `0.1078 ± 0.0006` | `1.0887 ± 0.0116` |
| **C — Deterministic SMPL Mean** | `0.9377 ± 0.0015` | `0.9562 ± 0.0001` | `0.9200 ± 0.0028` | `0.1111 ± 0.0022` | `1.1178 ± 0.0217` |

All three configurations are **virtually tied** on real UnderPressure binary foot-loading detection (`F1 = 0.938–0.940`).

---

## 3. Stage II Exact-Marginal Contact-Prior Distillation (`distill_stage2.py`)

Source: `results/distillation_results.json`. Teacher posterior & observation likelihood frozen; only `contact_prior` distilled against detached `(γ, ξ)` marginals (`150` steps).

| Config | Prior CE (`before → after`) | Deranged Text Adv (`before → after`) | Switch Freq 90% Cov (`before → after`) | Grounded Frac 90% Cov (`before → after`) |
|---|---:|---:|---:|---:|
| **A — Learned Geometry** | `0.3434 → 0.3465` | `+0.0805 → +0.0759` | `62.6% → 62.4%` | `75.7% → 78.1%` |
| **B — Fixed SMPL Prior** | `0.3303 → 0.3301` | `+0.1074 → +0.1335` | `59.4% → 58.9%` | `75.9% → 76.6%` |
| **C — Deterministic SMPL Mean** | **`0.3271 → 0.3264`** | **`+0.1103 → +0.1297`** | `64.7% → 56.0%` | `74.0% → 72.4%` |

**Key finding:** Stage II exact-marginal distillation strengthens text advantage for fixed-geometry models (`B: +24%`, `C: +18%`), whereas `A_learned` slightly degrades (`-6%`). However, **prior predictive 90% interval coverage for switching frequency remains well below nominal 90% (`56–65%`) across all three configurations**, showing that contact-prior calibration—not foot geometry—is the remaining standalone modeling limitation.

---

## 4. Figures
- `figures/confusion_matrices.png` — 7×7 synthetic state confusion matrices (`exact_smpl_mean`, seed `3407`).
- `figures/anatomical_sensitivity.png` — SMPL anatomical variation across 500 draws vs. fitted likelihood scales.
- `figures/obs_calibration.png` — Empirical grounded height, flat pitch, and sticking velocity residuals vs. Gaussian likelihood overlay (seed `3407`).

---

## 5. Summary & Recommendation
**Retain `C_det_smpl_mean` (deterministic SMPL population-mean geometry)** as the canonical standalone contact model for simplicity, efficiency (`-50.1%` params, `4.7×` faster), exact rigid-body invariance (`tx ~ 1.7e-6`, `yaw = 0`), zero geometry KL mismatch, parity on real UnderPressure binary loading (`F1 = 0.938` vs `0.940`), and stronger text-conditioned contact-prior CE/sensitivity (`+0.1297` post-distillation).

**Caveat for future work:**
1. Config A achieved higher synthetic 7-state Macro-F1 (`0.498 ± 0.152` vs `0.365 ± 0.059`), largely because learned geometry compensates for vertical offset biases (`offset_plus_2cm`). If sub-state ground-offset robustness becomes a bottleneck, address vertical ground-reference calibration explicitly rather than reintroducing unconstrained 6D per-motion geometry inference.
2. Contact-prior temporal calibration (switching-frequency 90% coverage `56–65%` vs nominal `90%`) remains the primary open problem before reconnecting to MARDM.
