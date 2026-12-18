# Empirical Physical Estimation Uncertainty and `c_PIDM` Calibration Diagnostic

**Branch:** `research/pidm-uncertainty-and-calibration` (branched from `origin/research/pidm-timestep-recovery` at `a2b34d4`)  
**Scope:** Frozen diagnostic measurements only (no training, no optimizer updates, no new full MAR generation, no architecture or loss changes).

---

## 1. Implementation

### Stage 1 — Empirical physical estimation uncertainty
- **Saved artifacts reused:**
  - `research/physical-likelihood-transfer/frame_level_physical_residuals.npz` and `per_motion_results.jsonl` (64-motion stratified validation panel, `J3_common` calibration) for `recorded_ground_truth`, `AE_reconstruction`, `P0` (EMA, two-call DDIM proxy at `t ∈ {0, 4, 9, 19, 29, 39, 49}`), and `Constant_J3` (EMA, same 7 timesteps).
  - `research/physical-likelihood-transfer/calibration_parameters.json` (`J3_common_and_native` fitted physical scales $\sigma_j$).
  - `research/pidm-timestep-recovery/results/variance_schedule.json` ($\Sigma_t$ and `c_pidm = 0.0016104330998351778`).
- **Frozen inference for missing observations:**
  - `research/pidm-timestep-recovery/results/` stored only pooled `stick` velocity arrays (`pooled_observations.npz`), omitting `sliding`/`free` transitions and `(N, 2, 196)` frame-level alignment.
  - `extract_pidm_proxy.py` ran frozen `run_proxy` + `evaluate_batch` (reusing `research/physical-likelihood-transfer/run_transfer_diagnostic.py`) on `/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/checkpoint_001000.pt` (EMA weights) with identical panel, seeds, teacher conditions, and `J3_common` calibration, saving `/disk4/jaehoon/pidm_timestep_recovery_20261218/pidm_proxy_frame_level.npz`.
- **Paired error computation (`stage1_uncertainty.py`):**
  - Computed paired signed observation errors $e_{j,t} = \hat{y}_{j,t} - y_{j,\mathrm{recorded}}$ matched by `(panel_index, foot, frame/transition, contact_state/transition_class)`.
  - Stratified height by `contact_state` (`air`: state 0; `contact`: states 1–6), pitch by `contact_state` (`flat`: states 1–2; `other`: states 0, 3–6), and signed horizontal support-point velocity components `(v_x, v_z)` by `transition_class` (`sticking`: 0, `sliding`: 1, `free`: 2).
  - Computed pooled and motion-level (4,000 bootstrap resamples across the 64 source motions) bias, error variance, MSE, RMSE, cross-component covariance `Cov(e_vx, e_vz)`, and standardized error variance $\mathrm{Var}(e_{j,t}) / \sigma_j^2$.

### Stage 2 — Reassess `c_PIDM` calibration (`stage2_calibration.py`)
Reused `/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/training_config.json`, the same initializer/AE/P3 checkpoints, the same 4 training batches (`batch_size=4`, `seed=2026121601`), the same 18-tensor trainable generator parameter group, and the same 9 calibration timesteps `(0, 4, 9, 19, 24, 29, 39, 44, 49)` at both **initialization** and **step 1,000** (`/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/checkpoint_001000.pt`):
- **Perspective A (Actual training convention):** Independently sampled token-level `A` timesteps (`model.forward_loss(..., decoder=None)` with `timesteps=None`) and sequence-level `B` timesteps (`differentiable_physics_proxy(..., sequence_t=None)`), measured over 9 reproducible draws per batch (36 measurements).
- **Perspective B (Matched-timestep diagnostic):** Locally wrapped `model.DiffMLPs.nelbo_loss` via a context manager (`fixed_a_timestep`) inside `stage2_calibration.py`—without modifying any production file—to force `A` and `B` to use the exact same fixed diffusion timestep $k \in \{0,4,9,19,24,29,39,44,49\}$ while preserving masking, `reduce_sequence_vlb`, and parameter ownership.
- **Perspective C (Historical training logs):** Extracted all 10 logged `gradient_diagnostics` snapshots (steps 100–1000) from `/disk4/jaehoon/pidm_timestep_recovery_20261218/J3/training.jsonl` and recovered implied `c=1` ratios via $\|\nabla B_{c=1}\| = \|\nabla B_c\| / c_{\mathrm{PIDM}}$.

---

## 2. Verification

### Stage 1 Verification Gate
- **PIDM proxy extraction parity:** `extract_pidm_proxy.py` matched `/disk4/jaehoon/pidm_timestep_recovery_20261218/evaluation/per_motion_results.jsonl` sticking speed on all 896 `(panel_index, seed_slot, timestep)` records to **`0.00000000e+00 cm/s`**.
- **Record alignment & identical conditioning:** Verified 1-to-1 `record_index` alignment and exact equality of `valid_frame`, `valid_velocity`, `contact_state`, and `transition_class` across `recorded_ground_truth`, `AE_reconstruction`, `P0`, `Constant_J3`, and `PIDM_J3` on all 64 source motions.
- **Units & identities:** Verified `||velocity_xz_m_s|| * 100 == velocity_speed_cm_s` (max diff `0.000e+00 cm/s`), `pitch_rad_pred - pitch_rad_rec == pitch_residual_rad_pred - pitch_residual_rad_rec` (max diff `1.192e-07 rad`), and `|MSE - (Var + Bias^2)| < 1e-10` across every reported stratum.

### Stage 2 Verification Gate
- **Fixed-timestep `A` control:** Asserted on every Perspective B call that `DiffMLPs.nelbo_loss` received `timesteps=None` from `forward_loss` and injected `timesteps == k` for all tokens.
- **Native mixed-timestep preservation:** Verified Perspective A uses `sequence_t=None` and unmodified `nelbo_loss`.
- **Direct autograd scaling:** Verified $\|\nabla_\theta B(c)\| / (c \|\nabla_\theta B(1)\|)$ relative error:
  - Initialization: Perspective A = `3.03e-05`, Perspective B = `1.19e-04`.
  - Step 1,000: Perspective A = `6.18e-06`, Perspective B = `6.71e-05`.

---

## 3. Results

### Stage 1 — Empirical Error Variance vs. PIDM Schedule ($\Sigma_t / c_{\mathrm{PIDM}}$)

**`P0` (data-only generator) pooled standardized error variance $\mathrm{Var}(e_{j,t}) / \sigma_j^2$ vs. PIDM schedule:**

| Timestep $t$ | PIDM $\Sigma_t / c_{\mathrm{PIDM}}$ | Height Air | Height Contact | Pitch Flat | Pitch Other | Vel Sticking | Vel Sliding | Vel Free |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.737 | 0.018 | 0.024 | 0.065 | 0.027 | 1.326 | 0.295 | 0.189 |
| 4 | 3.938 | 0.062 | 0.098 | 0.287 | 0.099 | 2.972 | 0.786 | 0.585 |
| 9 | 10.041 | 0.129 | 0.200 | 0.523 | 0.195 | 4.818 | 1.309 | 1.199 |
| 19 | 24.780 | 0.385 | 0.373 | 0.841 | 0.392 | 8.867 | 2.374 | 2.956 |
| 29 | 47.726 | 1.048 | 0.536 | 1.125 | 0.700 | 13.861 | 3.412 | 4.747 |
| 39 | 102.059 | 3.815 | 0.895 | 1.347 | 1.178 | 15.491 | 3.359 | 6.728 |
| 49 | 619.728 | 9.069 | 0.867 | 1.154 | 1.500 | 7.490 | 1.814 | 7.835 |

- **AE reconstruction baseline:** `height/contact` RMSE = `1.70 mm` (`std_var = 0.0025`, `n_obs = 16,074`, `64` motions), `pitch/flat` RMSE = `0.00833 rad` (`std_var = 0.0067`, `n_obs = 11,224`, `62` motions), `vel/sticking` `std_mean_var = 0.1071` (`n_obs = 12,972`, `64` motions).
- **Motion-level 95% bootstrap CIs for `P0` standardized error variance (64 source motions):**
  - $t=0$: `height/contact` = `0.026 [0.019, 0.033]`, `pitch/flat` = `0.060 [0.049, 0.072]`, `vel/sticking` = `1.57 [1.09, 2.15]`.
  - $t=29$: `height/contact` = `0.555 [0.385, 0.788]`, `pitch/flat` = `0.892 [0.728, 1.074]`, `vel/sticking` = `14.61 [12.14, 17.31]`.
  - $t=49$: `height/contact` = `0.744 [0.534, 0.980]`, `pitch/flat` = `0.740 [0.569, 0.950]`, `vel/sticking` = `4.34 [2.87, 6.10]`.
- **Cross-model comparison (motion suppression vs. uncertainty):**
  - `Constant_J3` sticking velocity component SD drops with noise: `6.03 cm/s` ($t=0$) → `4.68 cm/s` ($t=29$) → `4.11 cm/s` ($t=49$, `std_var = 0.463`), whereas `P0` is `6.95` → `22.47` → `16.52 cm/s` and `PIDM_J3` is `6.57` → `15.31` → `7.43 cm/s`.
  - `P0` sticking velocity cross-component covariance `Cov(e_vx, e_vz)` is small (`-0.00014` at $t=0$, `+0.00257` at $t=29$, `-0.00442` at $t=49$ $\mathrm{m^2/s^2}$).
- **Error variance vs. marginal prediction variance (`P0`):**
  - At $t=0$, `height/contact` error variance is `1.5e-5 m^2` while marginal prediction variance is `2.94e-4 m^2` (19× larger, because valid motions vary around contact).
  - At $t=49$, `pitch/flat` error variance is `0.0120 rad^2` while marginal prediction variance shrinks to `0.00550 rad^2` (less than half the error variance, due to near-mean predictions).

![Empirical standardized error variance vs PIDM schedule](results/stage1_variance_vs_schedule.png)
![Error variance vs marginal variance and model comparison](results/stage1_error_vs_marginal_and_models.png)

### Stage 2 — `c_PIDM` Calibration Comparison

| Perspective | Median $\|\nabla A\|$ | Median $\|\nabla B_{c=1}\|$ | Median $r_{c=1}$ | Max $r_{c=1}$ | Median $\cos(A, B)$ | $c_{\mathrm{median}}$ | $c_{\mathrm{max}}$ | Selected $c_{\mathrm{PIDM}}$ | Criterion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Existing `calibrate.py` (Init: mixed $A$ / fixed $B$) | 29,944 | 132,331 | 7.082 | 124.19 | -0.0297 | 0.01059 | 0.001610 | **0.001610** | maximum |
| **A: Actual training** (Init: mixed $A$ / mixed $B$) | 30,067 | 254,536 | 10.032 | 33.20 | -0.0347 | 0.007476 | 0.006024 | **0.006024** | maximum |
| **A: Actual training** (Step 1000) | 39,688 | 172,087 | 5.248 | 24.59 | +0.0625 | 0.014292 | 0.008132 | **0.008132** | maximum |
| **B: Matched-$t$** (Init: fixed $A$ / fixed $B$) | 347 | 200,200 | 431.242 | 7760.50 | +0.0020 | 0.000174 | 0.000026 | **0.000026** | maximum |
| **B: Matched-$t$** (Step 1000) | 354 | 98,075 | 244.411 | 898.68 | +0.0012 | 0.000307 | 0.000223 | **0.000223** | maximum |
| **C: Historical logs** (Steps 100–1000, $c=1$ inferred) | 35,122 | 140,254 | 4.667 | 58.20 | +0.0031 | 0.016071 | 0.003436 | **0.003436** | maximum |

- **Why Perspective B diverges from `calibrate.py`:** In Perspective B (Init), $\|\nabla A\|$ drops by **46,600×** from $t=0$ (`471,069`) to $t=49$ (`10.1`), while $\|\nabla B_{c=1}\|$ drops by **55×** (`2,453,418` to `44,307`). Consequently, matched-$t$ `B/A` rises monotonically from `6.80` ($t=0$) to `5,983.6` ($t=49$), the opposite of `calibrate.py` (which divided fixed-$t$ `B` by mixed-$t$ `A`).
- **Actual training gradient ratio (Perspective C):** Under the applied `c_pidm = 0.0016104331`, the 10 logged training steps had median `B/A = 0.00752` (0.75%, 10× below the 7.5% median heuristic) and max `B/A = 0.0937` (9.37%).

![Stage 2 gradient ratio comparison](results/stage2_gradient_ratios.png)

---

## 4. Interpretation

1. **Does the PIDM variance schedule $\Sigma_t / c_{\mathrm{PIDM}}$ resemble empirical denoising uncertainty?**  
   **Measurement:** No. Under `P0`, standardized error variance differs by up to 55× across observation types at $t=0$ (`0.024` for contact height vs. `1.326` for sticking velocity), peaks at intermediate timesteps ($t=29$–$39$) for sticking/sliding velocity before dropping at $t=49$, and stays $\le 1.5$ for contact height and pitch even at $t=49$ where $\Sigma_{49}/c_{\mathrm{PIDM}} = 619.7$.  
   **Hypothesis:** Applying a single scalar $\Sigma_t / c_{\mathrm{PIDM}}$ across all observation modalities and timesteps likely over-attenuates high-noise velocity/height gradients relative to empirical uncertainty while leaving $t=0$ relatively unattenuated, though testing any alternative schedule requires separate controlled experiments.

2. **Is `c_PIDM = 0.0016104331` appropriately calibrated?**  
   **Measurement:** Under the actual mixed-timestep training convention (Perspective A), the existing heuristic selects `0.006024` at initialization (3.7× larger than `0.001610`), and historical logs (Perspective C) confirm the applied coefficient produced a median `B/A` ratio of only `0.75%`. The `0.001610` value was an artifact of `calibrate.py` comparing fixed-$t=0$ `B` against mixed-$t$ `A`. Meanwhile, Perspective B shows that timestep-matched `B/A` is actually smallest at $t=0$ (`6.80`) and largest at $t=49$ (`5,983.6`).

---

## 5. Reproduction & Checklist

### Reproduction Commands
```sh
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
export PYTHONPATH="$PWD"

# Stage 1: Extract PIDM proxy frame-level arrays & compute paired uncertainty
CUDA_VISIBLE_DEVICES=2 "$PY" -u research/pidm-uncertainty-and-calibration/extract_pidm_proxy.py
"$PY" -u research/pidm-uncertainty-and-calibration/stage1_uncertainty.py

# Stage 2: Calibration perspectives A, B, C
CUDA_VISIBLE_DEVICES=0 "$PY" -u research/pidm-uncertainty-and-calibration/stage2_calibration.py

# Plots & summary tables
"$PY" -u research/pidm-uncertainty-and-calibration/make_plots_and_tables.py
```

### Artifact Paths
- `research/pidm-uncertainty-and-calibration/REPORT.md`
- `research/pidm-uncertainty-and-calibration/results/stage1_uncertainty.json`
- `research/pidm-uncertainty-and-calibration/results/stage2_calibration.json`
- `research/pidm-uncertainty-and-calibration/results/calibration_comparison_table.json`
- `research/pidm-uncertainty-and-calibration/results/stage1_variance_vs_schedule.png`
- `research/pidm-uncertainty-and-calibration/results/stage1_error_vs_marginal_and_models.png`
- `research/pidm-uncertainty-and-calibration/results/stage2_gradient_ratios.png`
- External server cache: `/disk4/jaehoon/pidm_timestep_recovery_20261218/pidm_proxy_frame_level.npz`

### Deliverable & Verification Checklist
- [x] Separate research branch `research/pidm-uncertainty-and-calibration` created from `origin/research/pidm-timestep-recovery` (original branch untouched).
- [x] Stage 1 paired error analysis (`P0`, `Constant_J3`, `PIDM_J3`, `AE_reconstruction` vs. `recorded_ground_truth`) stratified by contact state and transition class.
- [x] Stage 1 verification gate (alignment, conditioning, units, `MSE = Var + Bias^2`, 64-motion bootstrap CIs).
- [x] Stage 2 calibration comparison across Perspectives A, B, and C at initialization and step 1,000.
- [x] Stage 2 verification gate (fixed-$t$ `A` control, native mixed-$t$ preservation, direct autograd scaling).
- [x] Plots, machine-readable JSONs, comparison table, and Markdown report (`REPORT.md`).
- [ ] Incomplete requirements: None.
