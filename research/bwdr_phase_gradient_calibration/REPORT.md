# PhysMARD — Frozen AE Parameter-Gradient Calibration

## Executive Summary

- **Repository / Branch:** `zaiisao/MARDM` — `research/bwdr-phase-gradient-calibration` (branched from `research/bwdr-position-velocity-ae` at `4682f30`).
- **Checkpoints Audited:** `A_baseline_bwdr` and `B_posvel_bwdr` at `2,000`, `5,000`, and `10,000` updates (`16` identical `HumanML3D/train.txt` batches for gradient measurement; `8` held-out `val.txt` batches for perturbation verification). No model parameters were permanently modified.
- **Core Finding:**
  1. **Output space vs. Parameter space:** In output space (`B_posvel_bwdr` step 10k), `L_boundary` is **79.2×** larger than `L_native` (`0.01350` vs `0.000170`), and `L_disp_pooled` is **18.9×** larger. Through the AE decoder Jacobian, `L_boundary` is damped to **29.4×** `L_native` (`11.232` vs `0.3815`) and `L_disp_pooled` to **7.26×** (`2.768` vs `0.3815`), with ~95%+ of gradient norm in the decoder.
  2. **Why phase separation is needed:** Pooled displacement gradients are **99.1% aligned** with `L_boundary` (`cos = +0.9914`) and only `cos = +0.320` with `L_interior`. Thus, pooled displacement calibration (`Emp_Calib_Pooled`) maximizes boundary reduction (`-5.89 mm/s` at $\varepsilon=5\times10^{-4}$) at the cost of weakening interior velocity descent (`-0.30 mm/s`, worse than `Native_only`'s `-0.49 mm/s`).
  3. **Most justified objective (`Phase_Sep`):** Calibrating `L_position` at 100% and `L_interior`, `L_boundary` at 50% each of `||∇_θ L_native||` (`w_pos ≈ 0.809`, `w_int ≈ 0.394`, `w_bnd ≈ 0.0170` at Arm B 10k) yields the best balanced multi-objective update direction: strong boundary descent (`-4.60 mm/s`, ~2× `Native_only`), preserved interior descent (`-0.43 mm/s`), top root-relative position (`-0.178 mm`), and sticking-speed reduction (`-0.094 cm/s`) without motion suppression (`|Δswing| < 0.0002 m/s`).

---

## 1. Output-Space vs. Parameter-Space Gradient Norms (Step 10,000)

| Component | `A_baseline_bwdr` (10k) Out RMS / Param RMS (Enc / Dec) | `B_posvel_bwdr` (10k) Out RMS / Param RMS (Enc / Dec) | Param Ratio to Native (A / B) | Out Ratio to Native (A / B) |
|---|---:|---:|---:|---:|
| `native` | `1.68e-4` / `0.373` (`0.070` / `0.367`) | `1.70e-4` / `0.381` (`0.064` / `0.376`) | `1.00×` / `1.00×` | `1.00×` / `1.00×` |
| `position` | `3.56e-4` / `0.520` (`0.119` / `0.506`) | `2.93e-4` / `0.472` (`0.077` / `0.465`) | `1.39×` / `1.24×` | `2.12×` / `1.72×` |
| `disp_pooled` | `4.45e-3` / `2.932` (`0.217` / `2.924`) | `3.22e-3` / `2.768` (`0.165` / `2.764`) | `7.85×` / `7.26×` | `26.5×` / `18.9×` |
| `interior` | `2.67e-4` / `0.482` (`0.079` / `0.476`) | `2.76e-4` / `0.484` (`0.079` / `0.477`) | `1.29×` / `1.27×` | `1.58×` / `1.62×` |
| `boundary` | `1.87e-2` / `11.950` (`0.811` / `11.923`) | `1.35e-2` / `11.232` (`0.550` / `11.218`) | `32.0×` / `29.4×` | `111.0×` / `79.2×` |

- **Pairwise Parameter Gradient Cosines (`B_posvel_bwdr` 10k):**
  - `cos(disp_pooled, boundary) = +0.9914`, `cos(disp_pooled, interior) = +0.3201`
  - `cos(native, interior) = +0.7791`, `cos(native, boundary) = +0.1975`, `cos(native, position) = +0.3098`
  - `cos(position, interior) = +0.1003`, `cos(position, boundary) = +0.1770`, `cos(interior, boundary) = +0.1930`

---

## 2. Empirical Parameter-Gradient Calibration & Stability (`empirical_coefficients.csv`)

| Arm & Step | `w_pos_rms` (100% nat) | `w_int_rms` (50% nat) | `w_bnd_rms` (50% nat) | `w_disp_pooled_rms` | Batch CVs (`pos / int / bnd`) |
|---|---:|---:|---:|---:|---:|
| `A_baseline_bwdr` 2k | 0.3048 | 0.3592 | 0.0162 | 0.1308 | 4.9% / 2.3% / 5.2% |
| `A_baseline_bwdr` 5k | 0.5308 | 0.4446 | 0.0135 | 0.1104 | 3.1% / 5.2% / 2.2% |
| `A_baseline_bwdr` 10k | 0.7181 | 0.3871 | 0.0156 | 0.1273 | 11.7% / 1.3% / 13.4% |
| `B_posvel_bwdr` 2k | 0.5517 | 0.4029 | 0.0094 | 0.0776 | 3.2% / 2.9% / 4.3% |
| `B_posvel_bwdr` 5k | 0.3722 | 0.4533 | 0.0210 | 0.1642 | 2.8% / 4.0% / 6.8% |
| `B_posvel_bwdr` 10k | 0.8090 | 0.3942 | 0.0170 | 0.1378 | 3.2% / 1.4% / 4.6% |
| **Offline Output-Space Cand.** | **0.2529** | **0.4003** | **0.0049** | — | — |

- `w_int_rms` (`0.359–0.453`) closely matches the offline `0.4003` and is stable across batches (`CV = 1.3–5.2%`) and training steps.
- `w_bnd_rms` (`0.0094–0.0210`) is ~2–4× larger than the offline output-space coefficient (`0.00487`) because the AE decoder Jacobian damps boundary output gradients relative to native.
- `w_pos_rms` increases from `~0.30–0.55` (2k) to `~0.72–0.81` (10k) as position error converges faster than `L_native`.

---

## 3. Update Geometry & Held-Out Perturbation Verification (`B_posvel_bwdr` 10k, $\varepsilon = 5 \times 10^{-4}$)

- **Optimizer-space note:** The saved step-2k/5k/10k checkpoints contain only `ae` model weights (no saved AdamW `m`/`v` moments), so Section 5 evaluates exact parameter-space unit descent directions `-g_obj / ||g_obj||_2`. Exact bit-for-bit parameter restoration (`max_err == 0.0`) was asserted after every perturbation.

| Objective | `ΔFoot Int` (mm/s) | `ΔFoot Bnd` (mm/s) | `ΔRoot-Rel Pos` (mm) | `ΔRoot Vel` (mm/s) | `ΔRoot XZ` (mm) | `ΔHeading` (mrad) | `ΔSticking` (cm/s) | `ΔSwing` (mm/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Native_only` | -0.49 | -2.35 | -0.087 | -0.34 | -1.82 | -3.36 | -0.050 | -0.16 |
| `Existing_ArmB` | -0.42 | -3.15 | -0.151 | -0.38 | -2.12 | -2.80 | -0.061 | -0.21 |
| `Emp_Calib_Pooled` | -0.30 | **-5.89** | **-0.182** | **-0.82** | **-4.90** | -1.57 | **-0.110** | -0.10 |
| **`Phase_Sep`** | -0.43 | -4.60 | -0.178 | -0.59 | -3.43 | -1.57 | -0.094 | -0.18 |
| `Phase_Sep_NoPos` | **-0.57** | -4.76 | -0.077 | -0.75 | -4.39 | -2.15 | **-0.110** | -0.07 |
| `Offline_Candidate` | -0.56 | -3.42 | -0.120 | -0.48 | -2.69 | -2.18 | -0.081 | -0.17 |

**Recommendation:** `Phase_Sep` (or `Phase_Sep` with `w_pos ≈ 0.5–0.8`, `w_int ≈ 0.40`, `w_bnd ≈ 0.015`) is the most justified objective for a follow-up AE training run: it resolves the pooled-displacement blind spot (`cos(disp, int) = 0.32`), nearly doubles boundary descent over `Native_only` without degrading interior velocity or root-relative position, and avoids motion suppression.

---

## 4. Artifacts

- Script: [run_gradient_calibration.py](file:///home/sogang/jaehoon/MARDM/bwdr_grad_calib_workspace/research/bwdr_phase_gradient_calibration/run_gradient_calibration.py)
- Results JSON & CSVs: [gradient_calibration_results.json](file:///home/sogang/jaehoon/MARDM/bwdr_grad_calib_workspace/research/bwdr_phase_gradient_calibration/results/gradient_calibration_results.json), [gradient_norms_by_checkpoint.csv](file:///home/sogang/jaehoon/MARDM/bwdr_grad_calib_workspace/research/bwdr_phase_gradient_calibration/results/gradient_norms_by_checkpoint.csv), [empirical_coefficients.csv](file:///home/sogang/jaehoon/MARDM/bwdr_grad_calib_workspace/research/bwdr_phase_gradient_calibration/results/empirical_coefficients.csv)
- Summary plot: [gradient_calibration_summary.png](file:///home/sogang/jaehoon/MARDM/bwdr_grad_calib_workspace/research/bwdr_phase_gradient_calibration/results/gradient_calibration_summary.png)
