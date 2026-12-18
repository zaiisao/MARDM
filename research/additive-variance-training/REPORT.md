# Controlled `Additive J3` Training (`S_j + V_cent(j, t)`) Evaluation Report

**Branch:** `research/additive-variance-training` (branched from `research/additive-vs-affine-gradient-diagnostic`)  
**Training Run:** `/disk4/jaehoon/additive_variance_training_20261218/J3` (1,000 updates, `seed=2026121601`, `batch_size=4`, frozen `P3` tolerances, frozen training-side `V_cent(j, t)` schedule over `t=0..49`, no `c_PIDM` or $\Sigma_t^{-1}$).

---

## 1. Executive Conclusions

1. **Comparison against `P0`, `Constant J3`, and `PIDM J3` (CFG=1):**
   - `Additive J3` (step 1,000) eliminates `PIDM J3`'s sticking-speed regression (`23.80 → 20.48 cm/s` teacher; `23.66 → 19.36 cm/s` text-prior), matching `Constant J3` (`20.21` / `19.23 cm/s`) while achieving the **lowest physical NLL** (`11.32` teacher vs. `11.67` `Constant J3`, `15.70` `PIDM J3`, `22.79` `P0`), lowest foot jitter (`3.57 cm`), and lowest foot drift (`27.79 cm/s`).
   - On text-prior CFG=1, `Additive J3` also slightly improves semantic/quality scores over `Constant J3` (`CLIP`: `0.438` vs `0.406`; `matching_distance`: `5.383` vs `5.717`; `FID`: `13.17` vs `14.13`; `R1`: `0.188` vs `0.180`).
2. **Are generated residuals statistically compatible with the unchanged target Gaussian?**
   - **Only partially (`contact_height`, `flat_pitch`, `slide_vx`), and NOT for sticking velocity or airborne height:**
     - `contact_height` (`emp_sd = 0.0320` vs `target_sd = 0.0253 m`, `z_sd = 1.26`, `|z|>2 = 4.5%`), `flat_pitch` (`z_sd = 1.21`, `|z|>2 = 6.0%`), and `slide_vx` (`z_sd = 1.17`, `|z|>2 = 4.1%`) are reasonably close to the target Gaussian, though slightly heavy-tailed (`|z|>3 = 2.5%–3.4%`).
     - **`stick_vx` and `stick_vz` remain severely over-dispersed and non-Gaussian** (`z_sd = 3.47` and `6.57`, `|z|>3 = 7.5%` and `9.7%`, `p95 = +4.07` SDs, `stick_speed > 5 cm/s = 49.6%`).
     - **`air_height` is shifted downward** (`emp_mean = -0.0210 m` vs `target_mean = +0.1164 m`, `p50 = -1.79` SDs).
     - **`free_vx` and `other_pitch` are under-dispersed** (`z_sd = 0.48` and `0.65`) due to **motion suppression**.
3. **Motion suppression vs. physical improvement:**
   - Across `step 100 → 300 → 1000`, `Additive J3` converges to essentially the same physical/motion-suppression trade-off as `Constant J3`: `root_speed` drops from `0.296 m/s` (`P0`) to `0.162 m/s` (`Additive J3`), `wb_vel_rms` drops from `0.228` to `0.147 m/s`, and `FID` increases from `2.40` to `11.57`. Thus, fixing the variance schedule alone (`S_j + V_cent`) stabilizes training and outperforms `PIDM J3`, but does **not** break the underlying motion-suppression trade-off.

---

## 2. Motion-Level & Semantic Summary (64-Motion Independent Panel, CFG=1)

| Model | Cond | Stick Speed (cm/s) | Disp (cm) | Drift (cm/s) | Jitter (cm) | Root Speed (m/s) | WB Vel (m/s) | Phys NLL | Match Dist | CLIP Cos | FID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0` | Teacher | 34.38 | 18.14 | 43.82 | 5.49 | 0.296 | 0.228 | 22.79 | 3.664 | 0.545 | 2.40 |
| `Constant_J3` | Teacher | 20.21 | 10.50 | 28.44 | 3.84 | 0.161 | 0.141 | 11.67 | 5.411 | 0.437 | 11.66 |
| `PIDM_J3` | Teacher | 23.80 | 13.67 | 31.65 | 4.22 | 0.194 | 0.169 | 15.70 | 4.938 | 0.477 | 9.05 |
| `Additive_J3` (100) | Teacher | 31.01 | 16.85 | 39.89 | 4.98 | 0.265 | 0.210 | 19.79 | 3.863 | 0.546 | 3.53 |
| `Additive_J3` (300) | Teacher | 22.26 | 12.34 | 30.61 | 4.18 | 0.187 | 0.162 | 13.81 | 4.827 | 0.484 | 9.54 |
| `Additive_J3` (1000) | Teacher | **20.48** | **10.77** | **27.79** | **3.57** | 0.162 | 0.147 | **11.32** | 5.288 | 0.457 | 11.57 |
| `P0` | Text | 35.10 | 19.07 | 44.02 | 5.41 | 0.304 | 0.228 | 25.67 | 4.023 | 0.540 | 2.52 |
| `Constant_J3` | Text | 19.23 | 10.61 | 25.69 | 3.25 | 0.157 | 0.138 | 10.69 | 5.717 | 0.406 | 14.13 |
| `PIDM_J3` | Text | 23.66 | 13.65 | 30.28 | 3.82 | 0.193 | 0.170 | 15.82 | 5.011 | 0.480 | 9.16 |
| `Additive_J3` (1000) | Text | **19.36** | **10.90** | **25.45** | **3.13** | 0.159 | 0.145 | **10.70** | 5.383 | 0.438 | 13.17 |

**By motion category (Teacher CFG=1, sticking speed cm/s | root speed m/s):**
- `walking`: `P0 = 62.7 (0.52)` | `Constant_J3 = 35.1 (0.28)` | `PIDM_J3 = 40.3 (0.31)` | `Additive_J3 = 32.6 (0.25)`
- `running`: `P0 = 52.9 (0.57)` | `Constant_J3 = 41.3 (0.37)` | `PIDM_J3 = 44.7 (0.42)` | `Additive_J3 = 41.8 (0.38)`
- `dancing`: `P0 = 37.6 (0.32)` | `Constant_J3 = 15.4 (0.12)` | `PIDM_J3 = 17.0 (0.15)` | `Additive_J3 = 16.7 (0.14)`
- `jumping`: `P0 = 35.3 (0.26)` | `Constant_J3 = 21.7 (0.16)` | `PIDM_J3 = 26.9 (0.21)` | `Additive_J3 = 20.7 (0.16)`
- `stationary`: `P0 = 10.8 (0.08)` | `Constant_J3 = 5.9 (0.04)` | `PIDM_J3 = 8.3 (0.06)` | `Additive_J3 = 6.0 (0.04)`

---

## 3. Target-Gaussian Compatibility (Teacher CFG=1, Pooled)

| Residual | Target ($\mu, \sigma$) | `P0` ($\hat\sigma$, $z_{\mathrm{sd}}$, NLL) | `Constant J3` ($\hat\sigma$, $z_{\mathrm{sd}}$, NLL) | `PIDM J3` ($\hat\sigma$, $z_{\mathrm{sd}}$, NLL) | `Additive J3` ($\hat\sigma$, $z_{\mathrm{sd}}$, NLL) | `Additive J3` $\|z\|>2$ / $>3$ |
|---|---|---:|---:|---:|---:|---:|
| `air_height` (m) | (0.1164, 0.0691) | 0.169, 2.45, 1.39 | 0.071, 1.03, 0.61 | 0.103, 1.49, 0.85 | 0.081, 1.17, 0.92 | 30.4% / 9.8% |
| `contact_height` (m) | (0.0000, 0.0253) | 0.045, 1.78, -1.15 | 0.031, 1.22, -1.99 | 0.074, 2.92, 1.50 | 0.032, 1.26, -1.94 | 4.5% / 2.5% |
| `flat_pitch` (rad) | (0.0000, 0.1021) | 0.183, 1.79, 0.41 | 0.125, 1.22, -0.54 | 0.156, 1.53, -0.06 | 0.123, 1.21, -0.53 | 6.0% / 3.4% |
| `other_pitch` (rad) | (0.0000, 0.2988) | 0.314, 1.05, 0.34 | 0.200, 0.67, -0.06 | 0.268, 0.90, 0.12 | 0.194, 0.65, -0.08 | 2.1% / 0.2% |
| `stick_vx` (m/s) | (0.0000, 0.0604) | 0.404, 6.69, 20.55 | 0.208, 3.44, 4.05 | 0.243, 4.02, 6.21 | 0.210, 3.47, 4.16 | 11.6% / 7.5% |
| `stick_vz` (m/s) | (0.0000, 0.0604) | 0.541, 8.96, 38.54 | 0.404, 6.69, 20.73 | 0.449, 7.44, 26.18 | 0.396, 6.57, 19.91 | 14.1% / 9.7% |
| `slide_vx` (m/s) | (0.0000, 0.2213) | 0.575, 2.60, 2.79 | 0.255, 1.15, 0.07 | 0.321, 1.45, 0.46 | 0.259, 1.17, 0.10 | 4.1% / 2.8% |
| `free_vx` (m/s) | (0.0000, 0.4998) | 0.610, 1.22, 0.97 | 0.247, 0.49, 0.35 | 0.374, 0.75, 0.51 | 0.241, 0.48, 0.34 | 1.3% / 0.5% |

![Target Gaussian Overlays (Teacher CFG=1)](results/residual_overlays_teacher_cfg1.png)
![Training Curves](results/training_curves.png)

---

## 4. Artifacts & Reproduction
- **Implementation:** `models/PhysMARD.py`, `train_physmard.py`, [estimate_training_schedule.py](estimate_training_schedule.py), [additive_schedule.json](additive_schedule.json)
- **Evaluation & Plots:** [evaluate_additive.py](evaluate_additive.py), [make_additive_plots_and_videos.py](make_additive_plots_and_videos.py), [results/evaluation_summary.json](results/evaluation_summary.json), [results/training.jsonl](results/training.jsonl)
- **Videos:** [results/videos/manifest.json](results/videos/manifest.json)
