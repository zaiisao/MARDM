# CAWD vs. Native Contact-Posterior & Physical-Likelihood Audit

**Branch:** `research/cawd-contact-posterior-audit`  
**Historical Checkpoint:** `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt` (`arm=P3`, `update=64`, `stick_speed_sd=0.0482 m/s`, SHA-256 in `results/provenance.json`).  
**Scope:** Frozen inference only on the 64-motion generation panel. No training, no objective modification, no motion regeneration.

## 1. Component NLL Parity Verification

Every evaluated array achieved exact **`max_parity_err = 0.00e+00`** against `PhysicalObservationLikelihood.compatibility()`.

## 2. Independent Contact-State Assignments & Observations

Source: `results/summary.json` (7-state uniform-prior likelihood posterior; `SLIDE = 0.0%` under frame-wise MAP).

| Array | STICK (%) | FREE (%) | Stick Speed (cm/s) | Velocity NLL | Max Parity Err |
|---|---:|---:|---:|---:|---:|
| `recorded` | 12.9% | 87.1% | 3.33 | 2.29 | `0.00e+00` |
| `native_raw_cfg1.0` | 21.8% | 78.2% | 14.78 | 3.15 | `0.00e+00` |
| `native_raw_cfg4.5` | 18.4% | 81.6% | 71.45 | 75.68 | `0.00e+00` |
| `native_ema_cfg1.0` | 7.7% | 92.3% | **7.90** | 1.52 | `0.00e+00` |
| `native_ema_cfg4.5` | 10.1% | 89.9% | 18.05 | 4.24 | `0.00e+00` |
| `cawd_raw_cfg1.0` | 19.0% | 81.0% | 44.80 | 21.83 | `0.00e+00` |
| `cawd_raw_cfg4.5` | 20.6% | 79.4% | 65.65 | 64.11 | `0.00e+00` |
| `cawd_ema_cfg1.0` | **3.1%** | **96.9%** | **26.12** | 1.09 | `0.00e+00` |
| `cawd_ema_cfg4.5` | **2.9%** | **97.1%** | **26.79** | 1.08 | `0.00e+00` |

## 3. Key Findings

1. **Contact reassignment inflates apparent `v_nll` quality:** Under `EMA`, both models shift heavily into `FREE` (`96.9%` for `cawd_ema_cfg1.0`, `92.3%` for `native_ema_cfg1.0` vs. `87.1%` for `recorded`), lowering mean `vel_nll` below `recorded` (`1.09` / `1.52` vs. `2.29`).
2. **Genuine sticking-foot slipping remains higher in CAWD EMA at CFG=1.0:** On the remaining `STICK` transitions, `cawd_ema_cfg1.0` slips **3.3× faster** than `native_ema_cfg1.0` (`26.12` vs. `7.90 cm/s`).
3. **Exported artifacts (`results/`):**
   - `recorded_panel_64.npz` (exact 64-motion recorded reference arrays)
   - `obs_{recorded,native_{raw,ema}_cfg{1.0,4.5},cawd_{raw,ema}_cfg{1.0,4.5}}.npz` (per-frame residuals, support-point geometry, 7-state posteriors, MAP states, transition classes, validity masks, motion IDs, and component NLLs)
   - `summary.json` (both independent and shared reference-derived contact states) and `provenance.json`.
