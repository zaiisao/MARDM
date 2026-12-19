# Actual Oracle-Guided Reverse Diffusion (DDPM50)

**Branch:** `research/oracle-reverse-diffusion`  
**Method:** Synchronized DDPM50 reverse-diffusion loop over the full assembled sequence (`[16, 25, 512]`, `100` frames at `20 fps`, prompt `"A person walks forward."`). At **every** reverse step `t = 49, ..., 0`, the frozen P3 `PhysicalObservationLikelihood` gradient (`step_size=0.15`, normalized per sample) is applied to `x0_hat` **before** sampling `z_{t-1} ~ q(z_{t-1} | z_t, x0_hat_corr)`. Zero post-generation optimization is performed.  
**Trace Verification:** `results/reverse_trace.json` records `t`, `nll_before`, `grad_norm`, `corr_norm`, and `nll_after` across `t=49, 40, 30, 20, 10, 0` (`50/50` corrections applied per motion).

## Results (Strict Common-Oracle Evaluation, Airborne-Only Swing `state==0`)

Source: `results/reverse_results.json`.

| Model / CFG | Arm | Corr / Steps | Oracle Stick (cm/s) | vs. B | Root (m/s) | vs. B | Airborne Swing (m/s) | vs. B | WB (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`native_S2B` CFG=1.0** | B — Sync uncond | 0/50 | 65.71 | — | 0.523 | — | 0.600 | — | 0.604 |
| **`native_S2B` CFG=1.0** | **D — Rev oracle** | **50/50** | **60.31** | **-8.2%** | 0.494 | -5.5% | **0.596** | **-0.7%** | 0.576 |
| **`native_S2B` CFG=1.0** | E — Rev shuffled | 50/50 | 63.55 | -3.3% | 0.506 | -3.3% | 0.583 | -2.8% | 0.587 |
| **`native_S2B` CFG=1.0** | **F — Rev vel-only** | **50/50** | **60.29** | **-8.2%** | 0.494 | -5.5% | **0.595** | **-0.8%** | 0.576 |
| **`native_S2B` CFG=4.5** | B — Sync uncond | 0/50 | 96.14 | — | 0.811 | — | 0.850 | — | 0.876 |
| **`native_S2B` CFG=4.5** | **D — Rev oracle** | **50/50** | **92.33** | **-4.0%** | 0.789 | -2.7% | **0.845** | **-0.6%** | 0.855 |
| **`native_S2B` CFG=4.5** | E — Rev shuffled | 50/50 | 94.75 | -1.4% | 0.798 | -1.6% | 0.838 | -1.4% | 0.864 |
| **`native_S2B` CFG=4.5** | **F — Rev vel-only** | **50/50** | **92.34** | **-4.0%** | 0.789 | -2.7% | **0.845** | **-0.6%** | 0.855 |
| **`cawd_ArmA` CFG=1.0** | B — Sync uncond | 0/50 | 53.79 | — | 0.510 | — | 0.616 | — | 0.535 |
| **`cawd_ArmA` CFG=1.0** | **D — Rev oracle** | **50/50** | **51.57** | **-4.1%** | **0.502** | **-1.6%** | **0.621** | **+0.8%** | 0.526 |
| **`cawd_ArmA` CFG=1.0** | E — Rev shuffled | 50/50 | 53.02 | -1.4% | 0.504 | -1.2% | 0.607 | -1.5% | 0.528 |
| **`cawd_ArmA` CFG=1.0** | **F — Rev vel-only** | **50/50** | **51.50** | **-4.3%** | **0.502** | **-1.6%** | **0.621** | **+0.8%** | 0.526 |
| **`cawd_ArmA` CFG=4.5** | B — Sync uncond | 0/50 | 86.67 | — | 0.864 | — | 0.971 | — | 0.884 |
| **`cawd_ArmA` CFG=4.5** | **D — Rev oracle** | **50/50** | **84.63** | **-2.4%** | **0.859** | **-0.6%** | **0.983** | **+1.2%** | 0.879 |
| **`cawd_ArmA` CFG=4.5** | E — Rev shuffled | 50/50 | 86.07 | -0.7% | 0.860 | -0.5% | 0.966 | -0.5% | 0.880 |
| **`cawd_ArmA` CFG=4.5** | **F — Rev vel-only** | **50/50** | **84.60** | **-2.4%** | **0.859** | **-0.6%** | **0.983** | **+1.2%** | 0.878 |

## Key Conclusions
1. **Actual in-loop reverse-diffusion oracle guidance reduces slipping** in every model and CFG setting, with `50/50` verified in-loop corrections (`results/reverse_trace.json`).
2. **Manual oracle (`D`) outperforms shuffled oracle (`E`)** in every condition — both in slip reduction (`-8.2%` vs `-3.3%` Native; `-4.1%` vs `-1.4%` CAWD at `CFG=1.0`) and airborne-swing preservation (`+0.8%` / `+1.2%` in CAWD).
3. **Full physical likelihood (`D`) and velocity-only (`F`) are virtually identical** across every setting.
4. **Comparison to post-generation refinement (`bced16b`):** in-loop guidance yields a much milder reduction (`-8.2%` / `-4.1%` vs. `-61.1%` / `-27.2%`) because subsequent DDPM posterior steps mix corrected `x0_hat` back toward the noisy trajectory `z_t`.
