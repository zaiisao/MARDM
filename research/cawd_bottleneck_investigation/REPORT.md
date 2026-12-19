# CAWD-MARDM Frozen-Checkpoint Bottleneck Investigation

**Branch:** `research/cawd-bottleneck-investigation` (from `08eff8057100c929620785e1e86271961d2023f8`)  
**Scope:** Inference-only diagnostics on existing checkpoints, recorded motions, and generated arrays. No training, no architecture changes, no objective changes.

## Executive Summary

CAWD's poor raw generation at step 3,000 is **not** caused by CAWD losing its physical decoupling inside the autoencoder, nor primarily by padded AE encoding. Instead, the evidence points to two primary factors:

1. **Severe under-training at 3,000 updates (shared with native MARDM).** On the exact same 64-motion panel (`MAR=18`, `DDPM50`), the matched native `S2-B` step-3,000 baseline also explodes under `CFG=4.5` (`106.55 cm/s` near-ground foot speed, `531.13 m/s³` jerk, `root_speed=0.785 m/s`).
2. **Higher latent effective dimensionality and lower temporal autocorrelation in CAWD.** `F_cawd_10k` preserves physical decoupling in latent space (`cos(root, world_foot) = +0.057` vs `+0.328` for `E_native_10k`), but spreads variance across more latent dimensions (`effective_dim_entropy = 47.96` vs `29.36`) with lower lag-1 temporal correlation (`0.552` vs `0.786`) and a larger terminal mean shift (`3.09` vs `2.70`), making it harder for the under-trained 3k denoiser to model accurately.

---

## 1. Matched-Budget Native Baseline (`S2-B`, Step 3,000)

Evaluated checkpoint: `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar` (64 motions, `MAR=18`, `DDPM50`).  
*Caveat:* `S2-B` uses the mature pretrained native AE (`Ref_pretrained_native`), whereas `CAWD-MARDM` uses the 10k-step `F_cawd_10k` AE.

| Model (Step 3,000) | Weights | CFG | Near-Ground (cm/s) | SD (cm/s) | q50 / q90 (cm/s) | Root Speed (m/s) | Whole-Body (m/s) | Jerk (m/s³) | Cancel Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native `S2-B` (pooled) | raw | 1.0 | 32.60 | 58.59 | 14.14 / 69.15 | 0.324 | 0.452 | 102.21 | 0.412 |
| Native `S2-B` (pooled) | raw | 4.5 | **106.55** | 142.34 | 61.45 / 247.66 | 0.785 | 1.280 | **531.13** | 0.339 |
| Native `S2-B` (pooled) | ema | 1.0 | 24.18 | 55.28 | 7.76 / 47.66 | 0.337 | 0.431 | 70.38 | 0.475 |
| Native `S2-B` (pooled) | ema | 4.5 | 47.62 | 76.42 | 20.77 / 119.08 | 0.513 | 0.721 | 173.04 | 0.434 |
| CAWD-MARDM (per-motion) | raw | 1.0 | 65.32 | 68.60 | 44.56 / 133.23 | — | — | — | 0.371 |
| CAWD-MARDM (per-motion) | raw | 4.5 | 102.91 | 115.27 | 67.40 / 195.76 | — | — | — | 0.343 |
| CAWD-MARDM (per-motion) | ema | 1.0 | 28.26 | 3.86 | 27.50 / 33.44 | — | — | — | 0.318 |
| CAWD-MARDM (per-motion) | ema | 4.5 | 27.61 | 4.73 | 26.67 / 34.75 | — | — | — | 0.319 |

*Source:* `results/part2_native_s2b_comparison.json` and `results/part1_diagnostics.json`.

**Outlier concentration (`part1_diagnostics.json`):**
- `cawd_mardm_raw_gen_cfg1.0.npz`: `no_top10% = 46.58 cm/s` vs `top10% = 217.91 cm/s`.
- `cawd_mardm_raw_gen_cfg4.5.npz`: `no_top10% = 72.31 cm/s` vs `top10% = 352.07 cm/s`.
- `cawd_mardm_gen_cfg1.0.npz` (EMA): `no_top10% = 27.31 cm/s` vs `top10% = 36.00 cm/s`.
- `cawd_mardm_gen_cfg4.5.npz` (EMA): `no_top10% = 26.38 cm/s` vs `top10% = 37.69 cm/s`.

---

## 2. Does CAWD's Physical Structure Survive AE Encoding?

Measured on 12 validation motions (`results/part1_diagnostics.json`):

| AE Checkpoint | Root Vel Grad Norm | Foot Vel Grad Norm | `cos(root, rel_foot)` | `cos(root, world_foot)` | Cross-Token Offdiag / Diag |
|---|---:|---:|---:|---:|---:|
| **`F_cawd_10k`** | 0.086 | 0.242 | -0.287 | **+0.057** | **1.040** |
| `E_native_10k` | 0.244 | 0.554 | -0.124 | +0.328 | 1.466 |
| `Ref_pretrained_native` | 0.537 | 1.662 | -0.047 | +0.278 | 1.178 |

**Conclusion:** **Yes.** CAWD's near-orthogonality between root velocity and world-foot velocity (`+0.057` vs `+0.328`/`+0.278`) and reduced cross-token Jacobian entanglement (`1.040` vs `1.466`) both **survive AE encoding**.

---

## 3. Native vs. CAWD Latent Distribution Complexity

Measured on 64 validation motions (2,390 valid tokens, `results/part1_diagnostics.json`):

| AE Checkpoint | Std (min / med / max) | Eff. Dim (Entropy) | Participation Ratio | Anisotropy (`eig_max/p10`) | Lag-1 Autocorr | Kurtosis | `>3σ` Frac | Term Shift Norm | Term/Int Std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F_cawd_10k`** | 0.251 / 0.496 / 1.240 | **47.96** | **22.45** | 87,904 | **0.552** | 8.84 | 1.63% | **3.09** | 0.951 |
| `E_native_10k` | 0.135 / 0.305 / 1.166 | 29.36 | 12.90 | 344,875 | 0.786 | 8.77 | 1.48% | 2.70 | 0.901 |
| `Ref_pretrained_native` | 0.044 / 0.081 / 1.371 | 32.38 | 14.07 | 73,655 | 0.755 | 13.15 | 1.82% | 1.86 | 1.146 |

**Conclusion:** CAWD's latent space is substantially **less temporally redundant** (`lag1_autocorr = 0.552` vs `0.786`) and **higher effective dimensionality** (`47.96` vs `29.36`), with a larger terminal token shift (`3.09` vs `2.70`/`1.86`).

---

## 4. Padding Impact on Frozen CAWD-MARDM Denoiser

Measured on 9 validation motions (`results/part1_diagnostics.json`):
- `unpadded_loss_mean`: `0.07210`
- `padded_loss_mean`: `0.07183`
- `abs_diff_mean`: **`0.00027` (0.38%)**

**Conclusion:** Padding mismatch is a **minor secondary effect** on the denoising loss.

---

## 5. Summary Verdict Table

| Hypothesis | Status | Evidence |
|---|---|---|
| Raw `CFG=4.5` blowup is unique to CAWD | **Contradicted** | Native `S2-B` raw `CFG=4.5` blows up to `106.55 cm/s` and `531.13 m/s³` jerk |
| CAWD loses physical decoupling in AE latent space | **Contradicted** | `cos(root, world_foot)=+0.057` vs `+0.328` (`E_native_10k`) |
| Padded AE encoding causes the generation failure | **Secondary / Minor** | Denoiser loss differs by `0.00027` (0.38%) |
| CAWD latent space is harder to model at 3k updates | **Supported** | Eff. dim `47.96` vs `29.36`; lag-1 autocorr `0.552` vs `0.786`; term shift `3.09` vs `1.86` |
| Raw `CAWD-MARDM` mean is inflated by extreme outliers | **Supported** | `CFG=1.0`: `no_top10%=46.58` vs `top10%=217.91 cm/s`; `CFG=4.5`: `72.31` vs `352.07 cm/s` |
| Full converged comparison (e.g., 50k–100k steps) | **Unresolved** | Only step-3,000 checkpoints were evaluated |

## Recommended Next Step

Do **not** redesign CAWD or add auxiliary physical losses yet. First train a **matched-budget longer run** (or compare `EMA` decay adjusted for shorter budgets) so the denoiser actually converges on CAWD's higher-dimensional, lower-autocorrelation latent space, and evaluate `CFG=1.0` alongside `CFG=4.5` on the same panel.
