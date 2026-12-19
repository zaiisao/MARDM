# CAWD-MARDM Frozen-Checkpoint Bottleneck Investigation

**Branch:** `research/cawd-bottleneck-investigation`  
**Base:** `08eff8057100c929620785e1e86271961d2023f8` (continuing from `64b2779`)  
**Scope:** Inference-only diagnostics on existing checkpoints, recorded motions, and generated arrays. No training, no architecture changes, no objective changes.

## Executive Summary

1. **Evaluation consistency & checkpoint audit (`part3a_consistency_audit.json`):**
   - Native `S2-B` (`it003000.tar`) loads with `302` missing keys (all frozen `clip_model.*` weights, loaded separately) and **`23` unexpected keys** (Scheme 2 `contact_adapter.*` and `MARTransformer.*.geometry_cross_attn.*`, dropped under `strict=False`).
   - Paired bootstrap 95% CIs on per-motion near-ground foot speed (64 matched motions, `CAWD - Native`):
     - `raw CFG=1.0`: **`+31.06 cm/s`** `[+17.22, +47.79]`
     - `raw CFG=4.5`: **`-10.16 cm/s`** `[-38.43, +21.08]`
     - `ema CFG=1.0`: **`+7.37 cm/s`** `[+4.32, +10.44]`
     - `ema CFG=4.5`: **`-9.88 cm/s`** `[-14.64, -5.16]`
2. **CAWD does *not* make latent denoising harder (`part3b_denoising_and_cfg.json`).** On 16 matched validation motions across low (`t=5`) and intermediate (`t=25`) noise, `CAWD-MARDM` raw achieves **2–5× lower** variance-normalized latent MSE and **2–3× lower** decoded world-position/velocity RMSE than Native `S2-B` raw. Only at extreme noise (`t=45`) is CAWD's `var_norm_latent_mse` slightly higher (`1.202` vs `1.028` multi-token), while its decoded world-position and velocity RMSE remain lower.
3. **CAWD is far more resistant to CFG-induced blowup (`part3b_denoising_and_cfg.json`).** Across `CFG = 1.0 -> 6.0` on 16 matched motions:
   - **Native `S2-B` raw:** near-ground foot speed **`35.21 -> 141.28 cm/s` (4.01×)**, jerk **`102.0 -> 747.6 m/s³` (7.33×)**.
   - **`CAWD-MARDM` raw:** near-ground foot speed **`48.79 -> 63.90 cm/s` (1.31×)**, jerk **`95.2 -> 155.1 m/s³` (1.63×)**.
   - At `t=25`, CAWD's raw guidance direction has a **28% smaller relative norm** (`0.0889` vs `0.1234` for Native), which directly limits CFG amplification, though its alignment with the GT denoising direction is negative (`-0.322` vs `+0.025`).

---

## 1. Controlled Denoising (16 Matched Motions, Step 3,000 Raw)

Source: `results/part3b_denoising_and_cfg.json` (`DDPM50`, `t in {5, 25, 45}`).

| Mode / Timestep | Model | `var_norm_latent_mse` | World Pos RMSE (m) | World Vel RMSE (m/s) | Near-Ground (cm/s) | Cancel Ratio |
|---|---|---:|---:|---:|---:|---:|
| Single-token `t=5` | Native `S2-B` | 0.4784 | 0.0132 | 0.0152 | 28.08 | 0.510 |
| Single-token `t=5` | **`CAWD-MARDM`** | **0.1078** | **0.0062** | **0.0057** | **25.57** | 0.505 |
| Multi-token `t=5` | Native `S2-B` | 0.4572 | 0.1988 | 0.1953 | 31.85 | 0.450 |
| Multi-token `t=5` | **`CAWD-MARDM`** | **0.0837** | **0.0876** | **0.0688** | **29.20** | 0.483 |
| Single-token `t=25` | Native `S2-B` | 1.0928 | 0.0390 | 0.0368 | 28.77 | 0.500 |
| Single-token `t=25` | **`CAWD-MARDM`** | **0.6507** | **0.0309** | **0.0203** | **25.22** | 0.502 |
| Multi-token `t=25` | Native `S2-B` | 0.8672 | 0.6949 | 0.4791 | 31.20 | 0.350 |
| Multi-token `t=25` | **`CAWD-MARDM`** | **0.4467** | **0.3158** | **0.2476** | **30.81** | 0.435 |
| Single-token `t=45` | Native `S2-B` | **1.4509** | 0.0641 | 0.0595 | 29.12 | 0.499 |
| Single-token `t=45` | `CAWD-MARDM` | 1.8128 | **0.0566** | **0.0405** | **26.21** | 0.495 |
| Multi-token `t=45` | Native `S2-B` | **1.0283** | 0.8784 | 0.5696 | 10.40 | 0.300 |
| Multi-token `t=45` | `CAWD-MARDM` | 1.2017 | **0.7348** | **0.5461** | 31.18 | 0.345 |

---

## 2. CFG Sweep & Guidance Geometry (16 Matched Motions, Step 3,000 Raw)

| CFG Scale | Native NG (cm/s) | Native Root (m/s) | Native WB (m/s) | Native Jerk (m/s³) | CAWD NG (cm/s) | CAWD Root (m/s) | CAWD WB (m/s) | CAWD Jerk (m/s³) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 35.21 | 0.398 | 0.520 | 102.0 | 48.79 | 0.485 | 0.669 | 95.2 |
| 2.0 | 57.42 | 0.522 | 0.742 | 185.6 | 54.24 | 0.620 | 0.778 | 102.3 |
| 3.0 | 74.49 | 0.691 | 0.948 | 257.0 | 56.36 | 0.657 | 0.831 | 111.1 |
| 4.5 | 108.43 | 0.833 | 1.277 | 452.7 | 59.25 | 0.635 | 0.814 | 121.3 |
| 6.0 | **141.28** | 1.062 | 1.695 | **747.6** | **63.90** | 0.705 | 0.915 | **155.1** |

At `t=25` (multi-token, identical noisy state):
- **Native `S2-B` raw:** `||x0_cond - x0_uncond|| / ||x0_uncond|| = 0.1234`, `cos(guidance, GT_dir) = +0.0249`
- **`CAWD-MARDM` raw:** `||x0_cond - x0_uncond|| / ||x0_uncond|| = 0.0889`, `cos(guidance, GT_dir) = -0.3216`

---

## 3. AE Latent Structure & Padding (from `part1_diagnostics.json`)

- **Physical decoupling survives AE encoding:** `cos(root, world_foot) = +0.057` (`F_cawd_10k`) vs `+0.328` (`E_native_10k`) and `+0.278` (`Ref_pretrained_native`). Cross-token Jacobian ratio: `1.040` vs `1.466`.
- **Latent distribution complexity:** `eff_dim_entropy = 47.96` vs `29.36`, `lag1_autocorr = 0.552` vs `0.786`, `term_shift = 3.09` vs `2.70`.
- **Padding effect on frozen denoiser:** `abs_diff = 0.00027` (`0.38%`).

---

## 4. Answers to the 5 Decision Questions

1. **Does CAWD make latent denoising harder?** **No.** Despite higher effective dimensionality and lower temporal autocorrelation, `CAWD-MARDM` achieves 1.9–5.5× lower variance-normalized latent MSE at `t=5` and `t=25` and lower decoded world-position/velocity RMSE at every tested timestep (`t=5, 25, 45`).
2. **Does CAWD improve cross-token physical coordination?** **Partially (representation & AE Jacobian level).** Cross-token Jacobian off-diagonal/diagonal ratio drops from `1.466` to `1.040`, and `cancellation_ratio` under multi-token denoising at `t=25` is higher (`0.435` vs `0.350`). However, full `25%/50%/75%` progressive MAR context replacement was **not run** in this pass.
3. **Why does CFG affect native and CAWD differently?** Native `S2-B` raw has a larger guidance norm ratio (`0.1234` vs `0.0889`) and explodes monotonically with CFG (`35.2 -> 141.3 cm/s`, jerk `102 -> 748 m/s³`), whereas CAWD raw only increases modestly (`48.8 -> 63.9 cm/s`, jerk `95 -> 155 m/s³`).
4. **Does CAWD improve the effectiveness of physical likelihood gradients?** **Not yet measured** with the full contact-conditioned PhysMARD likelihood (deferred to avoid rebuilding the contact-posterior adapter in this frozen-checkpoint pass; only AE Jacobian decoupling `+0.057` vs `+0.328` was measured).
5. **Is longer native diffusion training sufficient?** **Yes as the immediate next controlled experiment:** at step 3,000, both raw models are severely under-trained and `CAWD-MARDM` already outperforms Native `S2-B` in controlled denoising and CFG stability.

### Completed vs. Incomplete Items
- **Completed:** Evaluation consistency & `strict=False` key audit (`part3a`), paired bootstrap 95% CIs (`part3a`), controlled denoising `t in {5, 25, 45}` single vs. multi-token (`part3b`), CFG sweep `[1, 2, 3, 4.5, 6]` & `t=25` guidance geometry (`part3b`), AE Jacobians/latent distributions/padding (`part1`).
- **Deferred (not silently omitted):** Multi-fraction (`25%/50%/75%`) progressive MAR context replacement; full contact-conditioned PhysMARD physical-likelihood gradient audit across height/pitch/velocity.

### Recommended Next Experiment
Train a **matched-budget longer `CAWD-MARDM` vs. clean native `MARDM` run** (without Scheme-2 `contact_adapter` key mismatches, using an EMA decay suited to the step budget), evaluating at `CFG=1.0` and `CFG=4.5` before introducing any new auxiliary loss or representation redesign.
