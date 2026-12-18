# MDM vs. MARDM — Frozen-Checkpoint Physical Distribution Diagnostic

**Branch:** `research/mdm-proxy-distribution-control`  
**MDM Checkpoint:** `/home/sogang/jaehoon/motion-diffusion-model/save/humanml_enc_512_50steps/model000750000.pt` (`trans_enc`, `diffusion_steps=50`, `cosine` schedule, `CFG=1`, `seed=20261219`)  
**Panel:** 32 stratified motions from `selected_panel.json` (4–5 per category across all 7 categories, `max_crop_err = 1.192e-7` vs. `validation_reference_panel_256.npz`). Both MDM and MARDM use the exact same 50-step `cosine` `alphas_cumprod` schedule, so `t ∈ {0, 4, 9, 19, 29, 39, 49}` match 1-to-1 in cumulative alpha and log-SNR.

---

## 1. Central Answer

**Yes — under the matched external-contact evaluation protocol, pretrained MDM exhibits an equally large (in fact, slightly larger) estimator-to-generation discrepancy (`7.66×` SD ratio, `58.67×` variance ratio) than MARDM `P0` (`5.76×` SD ratio, `33.22×` variance ratio).**

However, **two critical confounding factors** must be separated:
1. **Unconditional / text-only step-timing mismatch:** MDM is not contact-conditioned (`CFG=1`, text-only). When MDM generates from Gaussian noise (`D`), its generated footsteps do not align with the external recorded contact schedule (`54.64 cm/s` component SD, `29.17 cm/s` mean speed). In contrast, forward-noised denoising proxies (`B` and `C`) anchor the recorded motion's phase/timing in $x_t$, keeping `comp_sd` at `7.13 cm/s` ($t=0$) and `9.11 cm/s` ($t=29$). Along MDM's actual reverse trajectory (`D_traj_x0`), `comp_sd` is already `53.22 cm/s` at $t=39$.
2. **Contact-definition sensitivity:** Evaluating the exact same MDM full-generation motions (`D`) with `P3`-inferred contact states yields `comp_sd = 4.20 cm/s` (`exceed_20 = 0.37%`), because `P3` infers `STICK` labels using velocity cues (circularity) when step timing shifts. Meanwhile, a geometric ankle-height mask (`ankle_y <= 0.06 m`, `n=613` extreme frames) yields `102.96 cm/s` because HumanML3D ankle joints sit at `~0.07–0.12 m` above ground during normal stance.

Thus, the **proxy-to-generation mismatch is NOT unique to MARDM's latent AE or MAR masking**: any forward-noised training estimator ($x_t \to \hat x_0$) dramatically underestimates the physical residual variance of full generation from noise (`t=49` → `t=0`) when step timing is not fixed, and contact-timing mismatch is a major confounder when evaluating unconditioned generators against external labels.

---

## 2. Quantitative Comparison (32 Matched Motions, `CFG=1`, `slot=0`)

| Model & Condition | Comp SD (cm/s) | Speed Mean (cm/s) | $>5$ cm/s | $>10$ cm/s | $>20$ cm/s | Phys NLL | Root Sp (m/s) | WB Sp (m/s) | Cancel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Recorded (32 motions)** | 3.43 | 3.14 | 21.1% | 6.6% | 0.3% | -0.220 | 0.354 | 0.360 | 0.820 |
| **MDM B. Direct $x_0$ ($t=0$)** | 7.13 | 6.05 | 36.3% | 17.3% | 5.7% | 0.157 | 0.351 | 0.364 | 0.666 |
| **MDM B. Direct $x_0$ ($t=29$)** | 11.08 | 10.87 | 65.8% | 37.2% | 14.0% | 0.932 | 0.353 | 0.370 | 0.537 |
| **MDM C. Two-Call DDIM ($t=0$)** | 7.13 | 6.05 | 36.3% | 17.3% | 5.7% | 0.157 | 0.351 | 0.364 | 0.666 |
| **MDM C. Two-Call DDIM ($t=29$)** | 9.11 | 7.43 | 42.6% | 22.1% | 7.9% | 0.617 | 0.354 | 0.374 | 0.656 |
| **MDM D. Full Gen (ext contact)** | **54.64** | **29.17** | 40.5% | 30.1% | 20.5% | **31.748** | 0.303 | 0.260 | 0.580 |
| **MDM D. Full Gen (inf P3 contact)** | 4.20 | 4.16 | 28.0% | 12.1% | 0.4% | -1.356 | 0.303 | 0.260 | 0.580 |
| **MARDM `P0` Proxy ($t=0$)** | 8.40 | 6.74 | 46.4% | 17.1% | 3.8% | 0.168 | 0.346 | 0.351 | 0.629 |
| **MARDM `P0` Full MAR (text CFG=1)** | **48.44** | **29.16** | 72.2% | 47.3% | 25.3% | **27.959** | 0.299 | 0.231 | 0.582 |
| **MARDM `Constant_J3` Proxy ($t=0$)** | 7.01 | 6.08 | 41.5% | 14.7% | 3.3% | -0.363 | 0.316 | 0.328 | 0.625 |
| **MARDM `Constant_J3` Full MAR (text)** | 32.33 | 15.34 | 51.2% | 25.6% | 11.8% | 13.209 | 0.179 | 0.133 | 0.471 |

### Generated-to-Proxy Ratios (Full Generation vs. $t=0$ Proxy)

| Comparison | SD Ratio | Variance Ratio | NLL Diff | $>20$ cm/s Diff | Cancellation Diff |
|---|---:|---:|---:|---:|---:|
| **MDM Full (ext) vs. Two-Call DDIM $t=0$** | **7.66×** | **58.67×** | **+31.59** | +14.8 pp | -0.085 |
| **MDM Full (inf P3) vs. Two-Call DDIM $t=0$** | 0.59× | 0.35× | -1.51 | -5.3 pp | -0.085 |
| **MARDM `P0` Full (text) vs. Proxy $t=0$** | **5.76×** | **33.22×** | **+27.79** | +21.6 pp | -0.047 |
| **MARDM `Constant_J3` Full (text) vs. Proxy $t=0$** | 4.61× | 21.29× | +13.57 | +8.5 pp | -0.154 |

![MDM vs MARDM Distributions](results/mdm_vs_mardm_distributions.png)

---

## 3. Artifacts & Provenance
- **Scripts:** [build_matched_panel.py](build_matched_panel.py), [run_mdm_inference.py](run_mdm_inference.py), [evaluate_mdm_vs_mardm.py](evaluate_mdm_vs_mardm.py)
- **Data & Plots:** [panel_32.json](panel_32.json), [results/mdm_vs_mardm_summary.json](results/mdm_vs_mardm_summary.json), [results/comparison_table.csv](results/comparison_table.csv), [results/compact_residual_arrays_32.npz](results/compact_residual_arrays_32.npz), [results/mdm_vs_mardm_distributions.png](results/mdm_vs_mardm_distributions.png)
