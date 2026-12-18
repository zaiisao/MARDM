# Corrected 5-Fold Source-Family CV & Frozen-Checkpoint Gradient Diagnostic

**Branch:** `research/additive-vs-affine-gradient-diagnostic` (branched from `research/cv-variance-schedule-evaluation`)  
**Scope:** No training, no optimizer updates, no production loss modifications, no motion regeneration.

---

## 1. Decision (Task 3)

**Select residual-specific additive covariance $C: S_j + V_{\mathrm{cent}, j, t}$ (with isotropic horizontal velocity as primary) as the next controlled training objective—NOT `D_affine` and NOT `B_pdf_orig`:**

1. **Retains useful physical supervision at intermediate and high-noise timesteps:** On `P0`, `C_add_cent_iso` maintains `B/A` gradient ratios of `0.071` ($t=0$), `0.086` ($t=9$), `0.078` ($t=29$), `0.123` ($t=39$), and `0.205` ($t=49$), compared to `B_pdf_orig` which collapses to `0.013` ($t=29$) and `0.0021` ($t=49$).
2. **Avoids `B`'s extreme low-noise concentration and `A`'s high-noise explosion:** `B_pdf_orig` concentrates `57.5%` (`P0`) and `70.7%` (`Constant_J3`) of its gradient norm on $t=0$; `A_fixed_S` concentrates `59.1%` on $t=39, 49$ (`B/A = 1.30` at $t=49$). `C_add_cent_iso` distributes gradient norm evenly (`10.9%–24.1%` on `P0`, `10.1%–19.3%` on `Constant_J3`).
3. **Avoids `D_affine`'s vanishing physical gradients:** Although `I_affine` achieves the lowest statistical NLL (`-0.627` nats/DOF), `D_affine`'s residual-space gradient at $t=29$ (`norm_dR_vel = 4.57`) is **13× weaker** than `C_add_cent_iso` (`60.4`), and its unit-norm sticking-error descent rate (`-0.247`) is less than half of `C` (`-0.570`) while still suppressing root speed (`-1.193`).
4. **Honest directional caveat:** Under frozen `P0` at $t=29$, *every* physics objective (`A`, `B`, `C`, `D`) reduces sticking-velocity error (`dir_unit < 0`) simultaneously with reducing root speed, relative foot speed, and whole-body speed (and slightly increasing reconstruction MSE). `C` reduces raw root-suppression force by **10×** relative to `A` (`-4,841` vs `-48,336`) while providing **4.2×** stronger sticking supervision than `B` (`-2,014` vs `-481`), but relies on joint training with `A_VLB` to preserve root/body motion.

---

## 2. Task 1 — Corrected 5-Fold Source-Family CV (59 Families, 0 Leakage)

- **Leakage fixed:** The 64 panel entries map to 61 unique `motion_id`s and **59 original/mirror families** (`motion_id` stripping leading `M`). All folds were grouped by source family (`[12, 12, 12, 12, 11]` families) with asserted zero family and motion-ID overlap, and bootstrapped by source family (4,000 resamples).
- **Metric labels:** `ms_mahalanobis_u` = mean squared standardized Mahalanobis error per DOF for $U = R + \epsilon$; `cov95_u` = virtual-observation 95% coverage (16 $\epsilon$ draws); `cov95_clean` = clean-residual 95% coverage under $\Sigma_{\mathrm{pred}} - S_j$.

| Model | `P0` NLL (95% CI) | `P0` `ms_mahal_u` | `P0` `cov95_u` | `P0` `cov95_clean` | `P0` `abs_bias` | `Constant_J3` NLL | `PIDM_J3` NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_fixed_tol` ($S_j$) | +0.4245 [+0.1438, +0.7156] | 3.5628 | 0.7835 | NA | 0.07689 | +0.1616 | +0.1150 |
| `B_pdf_orig` ($c=0.001610$) | +0.3758 [+0.2881, +0.4552] | 0.3935 | 0.9774 | 0.9968 | 0.07689 | +0.3787 | +0.3698 |
| `C_pdf_recal` ($c=0.006024$) | +0.2553 [+0.1535, +0.3560] | 1.4718 | 0.8984 | 0.9137 | 0.07689 | +0.2664 | +0.2330 |
| `D_pdf_cv_global` | +0.2218 [+0.1294, +0.3043] | 0.8359 | 0.9398 | 0.9839 | 0.07689 | +0.2232 | +0.2037 |
| `E_const_iso` | -0.3257 [-0.4411, -0.2177] | 0.9750 | 0.9467 | 0.9396 | 0.07689 | -0.4023 | -0.3744 |
| `F_add_cent_iso` ($S_j + V_{\mathrm{cent}}$) | -0.3948 [-0.5022, -0.2926] | 1.0190 | 0.9442 | 0.9359 | 0.07689 | -0.4416 | -0.4312 |
| `F_add_cent_full` (2×2 vel) | -0.4041 [-0.5096, -0.3035] | 1.0151 | 0.9445 | 0.9363 | 0.07689 | -0.4459 | -0.4356 |
| `H_bias_corr_full` | -0.4165 [-0.5208, -0.3166] | 0.9903 | 0.9474 | 0.9425 | 0.07561 | -0.4778 | -0.4591 |
| `U_uncond_full` (ignores $\hat R$) | -0.4188 [-0.5582, -0.2868] | 0.9717 | 0.9488 | 0.9328 | 0.12442 | -0.4188 | -0.4188 |
| `I_affine_full` ($a + W\hat R$) | **-0.6269** [-0.7308, -0.5251] | **0.9871** | **0.9493** | 0.9343 | **0.05714** | **-0.5402** | **-0.6032** |

- **Unconditional baseline test (`U_uncond_full`):** Ignoring $\hat R$ completely gives `-0.4188` nats/DOF—matching `H_bias_corr_full` (`-0.4165`)—while `I_affine_full` (`-0.6269`) gains an additional `-0.208` nats/DOF from low-noise timesteps where $\hat R$ is informative.

![Corrected 5-fold CV NLL](results/cv/cv_nll_by_model_and_timestep.png)

---

## 3. Task 2 — Frozen-Checkpoint Gradient Diagnostic (`P0` & `Constant_J3`)

Evaluated on all 64 held-out motions using fold-specific frozen parameters from Task 1:

| Checkpoint & Objective | `B/A` ($t=0$) | `B/A` ($t=29$) | `B/A` ($t=49$) | Conc. $t=0$ | Conc. $t=29$ | Conc. $t=49$ | `dir_unit` `stick_err` ($t=29$) | `dir_unit` `root_sp` ($t=29$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0` / `A_fixed_S` | 0.0956 | 0.6401 | 1.2985 | 3.1% | 16.9% | 29.4% | -0.808 | -1.744 |
| `P0` / `B_pdf_orig` | 0.1297 | 0.0134 | 0.0021 | **57.5%** | 4.9% | 0.7% | -0.808 | -1.744 |
| `P0` / `B_pdf_recal` | 0.4851 | 0.0502 | 0.0078 | **57.5%** | 4.9% | 0.7% | -0.808 | -1.744 |
| `P0` / `C_add_cent_iso` | 0.0713 | 0.0782 | 0.2046 | **10.9%** | **11.2%** | **24.1%** | -0.570 | -1.488 |
| `P0` / `D_affine` | 0.0683 | 0.0329 | 0.0169 | 19.7% | 10.2% | 4.9% | **-0.247** | -1.193 |
| `Constant_J3` / `A_fixed_S` | 0.0931 | 0.0714 | 0.0732 | 14.5% | 10.0% | 10.3% | -0.0278 | -0.0257 |
| `Constant_J3` / `B_pdf_orig` | 0.1263 | 0.0015 | 0.0001 | **70.7%** | 0.8% | 0.1% | -0.0278 | -0.0257 |
| `Constant_J3` / `C_add_cent_iso` | 0.0657 | 0.0418 | 0.0421 | **19.1%** | **10.7%** | **10.9%** | **-0.0299** | -0.0260 |
| `Constant_J3` / `D_affine` | 0.0738 | 0.0197 | 0.0163 | 25.6% | 6.5% | 5.4% | -0.0141 | -0.0272 |

![Gradient ratios and timestep concentration](results/gradients/grad_ratios_and_concentration.png)
![Raw vs unit-norm directional derivatives](results/gradients/directional_derivatives.png)

---

## 4. Artifacts & Reproduction
- **Scripts:** [cv_variance_evaluation.py](cv_variance_evaluation.py), [frozen_gradient_diagnostic.py](frozen_gradient_diagnostic.py), [make_cv_plots.py](make_cv_plots.py), [make_gradient_plots.py](make_gradient_plots.py)
- **Results:** [results/cv/cv_results.json](results/cv/cv_results.json), [results/cv/cv_fitted_params.json](results/cv/cv_fitted_params.json), [results/cv/macro_comparison.csv](results/cv/macro_comparison.csv), [results/gradients/frozen_gradient_results.json](results/gradients/frozen_gradient_results.json)
