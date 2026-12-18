# 5-Fold Grouped Cross-Validation of Physical Likelihood Variance Schedules

**Branch:** `research/cv-variance-schedule-evaluation`  
**Scope:** Offline 5-fold grouped cross-validation (grouped by 64 source motions) on archived paired frame-level observations (`P0`, `Constant_J3`, `PIDM_J3`) across 7 physical residuals and 7 timesteps (`0, 4, 9, 19, 29, 39, 49`). No training, loss modification, motion regeneration, or GPU inference.

---

## 1. Executive Conclusions

1. **Which candidate models generalize vs. fail:**
   - **Fail (`B`, `C`, `D`, and `A`):** Every $\Sigma_t$-proportional PDF schedule (`B_pdf_orig`, `C_pdf_recal`, `D_pdf_cv_global`, `D_pdf_cv_per_res`) generalizes poorly (`+0.185` to `+0.390` nats/DOF on `P0`), performing **worse** than a single optimized constant variance `E_const_iso` (`-0.306` nats/DOF) by `0.49–0.70` nats/DOF. Fixed tolerance `A` (`+0.464` nats/DOF, `std_u = 3.62`) is severely under-dispersed at high noise.
   - **Generalize (`E`, `F`, `G`, `H`, `I`):** Residual-specific additive variance `S_j + V_t` (`F`, `G`, `H`) generalizes cleanly across all 3 checkpoints (`-0.375` to `-0.400` nats/DOF on `P0`, `std_u ≈ 1.00`), with full $2\times 2$ velocity covariance consistently beating isotropic velocity by `0.005–0.010` nats/DOF.
   - **Best out-of-sample generalization (`I`):** Affine-calibrated conditional mean $a_{j,t} + W_{j,t}\hat R$ with conditional variance $S_j + V_{\mathrm{cond},j,t}$ (`I_affine_full`) achieves **`-0.6114` nats/DOF** on `P0` (`-1.0017 [-1.0269, -0.9772]` vs. `B`), **`-0.5235`** on `Constant_J3`, and **`-0.5879`** on `PIDM_J3`.
2. **Variance misspecification vs. mean/shrinkage bias:**
   - **Variance misspecification dominates** the failure of `B/C/D`: replacing $\tau_t^2 S_j$ with $S_j + V_{\mathrm{cent}}$ (`B -> F`) improves held-out NLL by **`-0.7758` nats/DOF** on `P0`.
   - **Constant mean bias is minor** (`F -> H`: `-0.0142` nats/DOF).
   - **Conditional shrinkage/scale bias is the dominant remaining gap** (`H -> I`: `-0.2117` nats/DOF): because $\mathrm{Cov}(R, E) < 0$ at high noise (e.g., `vel_sticking` at $t=29$ has `var_r = 0.00108` vs `var_cent = 0.04180 m^2/s^2`), regressing $R \mid \hat R$ keeps $V_{\mathrm{cond}} \le \Sigma_R$ instead of inflating predictive variance above the data variance.
3. **Adequacy of the Gaussian approximation:**
   - Virtual-observation second-moment calibration is tight for `F/G/H/I` (`std_u = 0.991–1.031`, nominal `1.0`).
   - However, clean residual 95% coverage under $\Sigma_{\mathrm{clean}} = \Sigma_{\mathrm{pred}} - S_j$ at $t=29$ is **`0.869–0.928`** (`std_r_clean = 1.09–1.47`), indicating mild heavy-tailed non-Gaussianity in clean human-motion residuals.

---

## 2. Macro-Averaged 5-Fold Held-Out Results

Evaluated analytically for $U = R + \epsilon$, $\epsilon \sim \mathcal{N}(0, S_j)$, per degree of freedom (`nats / DOF`, 64-motion bootstrap 95% CIs):

| Model | `P0` NLL (95% CI) | `P0` $\Delta$ vs `B` | `P0` `std_u` | `Constant_J3` NLL | `PIDM_J3` NLL |
|---|---:|---:|---:|---:|---:|
| `A_fixed_tol` ($S_j$) | +0.4642 [+0.2005, +0.7500] | +0.0739 | 3.618 | +0.2079 | +0.1501 |
| `B_pdf_orig` ($c=0.001610$) | +0.3903 [+0.3090, +0.4665] | 0.0000 | 0.398 | +0.3938 | +0.3842 |
| `C_pdf_recal` ($c=0.006024$) | +0.2765 [+0.1741, +0.3752] | -0.1138 | 1.490 | +0.2898 | +0.2537 |
| `D_pdf_cv_global` ($c_{\mathrm{opt}}\approx 0.00341$) | +0.2383 [+0.1522, +0.3198] | -0.1520 | 0.843 | +0.2418 | +0.2203 |
| `D_pdf_cv_per_res` | +0.1846 [+0.1024, +0.2618] | -0.2057 | 0.993 | +0.2231 | +0.1852 |
| `E_const_iso` | -0.3063 [-0.4143, -0.2032] | -0.6966 | 0.993 | -0.3807 | -0.3555 |
| `F_add_cent_full` ($S_j + V_{\mathrm{cent}}$) | -0.3855 [-0.4887, -0.2903] | -0.7758 | 1.031 | -0.4258 | -0.4189 |
| `G_add_mse_full` ($S_j + M$) | -0.3867 [-0.4830, -0.2926] | -0.7770 | 0.998 | -0.4277 | -0.4208 |
| `H_bias_corr_full` ($\hat R - b, S_j + V_{\mathrm{cent}}$) | -0.3997 [-0.4971, -0.3073] | -0.7900 | 1.002 | -0.4591 | -0.4445 |
| `I_affine_full` ($a + W\hat R, S_j + V_{\mathrm{cond}}$) | **-0.6114** [-0.7135, -0.5176] | **-1.0017** | **0.991** | **-0.5235** | **-0.5879** |

![5-Fold CV Expected NLL by Model and Timestep](results/cv/cv_nll_by_model_and_timestep.png)
![Variance Curves Across Models on P0](results/cv/cv_variance_curves.png)

---

## 3. Verification & Stage 1 Reconciliation

1. **Covariance & MSE identities:** Verified $\Sigma_{\hat R} = \Sigma_R + V_{\mathrm{cent}} + C_{R,E} + C_{R,E}^\top$ and $M = V_{\mathrm{cent}} + b b^\top$ to `< 1e-10` across all `(generator, residual, timestep)` cells.
2. **Stage 1 velocity variance reconciliation (`P0`, `vel_sticking`, $t=49$):** Verified directly on the paired arrays without GPU inference:
   $$\mathrm{Var}(\mathrm{concat}(e_{v_x}, e_{v_z})) = \frac{1}{2}(\mathrm{Var}(e_{v_x}) + \mathrm{Var}(e_{v_z})) + \frac{1}{4}(\mu_{v_x} - \mu_{v_z})^2$$
   with `0.02968218 = 0.02728671 + 0.00239547` (`identity_err = 0.0`).

---

## 4. Artifacts & Reproduction
```sh
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/pidm-uncertainty-and-calibration/cv_variance_evaluation.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/pidm-uncertainty-and-calibration/make_cv_plots.py
```
- [cv_variance_evaluation.py](cv_variance_evaluation.py), [make_cv_plots.py](make_cv_plots.py)
- [results/cv/cv_results.json](results/cv/cv_results.json), [results/cv/macro_comparison.csv](results/cv/macro_comparison.csv)
- [results/cv/cv_nll_by_model_and_timestep.png](results/cv/cv_nll_by_model_and_timestep.png), [results/cv/cv_variance_curves.png](results/cv/cv_variance_curves.png)
