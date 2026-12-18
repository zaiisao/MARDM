# Successive-Stage Uncertainty Propagation Diagnostic (`P0`)

**Branch:** `research/uncertainty-propagation-stages` (branched from `research/pidm-uncertainty-and-calibration`)  
**Scope:** Frozen inference diagnostic on `P0` (`P0_final_5000/checkpoint_005000.pt` EMA) across 64 source motions, 2 seeds, teacher conditioning, valid-length decoding, and two-call DDIM estimator at timesteps `0, 4, 9, 19, 29, 39, 49`.

---

## 1. Conclusion

**The discrepancy with the DDPM reverse posterior variance schedule $\Sigma_t$ ALREADY EXISTS in Stage A (latent space), and is subsequently reshaped—not caused—by downstream transformations:**

1. **Stage A (Latent space) already breaks proportionality to $\Sigma_t$:** Normalized to $t=9$, latent error variance $\mathrm{Var}(\hat z_0 - z_0)$ spans `0.151` ($t=0$) to `8.553` ($t=49$), whereas $\Sigma_t / \Sigma_9$ spans `0.073` to `61.720`. Thus proportionality $(\mathrm{Var}(t)/\Sigma_t)/(\mathrm{Var}(9)/\Sigma_9)$ drops monotonically from `2.062` ($t=0$) to `0.624` ($t=39$) and `0.139` ($t=49$)—a **14.8×** deviation in latent space alone because $\hat z_0$ is a bounded-variance conditional expectation whose error saturates near the data/prior variance at high noise.
2. **Stage B (Autoencoder decoding) is NOT the cause of the mismatch:** Isolating denoising error from AE reconstruction error via $D(\hat z_0) - D(z_0)$ (`ric_xyz_vs_ae`) yields proportionality ratios of `1.021` ($t=0$), `1.006` ($t=4$), `1.000` ($t=9$), `1.247` ($t=19$), `1.541` ($t=29$), `1.864` ($t=39$), and `0.572` ($t=49$). Comparing `vs_rec` (`0.132` at $t=0$) against `vs_ae` (`0.075` at $t=0$) shows the AE floor (`RMSE = 4.63 mm` on local joint positions) only adds a small baseline offset at $t=0$.
3. **Stage C (Kinematic reconstruction)** preserves the Stage B curve shape for world-space/root positions (`22.1×–23.3×` at $t=49$ relative to $t=9$), while root-relative joints saturate earlier (`8.86×` at $t=49$).
4. **Stage D (Physical observations) introduces strong modality-specific and temporal-differencing distortion:**
   - **Airborne height** follows world vertical drift (`70.4×` at $t=49$, proportionality `1.14`).
   - **Contact height** (`4.34×` at $t=49$, proportionality `0.070`) and **flat pitch** (`2.21×` at $t=49$, proportionality `0.036`) saturate sharply.
   - **Sticking velocity** exhibits the strongest non-proportionality (`3.748` at $t=0$ down to `0.027` at $t=49$—a **139×** span) and is non-monotonic (peaking at $t=39$, dropping at $t=49$). This is explained by the **temporal correlation of consecutive support-point position errors** ($\rho(e_{p,t}, e_{p,t-1}) \in [0.9979, 1.0000]$), which cancels `99.8%–99.99%` of position-error variance under frame differencing.

---

## 2. Proportionality to DDPM Posterior Variance ($\Sigma_t$, Reference $t=9$)

Values are $(\mathrm{Var}(t) / \mathrm{Var}(9))$ (top) and $(\mathrm{Var}(t)/\Sigma_t) / (\mathrm{Var}(9)/\Sigma_9)$ (bottom; `1.000` = exact proportionality to $\Sigma_t$):

| Stage & Quantity | $t=0$ | $t=4$ | $t=9$ | $t=19$ | $t=29$ | $t=39$ | $t=49$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DDPM $\Sigma_t / \Sigma_9$** | **0.073** | **0.392** | **1.000** | **2.468** | **4.753** | **10.164** | **61.720** |
| Stage A: Latent $z_0$ (norm) | 0.151 | 0.531 | 1.000 | 2.091 | 3.681 | 6.347 | 8.553 |
| Stage B: Decoded `ric_xyz` vs AE (norm) | 0.075 | 0.395 | 1.000 | 3.077 | 7.326 | 18.943 | 35.323 |
| Stage B: Decoded `ric_xyz` vs rec (norm) | 0.132 | 0.433 | 1.000 | 2.944 | 6.923 | 17.790 | 33.091 |
| Stage C: World joints vs rec (norm) | 0.088 | 0.402 | 1.000 | 3.244 | 7.957 | 17.663 | 22.411 |
| Stage D: Contact height (norm) | 0.120 | 0.493 | 1.000 | 1.867 | 2.684 | 4.481 | 4.342 |
| Stage D: Flat pitch (norm) | 0.123 | 0.550 | 1.000 | 1.607 | 2.152 | 2.576 | 2.206 |
| Stage D: Sticking velocity (norm) | 0.275 | 0.617 | 1.000 | 1.840 | 2.877 | 3.259 | 1.691 |
| **Proportionality ($\mathrm{Var}/\Sigma_t$, $t=9\to 1$):** | | | | | | | |
| Stage A: Latent $z_0$ | 2.062 | 1.353 | 1.000 | 0.847 | 0.774 | 0.624 | **0.139** |
| Stage B: Decoded `ric_xyz` vs AE | 1.021 | 1.006 | 1.000 | 1.247 | 1.541 | 1.864 | **0.572** |
| Stage B: Decoded `ric_xyz` vs rec | 1.796 | 1.105 | 1.000 | 1.193 | 1.456 | 1.750 | **0.536** |
| Stage C: Root translation | 1.309 | 1.043 | 1.000 | 1.315 | 1.719 | 1.808 | **0.377** |
| Stage C: Root yaw (wrapped) | 1.099 | 0.994 | 1.000 | 1.473 | 1.380 | 1.088 | **0.211** |
| Stage C: World joints | 1.198 | 1.026 | 1.000 | 1.314 | 1.674 | 1.738 | **0.363** |
| Stage D: Contact height | 1.632 | 1.256 | 1.000 | 0.756 | 0.565 | 0.441 | **0.070** |
| Stage D: Airborne height | 1.913 | 1.221 | 1.000 | 1.213 | 1.713 | 2.915 | **1.141** |
| Stage D: Flat pitch | 1.682 | 1.401 | 1.000 | 0.651 | 0.453 | 0.253 | **0.036** |
| Stage D: Sticking velocity | 3.748 | 1.573 | 1.000 | 0.746 | 0.605 | 0.321 | **0.027** |

![Normalized uncertainty curves and DDPM proportionality across stages](results/propagation_normalized_stages.png)

---

## 3. Dimensional Measurements & Temporal Support-Point Covariance

### Representative Dimensional Errors (Pooled Variance, RMSE, and 64-Motion Bootstrap 95% CI)
- **AE reconstruction baseline ($D(z_0) - x_{\mathrm{rec}}$):** `B_ric_xyz`: `var = 2.1e-5 m^2`, `RMSE = 4.63 mm`; `C_world_joints`: `var = 2.17e-4 m^2`, `RMSE = 14.92 mm` (`n_motions = 64`).
- **Stage A (`z0_hat - z0`, `n_obs = 2,466,816`):**
  - $t=0$: `var = 0.001268`, `RMSE = 0.0356`, motion `var = 0.001225 [0.001005, 0.001468]`.
  - $t=9$: `var = 0.008374`, `RMSE = 0.0915`, motion `var = 0.008072 [0.006977, 0.009327]`.
  - $t=49$: `var = 0.071621`, `RMSE = 0.2676`, motion `var = 0.067967 [0.053863, 0.083365]`.
- **Stage B (`ric_xyz` vs AE / vs rec, `n_obs = 1,214,136`):**
  - $t=0$: `var_ae = 2.6e-5 m^2` (`RMSE = 5.11 mm`) vs `var_rec = 4.9e-5 m^2` (`RMSE = 7.02 mm`).
  - $t=49$: `var_ae = 0.01230 m^2` (`RMSE = 110.9 mm`) vs `var_rec = 0.01236 m^2` (`RMSE = 111.2 mm`).
- **Stage C (`t=0 → t=49`):**
  - `root_pos` (`n=57,816`): `var = 0.002396 → 0.5799 m^2` (`RMSE = 49.4 mm → 761.8 mm`).
  - `root_yaw` wrapped (`n=19,272`): `var = 0.005848 → 0.9414 rad^2` (`RMSE = 0.0765 → 0.9714 rad`).
  - `world_joints` (`n=1,271,952`): `var = 0.002333 → 0.5947 m^2` (`RMSE = 48.4 mm → 771.8 mm`).

### Stage D Velocity & Temporal Support-Point Position Covariance (`sticking`)
Using $\mathrm{Var}(e_v) = \mathrm{FPS}^2(\mathrm{Var}(e_{p,t}) + \mathrm{Var}(e_{p,t-1}) - 2\,\mathrm{Cov}(e_{p,t}, e_{p,t-1}))$ (`FPS = 20`):

| $t$ | $\mathrm{Var}(e_{p,t})$ ($\mathrm{m^2}$) | $\mathrm{Cov}(e_{p,t}, e_{p,t-1})$ ($\mathrm{m^2}$) | $\rho(e_{p,t}, e_{p,t-1})$ | $\mathrm{Var}(e_v)$ ($\mathrm{m^2/s^2}$) | Uncorrelated ratio $\frac{\mathrm{Var}(e_v)}{2\,\mathrm{FPS}^2\mathrm{Var}(e_p)}$ | Identity rel. err |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.002886 | 0.002874 | 0.9979 | 0.00483 | 0.0021 | `2.65e-09` |
| 4 | 0.013547 | 0.013514 | 0.9990 | 0.01083 | 0.0010 | `1.09e-08` |
| 9 | 0.032963 | 0.032898 | 0.9993 | 0.01756 | 0.0007 | `6.12e-09` |
| 19 | 0.106211 | 0.106073 | 0.9996 | 0.03231 | 0.0004 | `1.49e-09` |
| 29 | 0.253809 | 0.253482 | 0.9998 | 0.05051 | 0.0002 | `1.27e-08` |
| 39 | 0.549658 | 0.548212 | 0.9999 | 0.05722 | 0.0001 | `3.86e-09` |
| 49 | 0.697341 | 0.694815 | 1.0000 | 0.02968 | 0.0001 | `6.85e-10` |

![Stage D physical observations and temporal support-point covariance](results/propagation_physical_and_temporal_cov.png)

*(Note: `vel_sticking` in `propagation_results.json` pools `vx` and `vz` components; using the per-component mean variance $\frac{1}{2}(\mathrm{Var}(e_{v_x})+\mathrm{Var}(e_{v_z}))$ from `stage1_uncertainty.json` removes the $\frac{1}{4}(\mu_{v_x}-\mu_{v_z})^2$ cross-axis bias term and gives `0.02729 m^2/s^2` at $t=49$, `1.554×` relative to $t=9$.)*

---

## 4. Verification & Limitations

- **Verification:**
  - Single-group `full_mask_probe` + `extract_kinematics` matched `frame_level_physical_residuals.npz` to `1.49e-8 m` (height), `1.79e-7 rad` (pitch), and `1.19e-6 m/s` (velocity).
  - Full-panel Stage D reproduction matched `stage1_uncertainty.json` to `< 1e-4` on all height/pitch strata; the `8.78%` difference on `vel_sticking` at $t=49$ was traced exactly to $\frac{1}{4}(\mu_{v_x}-\mu_{v_z})^2 = 0.002395\;\mathrm{m^2/s^2}$ between pooled vs. per-component mean variance.
  - `MSE == Var + Bias^2` verified to `< 1e-10` for every stage, metric, and timestep.
  - Temporal position-covariance identity verified to `rel_err <= 1.27e-8`.
- **Limitations:**
  - Evaluates `P0` on the 64-motion validation panel with teacher-sampled conditioning; curve shapes do not by themselves establish causal attribution or prescribe a training schedule without separate controlled experiments.
- **Artifacts:** [run_propagation_diagnostic.py](run_propagation_diagnostic.py), [make_propagation_plots.py](make_propagation_plots.py), [propagation_results.json](results/propagation_results.json), [propagation_normalized_stages.png](results/propagation_normalized_stages.png), [propagation_physical_and_temporal_cov.png](results/propagation_physical_and_temporal_cov.png).
