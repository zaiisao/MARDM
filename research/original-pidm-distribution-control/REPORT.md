# Original PIDM (Darcy Flow) — Frozen-Checkpoint Physical Residual Distribution Audit

**Branch:** `research/original-pidm-distribution-control`  
**Checkpoints:** Official ETHZ Research Collection (`doi:10.3929/ethz-b-000674074`) Darcy `PIDM-ME` (`x0_estimation='mean'`, step 300,000) and `PIDM-SE` (`x0_estimation='sample'`, step 300,000), `diff_steps=100`, `c_residual=0.001`, `fd_acc=2`.  
**Data:** 32 held-out Darcy validation solutions (`data/darcy/valid/{p_data, K_data}.csv`) and 32 native generated samples per checkpoint (`seed=20261219`, no residual correction or guidance).

---

## 1. Answers to the Primary Questions

1. **Does vanilla Darcy diffusion exhibit the same estimator-to-generation residual inflation seen in native motion diffusion?**  
   **Not evaluated (provenance gap):** The official ETHZ Research Collection archive (`10.3929/ethz-b-000674074`) releases `PIDM-ME` and `PIDM-SE` under `trained_models/darcy/`, but **does not include a `darcy/standard_diffusion` checkpoint** (`standard_diffusion` was only released for `mechanics/`). Without retraining (excluded by scope), vanilla Darcy diffusion cannot be directly measured.
2. **Does physics-informed training substantially reduce the estimator-to-generation discrepancy?**  
   **In `PIDM-ME` and `PIDM-SE`, there is NO estimator-to-generation residual inflation at all:** Full-generation PDE residual SD/RMS is **smaller** than the $t=0$ proxy (`PIDM-ME`: `0.86×` PDE SD ratio, `1.02×` BC SD ratio; `PIDM-SE`: `0.60×` PDE SD ratio, `0.88×` BC SD ratio), in stark contrast to the `4.6×–7.7×` inflation observed in MARDM and MDM. Moreover, forward-corrupted `B_direct` and reverse-trajectory `F_traj` track each other closely across all timesteps `0..99`.
3. **Do mean estimation (`PIDM-ME`) and sample estimation (`PIDM-SE`) differ?**  
   **Yes:** `PIDM-ME` achieves **3.4× lower full-generation PDE RMS** (`0.0994` vs. `0.3381`) and tighter trajectory-to-proxy agreement (`0.86×` vs. `0.60×`). Under `PIDM-SE`, noisy direct `x0` predictions (`B_direct` and `F_traj` for $t \ge 9$) produce large spatial finite-difference residuals (`PDE RMS = 10.5–21.7`), whereas two-call DDIM smooths them (`0.13–0.56`).
4. **Does the suspected DDIM implementation bug materially alter the proxy residual distribution?**  
   **Yes — confirmed by deterministic trace and residual shift:**
   - In `DenoisingDiffusion.ddim_sample_x0`, call 2 receives `model_input = xt` unchanged (`||call2_in - xt||_inf = 0.0`), whereas the corrected estimator feeds `cur_x` (`||call2_in - xt||_inf = 6.848`), changing the output by `5.412` max abs.
   - In `PIDM-ME`, the bug causes `C_ddim_orig` at $t=99$ to spike to `PDE RMS = 2.1173` (`BC RMS = 0.3356`), whereas `D_ddim_corr` remains flat (`0.1156` at $t=0$ → `0.0887` at $t=99$).
5. **Do generated residuals remain improbable under the physical likelihood?**  
   - **Relative to recorded discretization error ($\sigma_{\mathrm{ref, PDE}} = 0.01515$):** Yes—full-generation PDE RMS is `6.6×` (`PIDM-ME`: `0.0994`) to `22.3×` (`PIDM-SE`: `0.3381`) larger than recorded solutions (`nll_ref = 18.24` and `245.62` vs. `-2.77` recorded).
   - **Relative to the virtual training likelihood ($\sigma_{\mathrm{eff},0} = \sqrt{\Sigma_0 / c_{\mathrm{residual}}} = 0.6355$):** No—because `c_residual = 0.001` sets a wide effective tolerance (`0.6355`), generated residuals have `z_sd = 0.16` (`PIDM-ME`) and `0.53` (`PIDM-SE`) with `0.0%` and `0.4%` `|z| > 3`.

---

## 2. Summary Table (32 Validation / 32 Generated Fields)

Boundary-condition statistics exclude all zero-filled interior pixels (`256` actual boundary entries per field).

| Model & Condition | $t$ | PDE SD | PDE RMS | PDE MAE | PDE NLL (ref) | PDE $z_{\mathrm{sd}}$ | BC SD | BC RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A. Recorded** | NA | 0.01515 | 0.01515 | 0.00276 | -2.771 | NA | 0.03127 | 0.03127 |
| `PIDM-ME` B. Direct $x_0$ | 0 | 0.11563 | 0.11563 | 0.06990 | 25.843 | 0.1820 | 0.11510 | 0.11519 |
| `PIDM-ME` B. Direct $x_0$ | 39 | 0.20970 | 0.20976 | 0.12688 | 92.540 | 0.0453 | 0.10649 | 0.10658 |
| `PIDM-ME` C. DDIM orig | 99 | 2.11690 | 2.11729 | 0.70868 | 9758.73 | 0.0670 | 0.33508 | 0.33556 |
| `PIDM-ME` D. DDIM corr | 99 | 0.08871 | 0.08872 | 0.05639 | 13.871 | 0.0028 | 0.10575 | 0.10577 |
| `PIDM-ME` F. Reverse Traj | 39 | 0.19712 | 0.19713 | 0.11759 | 81.351 | 0.0426 | 0.11200 | 0.11200 |
| **`PIDM-ME` E. Full Gen** | full | **0.09938** | **0.09939** | **0.06138** | **18.239** | **0.1565** | **0.11753** | **0.11754** |
| `PIDM-SE` B. Direct $x_0$ | 0 | 0.55888 | 0.55975 | 0.31603 | 679.012 | 0.8798 | 0.15513 | 0.15519 |
| `PIDM-SE` B. Direct $x_0$ | 39 | 12.2373 | 12.2484 | 5.99202 | 326690.4 | 2.6432 | 0.25256 | 0.25640 |
| `PIDM-SE` C. DDIM orig | 99 | 0.39808 | 0.39813 | 0.14751 | 341.898 | 0.0126 | 0.46429 | 0.46436 |
| `PIDM-SE` D. DDIM corr | 99 | 0.34913 | 0.34927 | 0.23418 | 262.382 | 0.0110 | 0.14015 | 0.14016 |
| `PIDM-SE` F. Reverse Traj | 39 | 9.86739 | 9.88634 | 4.86151 | 212835.6 | 2.1313 | 0.22860 | 0.23473 |
| **`PIDM-SE` E. Full Gen** | full | **0.33668** | **0.33808** | **0.17940** | **245.623** | **0.5300** | **0.13592** | **0.13599** |

![Original PIDM Darcy Distributions](results/darcy_distributions.png)

---

## 3. Artifacts & Reproduction
- **Script:** [run_pidm_darcy_audit.py](run_pidm_darcy_audit.py)
- **Results:** [results/darcy_audit_summary.json](results/darcy_audit_summary.json), [results/darcy_comparison_table.csv](results/darcy_comparison_table.csv), [results/compact_darcy_residuals.npz](results/compact_darcy_residuals.npz), [results/darcy_distributions.png](results/darcy_distributions.png)
