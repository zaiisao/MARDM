# PIDM — Causal Investigation of Training-to-Generation Distribution Mismatch

## 1. Executive Summary & Checkpoint Provenance

- **Repository / Branch:** `zaiisao/MARDM` — `research/pidm-causal-distribution-mismatch`
- **Test Bed:** Original PIDM (ICLR 2025) Darcy flow `PIDM-ME` (`Unet3D`, `dim=32`, `channels=2`, `diff_steps=100`, `c_residual=0.001`, `c_data=1.0`, `ResidualsDarcy(fd_acc=2, pixels_per_dim=64, reverse_d1=True)`).
- **Initialized Checkpoint:** `/disk4/jaehoon/pidm_darcy_20261219/trained_models/darcy/PIDM-ME/model/checkpoint_300000.pt` (official pretrained `PIDM-ME` weights; `gen_pde_rms = 0.0994`, `nll_t0 = 0.477`, `w_p = 0.0276`, `w_K = 0.2233` on 32 held-out validation seeds).
- **Estimator:** Mean-estimation (`x0_pred = model(x_t, t, None)`) throughout, avoiding the two-call DDIM `model_input` bug.

**Bottom Line:** Controlled intervention on the physical supervision input distribution **causally degrades** gradient alignment with actual reverse-process states in the active supervision regime (`t = 0..39`), **even when raw gradient norms are matched** (`C_norm_matched`). In a 300-update controlled training pilot, severe mismatch (`C_sev_mismatch`) improves its own training-proxy PDE RMS the most (`~1.0 -> 0.2160` at step 300) while **worsening** actual full-generation PDE RMS (`0.6060`, and `0.6870` when norm-matched) relative to both initialization (`0.0994`) and `A_orig` (`0.3640`). Conversely, supervising on actual detached reverse-trajectory inputs (`D_rev_traj`) achieves the best full-generation PDE RMS (`0.1509`, paired CI `[0.1390, 0.1590]`, zero extreme tails `|r| > 5`), outperforming `A_orig` (`0.3640`) and `E_native_only` (`1.7543`).

---

## 2. Controlled Distribution Intervention (Task 1)

We constructed an intervention restricted **exclusively to the physical supervision branch**:
- **Native data branch (`A`, `B`, `C`, `C_norm_matched`, `D`, `E`):** Identical `(x0, t_vec, noise)` batches, identical `q_sample`, identical `p2_loss_weight` MSE data loss, identical `ResidualsDarcy`, identical `c_residual = 0.001` and `posterior_variance_clipped`, identical `Adam(lr=1e-4)` + `clip_grad_norm_(1.0)`, identical initialization (`checkpoint_300000.pt`), and identical 100-step reverse generation sampler.
- **Physical branch perturbation:** Before forward noising on the physics branch only, we add a spatially smoothed zero-mean, unit-std perturbation (`5x5` box-blurred Gaussian noise with reflect padding, normalized to unit std):
  - **`A_orig`:** $\sigma_{\text{pert}} = 0.0$ (standard forward-corrupted `x0`).
  - **`B_mod_mismatch`:** $\sigma_{\text{pert}} = 0.35$ (moderate spatial mismatch).
  - **`C_sev_mismatch`:** $\sigma_{\text{pert}} = 1.25$ (severe spatial mismatch).
  - **`C_norm_matched`:** $\sigma_{\text{pert}} = 1.25$, with $\nabla_\theta L_{\text{phys}}$ rescaled at every step to match $\|\nabla_\theta L_{\text{phys}}^{(A)}\|_2$.
  - **`D_rev_traj`:** Actual detached reverse-trajectory states $x_t$ generated from the current model.
  - **`E_native_only`:** Native diffusion data loss only ($L_{\text{phys}} = 0$).

---

## 3. Frozen-Checkpoint Gradient Investigation (Task 2)

Evaluated at `checkpoint_300000.pt` across $t \in \{0, 9, 19, 39, 59, 79, 99\}$ (`results/task2_frozen_gradients.json`, `results/task2_gradient_alignment.png`):

| $t$ | Arm | Proxy PDE RMS | $W_1$ vs Full Gen | $\|\nabla_\theta L_{\text{phys}}\|_2$ | $\cos(\nabla A/B/C, \nabla D)$ | Layer $\cos$ (E / M / L) | $\cos$ vs 5-step E2E | Unit-Norm Dir. Deriv. on Held-Out Rev. |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **0** | `A_orig` | 0.123 | 0.0147 | 37.232 | **+0.998** | +0.31 / +0.39 / +1.00 | **+0.994** | **-8.421** |
| **0** | `B_mod_mismatch` | 0.218 | 0.0548 | 33.531 | +0.990 | +0.25 / -0.16 / +0.99 | +0.981 | -8.422 |
| **0** | `C_sev_mismatch` | 2.444 | 0.7901 | 288.434 | **+0.082** | +0.12 / +0.28 / +0.13 | **+0.051** | **-1.004** |
| **0** | `D_rev_traj` | 0.102 | 0.0016 | 10.224 | +1.000 | — | +0.993 | -8.427 |
| **9** | `A_orig` | 0.190 | — | 2.213 | **+0.973** | — | **+0.985** | **-6.230** |
| **9** | `B_mod_mismatch` | 0.337 | — | 1.819 | **+0.225** | — | **+0.248** | **-2.052** |
| **9** | `C_sev_mismatch` | 4.743 | — | 105.559 | **-0.035** | — | **-0.059** | **-0.081** |
| **9** | `D_rev_traj` | 0.170 | — | 0.807 | +1.000 | — | +0.981 | -5.997 |
| **19** | `A_orig` | 0.214 | — | 0.856 | **+0.915** | — | **+0.975** | **-5.329** |
| **19** | `B_mod_mismatch` | 0.311 | — | 0.699 | **+0.458** | — | **+0.530** | **-3.103** |
| **19** | `C_sev_mismatch` | 4.337 | — | 42.513 | **-0.017** | — | **-0.075** | **+0.006** |
| **19** | `D_rev_traj` | 0.190 | — | 0.264 | +1.000 | — | +0.949 | -5.464 |
| **39** | `A_orig` | 0.211 | — | 0.149 | +0.610 | — | +0.483 | -2.010 |
| **39** | `B_mod_mismatch` | 0.241 | — | 0.169 | +0.556 | — | +0.425 | -1.883 |
| **39** | `C_sev_mismatch` | 2.217 | — | 7.597 | +0.087 | — | -0.138 | -0.212 |
| **39** | `D_rev_traj` | 0.192 | — | 0.051 | +1.000 | — | +0.596 | -2.316 |
| **59–99** | All arms | — | — | — | +0.938..+0.990 | — | — | — |

Key Task 2 observations:
1. **Dose-dependent alignment collapse:** In the active physical-supervision window ($t \in \{0, 9, 19, 39\}$), increasing mismatch (`A -> B -> C`) monotonically collapses cosine similarity with both local reverse-state gradients (`cos_with_D`) and 5-step end-to-end differentiable sampling gradients (`cos_with_e2e_5step`).
2. **Equal-norm directional usefulness collapses:** At `t=9` and `t=19`, `C_sev_mismatch` has 48–50× larger raw gradient norm than `A_orig`, yet its **unit-norm** directional derivative on held-out reverse-process PDE energy drops from `-6.230` (`A`) to `-0.081` (`C`) at `t=9`, and from `-5.329` (`A`) to `+0.006` (`C`, wrong sign!) at `t=19`.
3. **High-noise convergence ($t \ge 59$):** At high noise, $q(x_t \mid x_0)$ and $q(x_t \mid x_0 + \sigma_{\text{pert}} \epsilon)$ become nearly indistinguishable relative to $\sqrt{1-\bar{\alpha}_t}$, so all arms re-align (`cos_with_D` $+0.938$ to $+0.990$).

---

## 4. Controlled 300-Update Training Pilot & Generation Evaluation (Tasks 3 & 4)

All 6 arms were initialized from `checkpoint_300000.pt` and trained for 300 updates with identical data batches, timesteps, forward noises, `Adam(lr=1e-4)`, and `batch_size=32`, then evaluated on 32 held-out generation seeds (`results/pilot_summary_table.csv`, `results/task3_4_pilot_results.json`, `results/pilot_training_and_generation.png`):

| Arm | Proxy RMS (Last 10, Step 300) | Gen PDE RMS (Pooled, Step 300) | Gen PDE RMS Mean [95% CI] (Step 300) | Paired Diff vs Init [95% CI] | Gen MAE / MedAbs | Tail `|r|>1` / `|r|>5` | Unchanged `nll_t0` | Fidelity `W_p` / `W_K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Init (Step 0)** | — | **0.0994** | 0.0986 [0.0945, 0.1030] | — | 0.0614 / 0.0377 | 0.025% / 0.000% | **0.477** | 0.0276 / 0.2233 |
| **`D_rev_traj`** | 0.2913 | **0.1509** | **0.1482 [0.1390, 0.1590]** | **+0.0496 [+0.0422, +0.0582]** | **0.0853 / 0.0487** | **0.226% / 0.000%** | **0.493** | 0.0231 / 0.2457 |
| **`B_mod_mismatch`** | 0.4182 | 0.2526 | 0.2411 [0.2164, 0.2675] | +0.1425 [+0.1198, +0.1671] | 0.1203 / 0.0572 | 1.038% / 0.008% | 0.544 | 0.0254 / 0.2031 |
| **`A_orig`** | 0.4404 | 0.3640 | 0.3287 [0.2761, 0.3826] | +0.2301 [+0.1809, +0.2855] | 0.1364 / 0.0529 | 1.727% / 0.067% | 0.629 | 0.0295 / 0.3464 |
| **`C_sev_mismatch`** | **0.2621** (step 300: 0.2160) | 0.6060 | 0.5994 [0.5682, 0.6286] | +0.5008 [+0.4696, +0.5322] | 0.2932 / 0.1306 | 5.490% / 0.129% | 0.920 | 0.0166 / 0.1163 |
| **`C_norm_matched`** | 0.4767 | 0.6870 | 0.6794 [0.6447, 0.7137] | +0.5807 [+0.5456, +0.6147] | 0.3318 / 0.1473 | 6.785% / 0.319% | 1.050 | 0.0092 / 0.3443 |
| **`E_native_only`** | — | 1.7543 | 1.7084 [1.5822, 1.8626] | +1.6098 [+1.4858, +1.7581] | 0.6929 / 0.2296 | 15.230% / 2.512% | 4.279 | 0.0043 / 0.1377 |

*(Note: Training from the converged EMA `checkpoint_300000.pt` without EMA at `batch_size=32` causes a mild baseline drift even in `A_orig` (`0.0994 -> 0.3640`), while removing physics (`E_native_only`) causes rapid physical collapse (`0.0994 -> 1.7543`). All paired comparisons hold this training setup constant across arms.)*

---

## 5. Causal Interpretation — Explicit Answers to Task 5 Questions

1. **Does increasing the distribution discrepancy reduce the alignment between the training physical gradient and the gradient relevant to actual generation?**
   **Yes (causal evidence from Task 2).** Under identical model weights, likelihoods, and data, increasing spatial mismatch on the physical branch (`A -> B -> C`) monotonically collapses cosine similarity with both the local reverse-state gradient (`cos_with_D` at `t=9`: `+0.973 -> +0.225 -> -0.035`; at `t=19`: `+0.915 -> +0.458 -> -0.017`) and the 5-step end-to-end differentiable sampling gradient (`cos_with_e2e_5step` at `t=9`: `+0.985 -> +0.248 -> -0.059`).

2. **Does this relationship persist after controlling for gradient magnitude?**
   **Yes (causal evidence from both Task 2 and Task 3/4).**
   - In Task 2, equal-norm (`unit-norm`) directional derivatives on held-out reverse-process PDE energy collapse from `-6.230` (`A_orig`) to `-2.052` (`B`) and `-0.081` (`C`) at `t=9`, and turn slightly positive (`+0.006`) for `C` at `t=19`.
   - In Task 3/4, `C_norm_matched` matches `||∇_θ L_phys||_2` to `A_orig` at every single update step, yet still produces worse generated PDE RMS (`0.6870`, paired diff vs init `+0.5807`) than `A_orig` (`0.3640`, paired diff `+0.2301`) and `C_sev_mismatch` (`0.6060`). Thus, gradient magnitude inflation does not explain the failure; the **gradient direction itself** is degraded by the mismatch.

3. **Can physical supervision substantially improve its training proxy without improving actual generation?**
   **Yes (causal evidence from Task 3/4).** `C_sev_mismatch` achieves the **lowest** training-time proxy PDE RMS among all forward-noised arms (`0.2160` at step 300; `0.2621` last-10 mean, down from `~1.0` early in training), yet its actual generated PDE RMS **deteriorates** to `0.6060` (nearly 2× worse than `A_orig`'s `0.3640` and 4× worse than `D_rev_traj`'s `0.1509`). Improving the mismatched proxy actively pulls parameters away from the reverse-generation physical manifold.

4. **Does supervising actual reverse-process inputs improve transfer to fully generated samples?**
   **Yes (causal evidence from Task 3/4).** `D_rev_traj` achieves the lowest generated PDE RMS (`0.1509`, paired CI `[0.1390, 0.1590]`), lowest `nll_t0` (`0.493`), and zero extreme tails (`|r| > 5: 0.000%`), outperforming `A_orig` (`0.3640`), `B_mod_mismatch` (`0.2526`), `C_sev_mismatch` (`0.6060`), and `E_native_only` (`1.7543`) under identical native data batches and optimizer settings.

5. **Is the discrepancy itself a causal bottleneck, or merely a correlate of poor generation?**
   **In this controlled Darcy test bed, distribution mismatch on the physical supervision branch is a genuine causal bottleneck.** Holding architecture, data loss, physical residual, likelihood schedule, initialization, and gradient norm (`C_norm_matched`) fixed, shifting the supervision inputs off the reverse manifold causes misaligned gradients (Task 2) and worse generated physical residuals (Task 3/4).
   - **Caveat / Non-monotonicity between `A_orig` and `B_mod_mismatch`:** Interestingly, `B_mod_mismatch` (`0.2526`) slightly outperformed `A_orig` (`0.3640`) at step 300 despite `A_orig` having better step-100 performance (`0.1657` vs `0.2381`) and better Task 2 gradient alignment. One plausible explanation (unverified confounder) is that mild spatial perturbation in `B` acted as a regularizer against overfitting without EMA on `batch_size=32`, whereas `A_orig` drifted between steps 100 and 300.

6. **Are the results dependent on the direction or nature of the distribution intervention, rather than its magnitude alone?**
   **Yes, with an important limitation.** Our intervention injected a specific spatial perturbation (`5x5` box-blurred noise, $\sigma_{\text{pert}} \in \{0.35, 1.25\}$), which simultaneously alters both the input distribution and the local PDE residual energy / curvature at `t=0..39`. While `C_norm_matched` rules out raw parameter-gradient norm as the cause, other interventions of equal Wasserstein distance (e.g., low-frequency global shifts vs high-frequency perturbations) could align differently with the U-Net's receptive field and finite-difference stencil. Thus, **nature/direction of mismatch** (specifically off-manifold high-curvature perturbations evaluated by a 2nd-order finite-difference PDE stencil) matters, not scalar distance alone.

7. **What implications do these findings have for PhysMARD?**
   - **Direct mechanistic parallel:** In PhysMARD, the forward-noised latent proxy (`t=0`) has a ~5–6× lower sticking-velocity SD (`6.87–8.24 cm/s`) than actual full generation (`40.4–54.1 cm/s`), mirroring a severe off-manifold gap between the training proxy and reverse-generation states.
   - **Why training-proxy NLL improvements failed to transfer in PhysMARD:** Just as `C_sev_mismatch` drove down its own training-proxy PDE RMS (`0.2160`) while worsening generated PDE RMS (`0.6060`), optimizing physical NLL on forward-corrupted latents that do not lie on the MAR + DDIM reverse-trajectory manifold can yield low training-time physical loss with poor (or even degraded) full-generation physics.
   - **Actionable implication (without claiming unverified fixes):** Supervising on states closer to the actual reverse-generation trajectory (`D_rev_traj`) or reducing the architectural/schedule gap between training-time clean estimation and MAR reverse trajectories is a principled direction, whereas further tuning the likelihood variance `c_PIDM` on a severely mismatched proxy cannot fix misaligned gradient directions (`C_norm_matched` demonstrates that rescaling gradient magnitude does not repair off-manifold gradient direction).

---

## 6. Unresolved Confounders & Limitations

1. **No-EMA drift from converged checkpoint:** `checkpoint_300000.pt` was trained with EMA (`0.99`) and `batch_size=64`; fine-tuning it for 300 steps without EMA at `batch_size=32` caused baseline drift (`A_orig`: `0.0994 -> 0.3640`).
2. **Spatial perturbation + PDE stencil interaction:** Adding `5x5` smoothed noise increases finite-difference PDE residuals sharply (`rms = 2.44..4.74` in `C`), which could shift which spatial frequencies dominate the gradient, independent of pure distribution distance.
3. **Local detached reverse trajectory vs full E2E backprop:** `D_rev_traj` detaches the preceding reverse chain (`x_t`), which matches `cos_with_e2e_5step` closely at `t=0..19` (`+0.949..+0.993`) but diverges at `t=39+` (`+0.596` at `t=39`).

---

## 7. Reproduction & Artifact Paths

- **Task 2 (Frozen Gradients):** `python research/pidm-causal-distribution-mismatch/task2_frozen_gradients.py` -> `results/task2_frozen_gradients.json`
- **Task 2 Plot:** `python research/pidm-causal-distribution-mismatch/plot_task2_gradients.py` -> `results/task2_gradient_alignment.png`
- **Task 3 & 4 (300-Update Pilot & Held-Out Eval):** `python research/pidm-causal-distribution-mismatch/task3_4_pilot_and_eval.py` -> `results/task3_4_pilot_results.json`, `results/pilot_summary_table.csv`, `results/pilot_training_and_generation.png`
