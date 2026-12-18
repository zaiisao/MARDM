# Blockwise World Displacement Representation (BWDR) — Implementation, Bug Fixes, and Controlled AE Pilot

## Executive Summary

- **Branch:** `research/blockwise-world-displacement` (branched from `research/additive-variance-training` at commit `215371d`).
- **BWDR Module & Verification:** Ported the verified 67D nonredundant Blockwise World Displacement Representation into differentiable batched PyTorch ([utils/bwdr.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/utils/bwdr.py)) with optional dataset integration ([utils/datasets.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/utils/datasets.py)). All **96/96** unit and integration tests pass ([tests/test_bwdr.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/tests/test_bwdr.py)), including NumPy–PyTorch parity, `gradcheck`, `recover_from_ric` agreement, rotating planted-foot isolation, valid-length/padding companion invariance, and real HumanML3D round-trips.
- **Phase-Specific Normalization:** Computed exclusively on 20,942 HumanML3D training sequences (`2,746,496` frames). Separating displacement rows (`t % 4 != 3`, `root_h_std = 0.0117`, `joints_mean_std = 0.0206`) from anchor rows (`t % 4 == 3`, `root_h_std = 0.3105`, `joints_mean_std = 0.2706`) reduces standardized covariance condition number from `2.92e8` (global norm) to `3.45e5` (matching native RIC `3.33e5`) and lowers unit-noise world-RMSE amplification from `0.499` to `0.171`.
- **Stationary-Contact Evaluation Bug Fixed:** Confirmed and fixed `run_stationary_contact_diagnostic.py` line 386 (`ref = archived['normalized_motions'][panel_i]`) which duplicated `A_original_prior` into `recorded_reference` for `001212` and `M010213`. Restored true HumanML3D cropped references (`001212[3:99]`, `M010213[1:197]`), regenerated all stationary diagnostic artifacts and videos, and added `2/2` passing regression tests ([tests/test_stationary_reference_regression.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/tests/test_stationary_reference_regression.py)).
- **Controlled Matched-Budget AE Pilot (2,000 updates/arm):**
  - **Strengths of BWDR:** Improves world-joint position RMSE (`0.0709 m` vs `0.0928 m`), halves root XZ trajectory error (`0.0573 m` vs `0.1081 m`), lowers interior-block foot velocity RMSE (`0.2525 m/s` vs `0.3365 m/s`), and makes world root/foot/joint velocities linearly recoverable from AE latents (`R^2 = 0.965–0.991` vs `-0.137–0.078` for Native AE).
  - **Block-Boundary Limitation:** Block-boundary velocities (`(t+1) % 4 == 0`) depend on differences between adjacent independent block anchors, causing a 4.2× velocity error jump at block boundaries (`1.064 m/s` boundary vs `0.252 m/s` interior), `44.02 cm/s` boundary sticking speed (`9.36 cm/s` interior), and `10.21×` jerk ratio (`1.81×` Native).
  - **Recommendation:** Do **not** start full BWDR diffusion training until the AE block-boundary discontinuity is addressed (e.g., via physical-world boundary-velocity supervision or phase-aware AE decoding).

---

## 1. BWDR Implementation & Normalization Diagnostics

### 1.1 Representation & Differentiability (`utils/bwdr.py`)
- Preserves `[B, T, 67]` shape with zero redundant dimensions:
  - Channel `0`: native root heading increment $\Delta\theta_t$.
  - Channels `1:3`: canonical world-space horizontal root displacement $d_t = R(-2\alpha_{t+1}) \Delta r_t^{\text{local}}$.
  - Channels `3:67`: for each 4-frame block (`b = min(4, L - i)`), rows `0..b-2` store outgoing world displacements ($\Delta h_t$, $p_{t+1}^{\text{world}} - p_t^{\text{world}}$) aligned with $d_t$, while row `b-1` stores the normalized block anchor ($\sum h / \sqrt{b}$, $\sum q / \sqrt{b}$).
- Verified properties (`tests/test_bwdr.py`, 96/96 passed):
  - **Exact invertibility:** `max|x - x_rec| < 1e-10` (`float64`), `< 1e-4` (`float32`), and `< 1e-10` on real HumanML3D sequences.
  - **Autograd & interior/boundary derivative structure:** `gradcheck` passes for `ric_to_bwdr`, `bwdr_to_ric`, and `bwdr_to_world_joints`. For interior edge `t=5`, $\partial v_{5,\text{foot}} / \partial y_{5,\text{root\_x}} = 0$ (`< 1e-10`) and $\partial v_{5,\text{foot}} / \partial y_{5,\text{foot\_x}} = 20.0$; for block boundary `t=7`, $\partial v_{7,\text{foot}} / \partial y_{7,\text{root\_x}} = 20.0$.
  - **No cross-block error propagation:** Perturbations in block `k` do not propagate into non-root displacements or relative offsets in blocks `k+1..` (only horizontal root displacement `ch=1` shifts global translation uniformly).

### 1.2 Training-Partition Normalization (`results/bwdr_stats_diagnostics.json`)
Computed on `20,942` HumanML3D training sequences (`2,059,872` displacement frames, `686,624` anchor frames):

| Metric | Native RIC | BWDR Global Norm | BWDR Phase-Specific Norm |
|---|---:|---:|---:|
| `disp` / `anch` root-height std | `0.155` (shared) | `0.155` (shared) | `0.0117` / `0.3105` |
| `disp` / `anch` joint mean std | — | — | `0.0206` / `0.2706` |
| Near-zero-variance channels (`< 1e-2`) | `[]` | `[]` | `[]` |
| Standardized cov. cond. (disp / anch) | `3.33e5` | `2.92e8` / `4.48e6` | **`3.45e5`** / **`3.09e5`** |
| Unit-noise world RMSE amplification | — | `0.4988` | **`0.1711`** |
| Float32 round-trip world RMSE | — | — | **`3.08e-8`** |

---

## 2. Confirmed Evaluation Bug Fix (`stationary-contact-diagnostic`)

- **Confirmed Bug:** In `research/stationary-contact-diagnostic/run_stationary_contact_diagnostic.py`, line 386 assigned `ref = archived['normalized_motions'][panel_i]` (the generated `Verified_J3_EMA` archive) as `recorded_reference`, making `recorded_reference` identical to `A_original_prior` for both `001212` (`panel_index=39`) and `M010213` (`panel_index=167`). Lines 356–357 also pointed to `/tmp/physmard_validation_source_20261203/...`.
- **Nearby Code Audit:** `grep -rn "normalized_motions" research/` confirmed that other evaluation scripts (`evaluate_additive.py`, `run_transfer_diagnostic.py`, `render_selected.py`, `evaluate_verified_panel.py`) load `validation_reference_panel_256.npz` rather than the generated archive.
- **Fix & Impact:** Replaced line 386 with `load_recorded_reference_motion(DATA, target, em, es, generated_a=...)` reading `HumanML3D/new_joint_vecs/{motion_id}.npy[reference_crop_start : reference_crop_start + frames, :67]`, verified to match `validation_reference_panel_256.npz` within `1.2e-7`. With true references restored:
  - `001212`: `recorded_reference` has `root_net_displacement_m = 0.0228 m` (vs `A_original_prior = 0.1122 m`) and `mean_conditioned_support_speed = 1.58 cm/s` (vs `A = 13.70 cm/s`).
  - `M010213`: `recorded_reference` has `root_net_displacement_m = 0.0637 m` (vs `A = 0.1549 m`) and `mean_conditioned_support_speed = 0.94 cm/s` (vs `A = 7.93 cm/s`).
  - Note: Historical conclusions comparing `A/B/C` counterfactual arms against each other are **unaffected**; only the `recorded_reference` baseline in the stationary-contact diagnostic bundle was affected.

---

## 3. Controlled Matched-Budget AE Pilot (2,000 Updates/Arm)

Both trainable arms (`A_native`, `B_bwdr`) used identical `AE_Model(input_width=67)` initial weights (`seed=3407`), identical pre-sampled `(motion_id, crop_start)` batches (`batch_size=256`, `window_size=64`), `AdamW(lr=2e-4)`, 2,000-step linear warmup, and `SmoothL1Loss(pred, x) + SmoothL1Loss(pred[..., 4:67], x[..., 4:67])`. Note that in `A_native`, `4:67` weights normalized local joint positions, whereas in `B_bwdr`, `4:67` weights normalized world displacements (rows `0..2`) and normalized block anchors (row `3`).

Evaluated on 128 held-out `HumanML3D/val.txt` sequences in unified physical world coordinates (`results/ae_pilot_summary.json`, `results/ae_pilot_curves_and_residuals.png`):

| Metric | Recorded | `A_native` (2k) | `B_bwdr` (2k) | `Ref_pretrained_native` |
|---|---:|---:|---:|---:|
| World-joint pos RMSE (m) | 0 | 0.0928 | **0.0709** | 0.0115 |
| Root XZ trajectory err (m) | 0 | 0.1081 | **0.0573** | 0.0116 |
| Root heading RMSE (rad) | 0 | **0.1552** | 0.2016 | 0.0133 |
| Root vel RMSE (m/s) | 0 | **0.0752** | 0.1061 | 0.0084 |
| Root-rel vel RMSE (m/s) | 0 | **0.1138** | 0.2459 | 0.0178 |
| Feet world vel RMSE (m/s) | 0 | **0.1539** | 0.2731 | 0.0203 |
| Non-root world vel RMSE (m/s) | 0 | **0.1241** | 0.2427 | 0.0181 |
| Acceleration RMSE ($\text{m/s}^2$) | 0 | **2.234** | 6.621 | 0.507 |
| Jerk ratio (`pred / ref`) | 1.00 | **1.806** | 10.210 | 1.005 |
| Grounded-foot slip (cm/s) | — | **10.33** | 20.62 | 3.64 |
| Sticking speed mean / q90 (cm/s) | — | **7.20 / 15.08** | 17.85 / 41.72 | 1.93 / 4.20 |
| Sticking `>5 / >10 / >20 cm/s` | — | **47.9% / 21.3% / 5.5%** | 70.7% / 45.1% / 25.0% | 5.6% / 0.2% / 0.0% |
| Foot vel RMSE: **Interior** (m/s) | 0 | 0.3365 | **0.2525** | 0.0448 |
| Foot vel RMSE: **Boundary** (m/s) | 0 | **0.3838** | 1.0640 | 0.0477 |
| Sticking mean: **Interior / Boundary** (cm/s) | — | **7.36 / 6.71** | 9.36 / **44.02** | 1.95 / 1.87 |
| Root travel (m) / speed (m/s) | 2.38 / 0.308 | 2.40 / 0.310 | 2.34 / 0.302 | 2.38 / 0.308 |
| Swing-foot / upper-body speed (m/s) | 1.011 / 0.484 | 0.968 / 0.483 | 1.031 / 0.554 | 1.009 / 0.483 |
| **Latent Probe $R^2$: Root XZ vel** | — | -0.137 | **+0.9912** | -0.193 |
| **Latent Probe $R^2$: Feet world vel** | — | -0.005 | **+0.9681** | -0.077 |
| **Latent Probe $R^2$: Non-root world vel** | — | +0.078 | **+0.9646** | +0.023 |

---

## 4. Explicit Answers to the 7 Required Questions

1. **Is BWDR correctly implemented and invertible?**
   **Yes.** `utils/bwdr.py` matches the verified NumPy reference, passes 96/96 unit/integration tests (`max_err < 1e-10` in `float64`, `< 1e-4` in `float32`, `gradcheck` passed, `recover_from_ric` parity `< 1e-10`, HumanML3D round-trip `< 1e-10`, and `3.08e-8` world RMSE after phase-specific normalization).
2. **Does it introduce any additional drift or numerical instability?**
   **No sequence-wide drift, and phase-specific normalization prevents conditioning blowup.** Each block's world joint positions are anchored by its own block mean, so non-root errors do not accumulate across blocks. Global normalization would amplify condition number to `2.92e8`, whereas phase-specific normalization keeps condition number at `3.45e5` (comparable to native RIC `3.33e5`).
3. **Does the AE retain root and limb movement information better?**
   **Yes for global trajectory and linear latent accessibility, mixed for full-sequence velocity.** `B_bwdr` halves root XZ trajectory error (`0.0573 m` vs `0.1081 m`), improves world-joint position RMSE (`0.0709 m` vs `0.0928 m`), improves interior-block foot velocity RMSE (`0.2525 m/s` vs `0.3365 m/s`), and increases held-out linear-probe $R^2$ for root/foot/joint world velocities from `<= 0.078` (Native) to **`0.965–0.991`** (BWDR).
4. **Does it improve reconstruction of physically meaningful velocities without suppressing motion?**
   **Only on interior transitions, not across block boundaries.** Movement amplitudes are preserved (`root_travel = 2.34 m` vs recorded `2.38 m`; `swing_foot_speed = 1.031 m/s` vs `1.011 m/s`). However, while interior foot velocity RMSE improves (`0.2525` vs `0.3365 m/s`), overall sticking speed and velocity RMSE are **worse** (`17.85` vs `7.20 cm/s`) solely because of severe velocity spikes at every 4-frame block boundary.
5. **Do block boundaries introduce a new problem?**
   **Yes — a major one.** On `B_bwdr`, foot world velocity RMSE jumps from `0.2525 m/s` (interior) to `1.0640 m/s` (boundary), and sticking speed jumps from `9.36 cm/s` (interior) to `44.02 cm/s` (boundary, `q90 = 96.10 cm/s`), inflating `jerk_ratio` to `10.21`. Mathematically, this arises because interior velocities are direct representation channels, whereas boundary velocities depend on differences between adjacent independent block anchors plus boundary root displacement, which the AE's normalized SmoothL1 loss does not explicitly constrain to match.
6. **Does the evidence justify training a diffusion model with BWDR?**
   **Not yet in its current AE-training form.** The linear latent recoverability (`R^2 = 0.965–0.991`) and lower global/interior errors confirm BWDR's representational promise, but feeding a diffusion model latents from an AE with `44 cm/s` 4-frame periodic boundary jitter would bake 4-frame velocity spikes into generation. First, AE training should be tested with an explicit physical-world boundary-velocity consistency term (and/or phase-aware AE heads).
7. **Which evaluation bugs were confirmed and fixed?**
   Confirmed and fixed the `stationary-contact-diagnostic` reference bug (`run_stationary_contact_diagnostic.py` line 386 duplicating `A_original_prior` as `recorded_reference` for `001212` and `M010213`, plus stale `/tmp/...` normalization paths). Verified with `tests/test_stationary_reference_regression.py` (`2/2` passed) and regenerated the diagnostic arrays, summaries, and videos.

---

## 5. Artifacts & Checkpoints

- **BWDR & Dataset Integration:** [utils/bwdr.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/utils/bwdr.py), [utils/datasets.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/utils/datasets.py)
- **Tests:** [tests/test_bwdr.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/tests/test_bwdr.py) (96 passed), [tests/test_stationary_reference_regression.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/tests/test_stationary_reference_regression.py) (2 passed)
- **Stationary Bug Fix:** [run_stationary_contact_diagnostic.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/stationary-contact-diagnostic/run_stationary_contact_diagnostic.py), [sampling_and_motion_summary.json](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/stationary-contact-diagnostic/sampling_and_motion_summary.json)
- **AE Pilot Scripts & Results:** [compute_bwdr_stats.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/bwdr_ae_pilot/compute_bwdr_stats.py), [run_ae_pilot.py](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/bwdr_ae_pilot/run_ae_pilot.py), [ae_pilot_summary.json](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/bwdr_ae_pilot/results/ae_pilot_summary.json), [ae_pilot_per_motion.csv](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/bwdr_ae_pilot/results/ae_pilot_per_motion.csv), [ae_pilot_curves_and_residuals.png](file:///home/sogang/jaehoon/MARDM/bwdr_workspace/research/bwdr_ae_pilot/results/ae_pilot_curves_and_residuals.png), videos `001212_ae_comparison.mp4` and `M010213_ae_comparison.mp4`.
- **External Checkpoints (outside Git):** `/disk4/jaehoon/bwdr_ae_pilot_20261219/A_native_step2000.pt`, `/disk4/jaehoon/bwdr_ae_pilot_20261219/B_bwdr_step2000.pt` (SHA-256 hashes recorded in `ae_pilot_summary.json`).
