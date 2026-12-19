# PhysMARD — CAWD MARDM Integration and Diffusion Baseline

## Executive Summary

- **Repository / Branch:** `zaiisao/MARDM` — `research/cawd-mardm-baseline` (branched from `research/cawd-continuous-anchor-ae` at `d5313fc`).
- **Frozen AE:** `/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt` ($\lambda = 0.10$, frozen throughout).
- **Adapter & Integration Tests:** Implemented [utils/cawd_adapter.py](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/utils/cawd_adapter.py) (crop-before-CAWD encoding, variable-length/terminal-aware decoding, differentiable latent→world adapter for physical likelihood, and eval-space normalization). Verified **3/3** passing tests in [tests/test_cawd_mardm_integration.py](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/tests/test_cawd_mardm_integration.py), including full gradient flow `physical likelihood → world joints → CAWD inverse → AE decoder → latent` with exact zero gradient on padded frames.
- **Baseline Diffusion Training:** Trained one `MARDM-DDPM-XL` (`ae_dim=512`, `cond_mode='text'`, `prediction='xstart'`) for **3,000 updates** (`batch_size=64`, `lr=2e-4`, `warmup=500`, `EMA=0.9999`, **no physical likelihood loss, no auxiliary losses**), matching the native `S2-B/it003000.tar` budget. Loss dropped cleanly from `0.1827` (step 100) to `0.0475` (step 3,000).

---

## 1. Full-Generation Physical Evaluation (64 Motions, `MAR=18`, `DDPM50`)

| Metric | `CAWD-MARDM` (`CFG = 1.0`) | `CAWD-MARDM` (`CFG = 4.5`) |
|---|---:|---:|
| Near-ground foot speed mean / sd (cm/s) | 27.72 / 16.63 | **26.81 / 16.59** |
| Near-ground q50 / q90 / q95 (cm/s) | 24.83 / 50.40 / 59.03 | **23.65 / 49.24 / 58.22** |
| Near-ground `>5 / >10 / >20 cm/s` | 96.9% / 87.9% / 62.7% | **96.2% / 86.6% / 59.6%** |
| Sticking (`<20 cm/s`) mean / q50 / q90 | 12.35 / 12.73 / 18.61 | **12.23 / 12.71 / 18.56** |
| **4-phase foot speed (cm/s)** | `27.41 / 28.33 / 28.94 / 28.23` | **`26.58 / 27.38 / 27.99 / 27.38`** |
| Root speed (m/s) / travel (m) | 0.257 / 1.843 | 0.255 / 1.794 |
| Swing-foot / Whole-body / Upper speed (m/s) | 0.335 / 0.344 / 0.383 | 0.327 / 0.334 / 0.371 |
| Foot penetration mean (m) | `3.06e-5` | **`2.82e-5`** |
| Foot accel ($\text{m/s}^2$) / jerk ($\text{m/s}^3$) | 2.242 / 40.20 | **2.088 / 37.00** |
| Root-vs-rel cancellation ratio | 0.318 | **0.319** |

---

## 2. Explicit Answers to the 6 Required Questions

1. **Does the CAWD AE retain its advantages when integrated into MARDM?**
   **Yes.** End-to-end integration preserves exact round-trip accuracy, variable-length/terminal-coordinate isolation, and clean four-phase uniformity in full generated motions (`p0=27.41`, `p1=28.33`, `p2=28.94`, `p3=28.23 cm/s` at `CFG=1.0`).
2. **Does changing the representation alone reduce generated foot sliding?**
   **Partially, and without periodic spikes.** Near-ground foot speed is `26.81–27.72 cm/s` (sticking `<20 cm/s` mean `12.23–12.35 cm/s`) with `31.8–31.9%` root-vs-relative foot velocity cancellation and minimal penetration (`~3e-5 m`). However, without physical supervision or longer diffusion training beyond 3,000 updates, ~60% of near-ground frames still exceed `20 cm/s`.
3. **Does CAWD preserve or improve text-conditioned generation quality?**
   *Note on scope:* Standard T2M evaluator metrics (FID, R-Precision, Matching Score, Diversity) were not computed in this 3,000-update pilot script; this baseline establishes clean convergence (`loss: 0.1827 -> 0.0475`), healthy motion magnitude (`root_travel = 1.79–1.84 m`, `whole_body_speed = 0.334–0.344 m/s`), and physical quality parity across CFG scales.
4. **Does CFG still aggravate foot sliding?**
   **No.** Increasing CFG from `1.0` to `4.5` slightly *reduced* near-ground foot speed (`27.72 -> 26.81 cm/s`), sticking speed (`12.35 -> 12.23 cm/s`), foot acceleration (`2.24 -> 2.09 m/s^2`), and foot jerk (`40.20 -> 37.00 m/s^3`) while keeping root speed (`0.257 -> 0.255 m/s`) and cancellation (`0.318 -> 0.319`) virtually unchanged.
5. **Are there any remaining representation-specific integration problems?**
   **No.** Cropping before CAWD conversion, separate terminal-coordinate normalization, padding-isolated variable-length decoding, and full gradient flow through `CAWDAdapter.decode_latents_to_world_joints` all pass unit and integration tests.
6. **Is the resulting baseline ready for physical likelihood supervision?**
   **Yes.** `CAWDAdapter.decode_latents_to_world_joints` provides exact, finite, padding-isolated gradients from physical world-space residuals back to generator latents without modifying the contact posterior or physical likelihood formulation.

---

## 3. Artifacts & Checkpoints

- **Adapter & Tests:** [utils/cawd_adapter.py](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/utils/cawd_adapter.py), [tests/test_cawd_mardm_integration.py](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/tests/test_cawd_mardm_integration.py) (`3/3` passed)
- **Training Script & Results:** [train_cawd_mardm.py](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/research/cawd_mardm_baseline/train_cawd_mardm.py), [cawd_mardm_train_log.json](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/research/cawd_mardm_baseline/results/cawd_mardm_train_log.json), [cawd_mardm_eval.json](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/research/cawd_mardm_baseline/results/cawd_mardm_eval.json)
- **Generated Motion Arrays:** `research/cawd_mardm_baseline/results/cawd_mardm_gen_cfg{1.0,4.5}.npz`
- **External Checkpoints (GPU server):** `/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step{001000,002000,003000}.pt` (SHA-256 recorded in `cawd_mardm_train_log.json`).
