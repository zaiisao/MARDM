# Corrected Physics-Informed CAWD Training Experiment (Arms A-VLB, B, C)

**Branch:** `research/cawd-physics-informed-corrected`  
**Initialization:** `/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt` (all 3 arms identical)  
**Frozen AE:** `/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt`  
**Frozen Physical Likelihood:** `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt` (`PhysicalObservationLikelihood`, `stick_speed_sd=0.0482 m/s`)  
**Training Budget:** 3,000 additional updates per arm (`seed=3407`, `batch_size=64`, `lr=1e-4`, `EMA=0.999`, grad clip `1.0`), `0` non-finite steps.  
**Evaluation Panel:** 64 matched motions, `MAR=18`, `DDPM50`, `CFG in {1.0, 4.5}`, `raw` & `ema` weights.

## Key Fixes Over `ec723e9`
1. **Single MAR-coupled forward pass:** Both `loss_diff` and `loss_phys` use the **exact same** contextual `MARTransformer` output `z_ctx`, mask `mask`, and native masked-token semantics (`z_seq = where(mask, x0_hat, target)`).
2. **PDF-aligned variational diffusion objective:** Uses `mardm.DiffMLPs.nelbo_loss(...)` (`diffusion_objective='nelbo'`), with no `c_PIDM` or inverse-diffusion-variance scaling.
3. **Verified step-1 gradient flow:**
   - **Arm B:** `phys_grad MARTransformer=1.0227, DiffMLPs=6.8977, AE_has_grad=False`
   - **Arm C:** `phys_grad MARTransformer=2.6561, DiffMLPs=22.9679, AE_has_grad=False`

*Remaining documented deviation:* Reference contact states were inferred frame-wise from the frozen P3 `PhysicalObservationLikelihood` with default foot geometry `[0.05, 0.05, 0.12]` rather than the full learned temporal geometry posterior.

## Final 64-Motion Generation Results (`+3,000` Updates = `6,000` Total)

| Arm | Weights | CFG | Near-Ground (cm/s) | vs. A-VLB | Root Speed (m/s) | vs. A-VLB | Whole-Body (m/s) | vs. A-VLB | Jerk (m/s³) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A-VLB (NELBO only)** | raw | 1.0 | 17.08 | — | 0.206 | — | 0.283 | — | 34.9 |
| **B (NELBO + vel P3)** | raw | 1.0 | 17.08 | 0.0% | **0.158** | **-23.3%** | 0.270 | -4.6% | 43.1 |
| **C (NELBO + full P3)** | raw | 1.0 | **16.55** | -3.1% | **0.158** | **-23.3%** | 0.264 | -6.7% | 40.9 |
| **A-VLB (NELBO only)** | raw | 4.5 | **38.91** | — | 0.424 | — | 0.634 | — | 125.8 |
| **B (NELBO + vel P3)** | raw | 4.5 | 41.48 | +6.6% | 0.433 | +2.1% | 0.635 | +0.2% | 118.9 |
| **C (NELBO + full P3)** | raw | 4.5 | 42.34 | +8.8% | 0.436 | +2.8% | 0.637 | +0.5% | 118.9 |
| **A-VLB (NELBO only)** | ema | 1.0 | 19.51 | — | 0.253 | — | 0.320 | — | 32.7 |
| **B (NELBO + vel P3)** | ema | 1.0 | **18.69** | -4.2% | **0.218** | **-13.8%** | 0.292 | -8.8% | 32.7 |
| **C (NELBO + full P3)** | ema | 1.0 | **18.70** | -4.2% | **0.218** | **-13.8%** | 0.291 | -9.1% | 32.5 |
| **A-VLB (NELBO only)** | ema | 4.5 | **34.27** | — | 0.372 | — | 0.549 | — | **96.7** |
| **B (NELBO + vel P3)** | ema | 4.5 | 41.09 | +19.9% | 0.420 | +12.9% | 0.614 | +11.8% | 104.3 |
| **C (NELBO + full P3)** | ema | 4.5 | 39.83 | +16.2% | 0.411 | +10.5% | 0.605 | +10.2% | 103.9 |

## Key Conclusions
1. **Even with MAR-coupled `MARTransformer` gradients and the PDF-aligned `nelbo` objective**, Arms B and C still exhibit **disproportionate root-motion suppression at `CFG=1.0`** (`-23.3%` root vs. `0.0%` / `-3.1%` ng on raw; `-13.8%` root vs. `-4.2%` ng on EMA).
2. **At `CFG=4.5`**, both B and C worsen near-ground foot speed on both raw (`+6.6%` / `+8.8%`) and EMA (`+19.9%` / `+16.2%`).
3. **Scale observation:** Under unscaled `nelbo` (`loss_diff ~ -10k`, `gnorm ~ 100k–600k`), unscaled `loss_phys` (`~ 1–4`, `gnorm ~ 1–23`) is negligible compared to the diffusion VLB term, yet still induces slight downward drift in `CFG=1.0` root speed across 3,000 updates.
4. **Overall:** Combining the frozen optimization test (`f5a1360`), the `ec723e9` run, and this corrected MAR-coupled `nelbo` run, **CAWD does not improve the slip-reduction versus motion-preservation trade-off** under the P3 physical likelihood.
