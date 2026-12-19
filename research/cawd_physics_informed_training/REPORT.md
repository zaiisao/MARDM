# First Physics-Informed CAWD Training Experiment (Arms A, B, C)

**Branch:** `research/cawd-physics-informed-training`  
**Initialization:** `/disk4/jaehoon/cawd_mardm_baseline_20261219/cawd_mardm_step003000.pt` (all 3 arms identical)  
**Frozen AE:** `/disk4/jaehoon/cawd_ae_20261219/F_cawd_step10000.pt`  
**Frozen Physical Likelihood:** `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/arms_remaining/P3/posterior_update_64.pt` (`PhysicalObservationLikelihood`, `stick_speed_sd=0.0482 m/s`)  
**Training Budget:** 3,000 additional updates per arm (`seed=3407`, `batch_size=64`, `lr=1e-4`, `EMA=0.999`, grad clip `1.0`), no `c_PIDM` / inverse-diffusion-variance scaling.  
**Evaluation Panel:** 64 matched motions, `MAR=18`, `DDPM50`, `CFG in {1.0, 4.5}`, `raw` & `ema` weights.

## Arms
- **Arm A (`continued_native`):** Continued native CAWD-MARDM diffusion loss only (`loss = loss_diff`).
- **Arm B (`vel_only_physics`):** `loss = loss_diff + loss_vel_nll` (contact-conditioned velocity NLL on differentiable AE-decoded `x0_hat`, using contact states inferred on recorded reference).
- **Arm C (`complete_physics`):** `loss = loss_diff + loss_frame_nll + loss_vel_nll` (height + pitch + contact-conditioned velocity NLL).

## Final 64-Motion Generation Results (`+3,000` Updates = `6,000` Total)

| Arm | Weights | CFG | Near-Ground (cm/s) | vs. Arm A | Root Speed (m/s) | vs. Arm A | Whole-Body (m/s) | vs. Arm A | Jerk (m/s³) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (continued native)** | raw | 1.0 | 20.53 | — | 0.265 | — | 0.366 | — | 47.9 |
| **B (velocity-only P3)** | raw | 1.0 | 17.97 | -12.5% | **0.171** | **-35.5%** | **0.260** | **-29.0%** | 35.4 |
| **C (complete P3)** | raw | 1.0 | **13.04** | -36.5% | **0.141** | **-46.8%** | **0.202** | **-44.8%** | 26.8 |
| **A (continued native)** | raw | 4.5 | 37.04 | — | 0.397 | — | 0.606 | — | 119.0 |
| **B (velocity-only P3)** | raw | 4.5 | 40.90 | +10.4% | 0.372 | -6.3% | 0.631 | +4.1% | 139.1 |
| **C (complete P3)** | raw | 4.5 | 34.42 | -7.1% | 0.330 | -16.9% | 0.575 | -5.1% | 141.9 |
| **A (continued native)** | ema | 1.0 | 17.41 | — | 0.224 | — | 0.297 | — | 33.9 |
| **B (velocity-only P3)** | ema | 1.0 | **15.52** | -10.9% | **0.181** | **-19.2%** | **0.250** | **-15.8%** | 30.2 |
| **C (complete P3)** | ema | 1.0 | 16.45 | -5.5% | **0.207** | **-7.6%** | **0.277** | **-6.7%** | 32.5 |
| **A (continued native)** | ema | 4.5 | **31.57** | — | 0.296 | — | 0.480 | — | **94.3** |
| **B (velocity-only P3)** | ema | 4.5 | 32.07 | +1.6% | 0.296 | 0.0% | 0.497 | +3.5% | 100.5 |
| **C (complete P3)** | ema | 4.5 | 37.96 | +20.2% | 0.413 | +39.5% | 0.647 | +34.8% | 133.0 |

*All 3 arms completed 3,000/3,000 updates with `0` non-finite steps.*

## Key Conclusions

1. **Continued native diffusion training (Arm A) dramatically improves CAWD** relative to step 3,000 (`raw CFG=1.0`: `54.22 -> 20.53 cm/s`; `raw CFG=4.5`: `82.89 -> 37.04 cm/s`; `ema CFG=1.0`: `27.72 -> 17.41 cm/s`).
2. **Physical supervision (Arms B & C) lowers `CFG=1.0` foot speed primarily through disproportionate motion suppression:** in every `CFG=1.0` row, the percentage drop in **root speed** and **whole-body speed** exceeds the percentage drop in **near-ground foot speed** (e.g., Arm C `raw CFG=1.0`: `-36.5%` ng vs. **`-46.8%` root / `-44.8%` wb**; Arm B `raw CFG=1.0`: `-12.5%` ng vs. **`-35.5%` root / `-29.0%` wb**).
3. **At `CFG=4.5`, physical supervision does not improve overall physical quality:** Arm B worsens near-ground foot speed on both raw (`+10.4%`) and EMA (`+1.6%`); Arm C worsens EMA near-ground foot speed (`+20.2%`) and jerk (`+41.0%`).
4. **Conclusion:** Consistent with the frozen-gradient diagnostic (`f5a1360`), CAWD does **not** eliminate motion suppression under the P3 physical likelihood during actual training.

## Checkpoints (Server)
- Arm A: `/disk4/jaehoon/cawd_physics_informed_20261219/arm_A/step_{0500,1000,2000,3000}.pt`
- Arm B: `/disk4/jaehoon/cawd_physics_informed_20261219/arm_B/step_{0500,1000,2000,3000}.pt`
- Arm C: `/disk4/jaehoon/cawd_physics_informed_20261219/arm_C/step_{0500,1000,2000,3000}.pt`
