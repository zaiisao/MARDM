# CAWD — Frozen-Checkpoint EMA and Encoder-Padding Diagnostic

- **Commit:** `be46328dff9894cd5abf7202eace871a32b22acc` (`research/cawd-mardm-baseline`)
- **Script:** [ema_and_padding_diagnostic.py](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/research/cawd_mardm_baseline/ema_and_padding_diagnostic.py)
- **Results:** [ema_and_padding_diagnostic.json](file:///home/sogang/jaehoon/MARDM/cawd_mardm_workspace/research/cawd_mardm_baseline/results/ema_and_padding_diagnostic.json), `cawd_mardm_raw_gen_cfg{1.0,4.5}.npz`

## 1. Exact Reproduction Verification
Regenerating `ema_mardm` at step 3,000 reproduces the original pilot exactly:
- `ema CFG=1.0`: `near_ground = 27.72 cm/s`, `root_spd = 0.257 m/s`, `whole_body = 0.344 m/s`, `jerk = 40.20 m/s^3`
- `ema CFG=4.5`: `near_ground = 26.81 cm/s`, `root_spd = 0.255 m/s`, `whole_body = 0.334 m/s`, `jerk = 37.00 m/s^3`

## 2. Raw vs. EMA at Step 3,000 (64 Motions, `MAR=18`, `DDPM50`)

| Variant | CFG | Near-Ground Speed (cm/s) | Root Speed (m/s) | Whole-Body Speed (m/s) | Foot Jerk ($\text{m/s}^3$) |
|---|---:|---:|---:|---:|---:|
| `ema_mardm` (`0.9999^3000 = 74.1%` init) | 1.0 | 27.72 | 0.257 | 0.344 | 40.20 |
| `ema_mardm` (`0.9999^3000 = 74.1%` init) | 4.5 | 26.81 | 0.255 | 0.334 | 37.00 |
| **`raw mardm`** | **1.0** | **54.22** | **0.663** | **0.861** | **116.33** |
| **`raw mardm`** | **4.5** | **82.89** | **0.900** | **1.161** | **198.68** |

**Interpretation:**
- EMA decay `0.9999` over only `3,000` updates heavily diluted the trained weights with initialization (`74.08%`), which artificially suppressed motion (`root_spd = 0.257` vs `0.663 m/s`) and masked the true CFG effect.
- On the **raw** step-3,000 checkpoint, increasing CFG from `1.0` to `4.5` **substantially aggravates foot sliding** (`54.22 -> 82.89 cm/s`, `+52.9%`) and jerk (`116.33 -> 198.68 m/s^3`), overturning the earlier EMA-based observation.

## 3. Padded vs. Unpadded AE Encoding (`32` Val Motions, `F_cawd_step10000.pt`)

| Metric | Value |
|---|---:|
| Latent RMSE (interior tokens) | `0.01020` |
| Latent RMSE (**terminal token**) | **`0.14448`** (**14.2×** larger) |
| World pos RMSE (all frames) | `0.00338 m` |
| World pos RMSE (**last 4 frames**) | **`0.01304 m`** (**3.9×** larger) |
| Foot vel RMSE (all frames) | `0.01006 m/s` |
| Foot vel RMSE (**last 4 frames**) | **`0.04186 m/s`** (**4.2×** larger) |

**Interpretation:** Padded encoding introduces a localized boundary discrepancy concentrated on the terminal latent token (`0.1445` vs `0.0102` interior), translating to `1.3 cm` position and `4.2 cm/s` foot velocity error on the last 4 frames (`3.4 mm` and `1.0 cm/s` overall). Encoding each sequence at its valid length eliminates this mismatch cleanly.
