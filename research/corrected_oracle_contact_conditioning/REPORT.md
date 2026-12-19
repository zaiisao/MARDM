# Corrected Oracle Contact-Conditioning Experiment (`S2-B` vs. `Corrected P0` vs. `Corrected J3`)

**Branch:** `research/corrected-oracle-contact-conditioning` (worktree from `research/contact-likelihood-recovery` at `87cb072`)  
**Prompt:** `"A person walks forward."` (`100` frames = `5s` at `20 fps`, `16` matched seeds, `CFG in {1.0, 4.5}`, `MAR=18`, `DDPM50`).  
**Checkpoints:** All three loaded with **`unexpected=0`** (`S2-B`: `it003000.tar` EMA; `Corrected_P0`: `P0_checkpoint_005000.pt` `aligned_local`; `Corrected_J3`: `J3/checkpoint_001000.pt` `aligned_local` + `ema_contact` overlay).  
**Restrictions honored:** No training, no new loss terms, no post-generation optimization, no reverse-diffusion guidance, no CAWD integration.

## Results (All Arms Evaluated on the Same Manual Walking Reference Sequence)

Source: `results/corrected_oracle_results.json`.

| Checkpoint | CFG | Arm | Manual Stick (cm/s) | Root (m/s) | Air Swing (m/s) | `z_diff` vs Uncond | `pos_diff` vs Uncond (m) |
|---|---:|---|---:|---:|---:|---:|---:|
| **`S2-B`** | 1.0 | `1_uncond` | 49.50 | 0.566 | 0.704 | 0.000 | 0.000 |
| **`S2-B`** | 1.0 | `3_manual` | 49.50 | 0.566 | 0.704 | **0.001** | **0.000** |
| **`S2-B`** | 1.0 | `4_shifted` | 49.50 | 0.566 | 0.704 | **0.001** | **0.000** |
| **`S2-B`** | 1.0 | `5_shuffled` | 49.50 | 0.566 | 0.704 | **0.001** | **0.000** |
| **`S2-B`** | 4.5 | `1_uncond` | 91.23 | 0.812 | 0.774 | 0.000 | 0.000 |
| **`S2-B`** | 4.5 | `3_manual` | 91.22 | 0.812 | 0.774 | **0.001** | **0.001** |
| **`S2-B`** | 4.5 | `4_shifted` | 91.22 | 0.812 | 0.774 | **0.001** | **0.001** |
| **`S2-B`** | 4.5 | `5_shuffled` | 91.22 | 0.812 | 0.774 | **0.001** | **0.001** |
| **`Corrected_P0`** | 1.0 | `1_uncond` | 51.82 | 0.563 | 0.668 | 0.000 | 0.000 |
| **`Corrected_P0`** | 1.0 | **`3_manual`** | **67.05** | 0.677 | 0.747 | **0.331** | **0.435** |
| **`Corrected_P0`** | 1.0 | `4_shifted` | 65.79 | 0.669 | 0.740 | 0.331 | 0.396 |
| **`Corrected_P0`** | 1.0 | `5_shuffled` | 56.90 | 0.597 | 0.705 | 0.260 | 0.201 |
| **`Corrected_P0`** | 4.5 | `1_uncond` | 87.60 | 0.810 | 0.806 | 0.000 | 0.000 |
| **`Corrected_P0`** | 4.5 | **`3_manual`** | **91.17** | 0.836 | 0.830 | **0.574** | **0.437** |
| **`Corrected_P0`** | 4.5 | `4_shifted` | 88.47 | 0.805 | 0.796 | 0.534 | 0.326 |
| **`Corrected_P0`** | 4.5 | `5_shuffled` | 93.34 | 0.779 | 0.673 | 0.507 | 0.261 |
| **`Corrected_J3`** | 1.0 | `1_uncond` | 37.79 | 0.437 | 0.574 | 0.000 | 0.000 |
| **`Corrected_J3`** | 1.0 | **`3_manual`** | **50.26** | 0.543 | 0.657 | **0.269** | **0.369** |
| **`Corrected_J3`** | 1.0 | `4_shifted` | 49.05 | 0.540 | 0.673 | 0.259 | 0.347 |
| **`Corrected_J3`** | 1.0 | `5_shuffled` | 44.78 | 0.513 | 0.666 | 0.200 | 0.201 |
| **`Corrected_J3`** | 4.5 | `1_uncond` | 67.24 | 0.668 | 0.792 | 0.000 | 0.000 |
| **`Corrected_J3`** | 4.5 | **`3_manual`** | **74.29** | 0.740 | 0.845 | **0.426** | **0.390** |
| **`Corrected_J3`** | 4.5 | `4_shifted` | 67.42 | 0.729 | 0.902 | 0.434 | 0.378 |
| **`Corrected_J3`** | 4.5 | `5_shuffled` | 74.89 | 0.713 | 0.796 | 0.368 | 0.243 |

## Key Conclusions
1. **Contact conditioning recovery worked dramatically:** unlike `S2-B` (`z_diff=0.001`, `pos_diff=0.000–0.001 m`), both `Corrected_P0` and `Corrected_J3` (`aligned_local`) strongly respond to supplied contact sequences (`z_diff=0.269–0.574`, `pos_diff=0.369–0.437 m`).
2. **However, conditioning sensitivity does NOT translate into sticking-foot execution:** supplying coherent manual walking states (`3_manual`) actually **increases** sticking speed relative to `1_uncond` on both `Corrected_P0` (`51.82 -> 67.05 cm/s` at `CFG=1.0`) and `Corrected_J3` (`37.79 -> 50.26 cm/s` at `CFG=1.0`), accompanied by higher root and airborne-swing speeds.
3. **Coherent vs. shifted vs. shuffled:** `3_manual` and `4_shifted` produce very similar speeds (`67.05` vs `65.79` in `P0`; `50.26` vs `49.05` in `J3` at `CFG=1.0`), indicating the generator modulates overall motion magnitude/style strongly from contact tokens, **not** precise frame-synchronized foot planting.
