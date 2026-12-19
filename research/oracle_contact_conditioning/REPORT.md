# Oracle Contact-Conditioning Experiment

**Branch:** `research/oracle-contact-conditioning`  
**Eligible Checkpoint Tested:** `S2-B` (`/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar`, `ema_mardm`, `contact_conditioning=True`, `missing=304` frozen `clip_model.*` only, **`unexpected=0`**).  
**Ineligible Checkpoints:** `CAWD-MARDM` checkpoints (`cawd_mardm_step003000.pt`, `ec723e9`, `1583950`) lack a trained contact-conditioning pathway and are reported as `INCOMPLETE`.  
**Panel:** 64 held-out motions, `MAR=18`, `DDPM50`, `CFG in {1.0, 4.5}`, matched seeds/prompts/lengths/geometry (`[0.05, 0.05, 0.12]`).

## Results (Primary: Evaluated on Supplied Contact States)

| CFG | Arm | Supplied Stick (cm/s) | Near-Ground (cm/s) | Root Speed (m/s) | Whole-Body (m/s) | Supplied vs. Inferred Agree |
|---:|---|---:|---:|---:|---:|---:|
| 1.0 | **A — Learned prior** | 31.33 | **24.15** | **0.337** | **0.431** | 16.7% |
| 1.0 | **C — Recorded oracle** | 25.68 | **24.20** | **0.338** | **0.432** | 80.2% |
| 1.0 | **D — Shuffled oracle** | 21.91 | **24.20** | **0.338** | **0.432** | 79.4% |
| 1.0 | **E — Unconditioned** | 25.61 | **24.18** | **0.337** | **0.431** | 80.1% |
| 4.5 | **A — Learned prior** | 64.34 | **47.63** | **0.513** | **0.720** | 16.2% |
| 4.5 | **C — Recorded oracle** | 54.31 | **47.58** | **0.513** | **0.721** | 80.3% |
| 4.5 | **D — Shuffled oracle** | 46.63 | **47.58** | **0.513** | **0.721** | 79.4% |
| 4.5 | **E — Unconditioned** | 54.25 | **47.62** | **0.513** | **0.721** | 80.3% |

## Answers to the 7 Research Questions

1. **Does supplying plausible/recorded oracle contact sequences reduce slipping?** **No** on the underlying generated motion: `near_ground` is `24.15` (A) vs `24.20` (C) vs `24.18` (E) at `CFG=1.0`, and `47.63` vs `47.58` vs `47.62` at `CFG=4.5`.
2. **Does destroying temporal contact structure (`D_shuffled_oracle`) degrade generation?** **No** — `D` produces virtually identical `near_ground`, `root`, and `whole_body` speeds as `C` and `E`.
3. **Does the generator respond meaningfully to supplied contact states?** **No.** In `S2-B`, `root_speed`, `whole_body_speed`, and `near_ground_speed` are identical to within **`0.001 m/s` / `0.05 cm/s`** across `A`, `C`, `D`, and `E`.
4. **Why does `supplied_stick` vary (`31.33` vs `25.68` vs `21.91 cm/s`)?** Solely because different frame subsets are being scored as `STICK` on essentially identical generated motions.
5. **Is the contact prior the primary bottleneck?** **No** for this checkpoint. Even with exact recorded-motion contact states (`C_recorded_oracle`), `S2-B` still exhibits `25.68 cm/s` sticking speed at `CFG=1.0` and `54.31 cm/s` at `CFG=4.5`.
6. **Conclusion:** The primary bottleneck in `S2-B` is **weak contact-conditioning sensitivity and failure to generate physically coordinated motion**, not contact-prior accuracy alone.
