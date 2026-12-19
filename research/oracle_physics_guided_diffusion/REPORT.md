# Oracle-State Physics-Guided Diffusion (Native `S2-B` vs. CAWD `Arm A`)

**Branch:** `research/oracle-physics-guided-diffusion`  
**Prompt:** `"A person walks forward."` (`5s = 100` frames at `20 fps`, `16` matched seeds, `CFG in {1.0, 4.5}`).  
**Guidance Method:** 10 iterative normalized-gradient steps (`step_size=0.5`) directly on the assembled latent sequence `z` through the frozen differentiable AE decoder using the frozen P3 `PhysicalObservationLikelihood` (`stick_speed_sd=0.0482 m/s`) and **fixed** contact states (no contact adapter, no training, no posterior reassignment).  
**Primary Evaluation:** All arms evaluated against the **exact same** manual periodic walking oracle (`manual_walking_oracle_states.npy`: 24-frame gait cycle, 12 frames flat stance, 2 frames toe-off, 10 frames airborne swing).

## Results (`results/guided_results.json`)

| Model / CFG | Arm | Oracle Stick (cm/s) | vs. A | Root Speed (m/s) | vs. A | Swing Speed (m/s) | vs. A | WB Speed (m/s) | Cancel |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`native_S2B` CFG=1.0** | A — Native | 49.50 | — | 0.566 | — | 0.695 | — | 0.592 | 0.516 |
| **`native_S2B` CFG=1.0** | B — Prior guided | 37.71 | -23.8% | 0.337 | -40.5% | 0.487 | -29.9% | 0.386 | 0.472 |
| **`native_S2B` CFG=1.0** | **C — Oracle guided** | **19.27** | **-61.1%** | 0.393 | -30.6% | **0.716** | **+3.0%** | 0.435 | 0.505 |
| **`native_S2B` CFG=1.0** | D — Shuffled oracle | 43.64 | -11.8% | 0.459 | -18.9% | 0.598 | -14.0% | 0.497 | 0.505 |
| **`native_S2B` CFG=1.0** | **E — Oracle vel-only** | **19.20** | **-61.2%** | 0.382 | -32.5% | **0.705** | **+1.4%** | 0.425 | 0.502 |
| **`native_S2B` CFG=4.5** | A — Native | 91.24 | — | 0.812 | — | 0.804 | — | 0.861 | 0.497 |
| **`native_S2B` CFG=4.5** | B — Prior guided | 67.39 | -26.1% | 0.567 | -30.2% | 0.621 | -22.8% | 0.636 | 0.477 |
| **`native_S2B` CFG=4.5** | **C — Oracle guided** | **51.24** | **-43.8%** | 0.582 | -28.3% | **0.798** | **-0.7%** | 0.649 | 0.486 |
| **`native_S2B` CFG=4.5** | D — Shuffled oracle | 80.09 | -12.2% | 0.684 | -15.8% | 0.703 | -12.6% | 0.745 | 0.492 |
| **`native_S2B` CFG=4.5** | **E — Oracle vel-only** | **50.98** | **-44.1%** | 0.579 | -28.7% | **0.798** | **-0.7%** | 0.647 | 0.485 |
| **`cawd_ArmA` CFG=1.0** | A — Native | 52.30 | — | 0.429 | — | 0.384 | — | 0.444 | 0.503 |
| **`cawd_ArmA` CFG=1.0** | B — Prior guided | 44.27 | -15.4% | 0.381 | -11.2% | 0.337 | -12.2% | 0.394 | 0.491 |
| **`cawd_ArmA` CFG=1.0** | **C — Oracle guided** | **38.05** | **-27.2%** | **0.386** | **-10.0%** | **0.406** | **+5.7%** | **0.397** | 0.494 |
| **`cawd_ArmA` CFG=1.0** | D — Shuffled oracle | 46.81 | -10.5% | 0.401 | -6.5% | 0.353 | -8.1% | 0.413 | 0.499 |
| **`cawd_ArmA` CFG=1.0** | **E — Oracle vel-only** | **37.47** | **-28.4%** | **0.383** | **-10.7%** | **0.406** | **+5.7%** | **0.395** | 0.496 |
| **`cawd_ArmA` CFG=4.5** | A — Native | 61.68 | — | 0.551 | — | 0.522 | — | 0.570 | 0.500 |
| **`cawd_ArmA` CFG=4.5** | B — Prior guided | 54.84 | -11.1% | 0.502 | -8.9% | 0.464 | -11.1% | 0.518 | 0.486 |
| **`cawd_ArmA` CFG=4.5** | **C — Oracle guided** | **47.38** | **-23.2%** | **0.507** | **-8.0%** | **0.548** | **+5.0%** | **0.522** | 0.491 |
| **`cawd_ArmA` CFG=4.5** | D — Shuffled oracle | 56.66 | -8.1% | 0.521 | -5.4% | 0.488 | -6.5% | 0.537 | 0.494 |
| **`cawd_ArmA` CFG=4.5** | **E — Oracle vel-only** | **46.83** | **-24.1%** | **0.504** | **-8.5%** | **0.548** | **+5.0%** | **0.520** | 0.494 |

## Key Answers
1. **Direct oracle physics guidance strongly reduces sticking** in both models (`-61.1%` in Native, `-27.2%` in CAWD at `CFG=1.0`) while **preserving >100% of swing-foot speed** (`+3.0%` in Native, `+5.7%` in CAWD).
2. **Manual oracle (`C`) decisively outperforms learned-prior guidance (`B`)** in both slip reduction (`-61.1%` vs `-23.8%` Native; `-27.2%` vs `-15.4%` CAWD) and swing-foot preservation (`0.716` vs `0.487` Native; `0.406` vs `0.337` CAWD).
3. **Destroying oracle temporal structure (`D_shuffled`) ruins the effect** (`-11.8%` Native, `-10.5%` CAWD).
4. **Full physical likelihood (`C`) and velocity-only (`E`) are virtually identical** across both models and CFG scales.
5. **Native vs. CAWD:** At identical fixed-norm latent step size (`10 × 0.5`), Native achieves larger absolute slip reduction (`-61.1%` vs `-27.2%`), while CAWD has a gentler per-step response that preserves more root speed (`-10.0%` vs `-30.6%`) and whole-body speed (`-10.6%` vs `-26.5%`).
