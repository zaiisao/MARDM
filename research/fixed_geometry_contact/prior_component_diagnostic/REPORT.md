# PhysMARD — Initial-State ($\pi_\eta$) vs. Transition ($M_{\eta,t}$) Prior Error Isolation

**Branch:** `research/fixed-geometry-contact` (from commit `8fcf4996ff4b75dce91a90f15933bf3d7bc3879f`)  
**Scope:** Diagnostic only — no new model training, no architectural edits, no UnderPressure supervision.  
**Checkpoints:** All 9 saved Stage I checkpoints on `/disk3/jaehoon/fixed_geometry_contact_20261220/`. Teacher posterior (`g, γ, ξ`) was computed once per Stage I checkpoint and **kept strictly frozen** across before/after Stage II exact-marginal distillation.  
**Unit Tests:** `pytest -q research/fixed_geometry_contact/prior_component_diagnostic/test_oracle_utils.py` → **`3 passed`** (exhaustive 27-path oracle reconstruction `<1e-12`, KL identity `<1e-12`, learned-row fallback verified).

---

## 1. Exact Loss Decomposition (Config C, Mean across 3 Seeds)

Source: `results/C_diagnostic.json`. Sequence-level identity verified:
$$D_{\mathrm{KL}}(q \| p_\eta) = D_{\mathrm{KL}}(\gamma_1 \| \pi_\eta) + \sum_{t=2}^{T} \sum_i \gamma_{t-1}(i) D_{\mathrm{KL}}\!\left(M_t^*(\cdot|i) \,\|\, M_{\eta,t}(\cdot|i)\right).$$

| Stage | Condition | CE $\pi$ | $H(\gamma_1)$ | **KL $\pi$** | Acc $\pi$ | CE $M$/t | $H(s_t\|s_{t-1})$ | **KL $M$/t** | Acc $M$ | Total KL | $\pi$ Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Before II** | Correct | `1.0687` | `0.1100` | **`0.9588`** | `69.9%` | `0.3155` | `0.0750` | **`0.2405`** | `91.6%` | `26.90` | **`3.57%`** |
| **Before II** | Deranged | `1.3081` | `0.1100` | `1.1982` | `68.8%` | `0.4227` | `0.0750` | `0.3478` | `89.2%` | `37.39` | `3.21%` |
| **Before II** | Pooled | `1.0975` | `0.1100` | `0.9876` | `68.8%` | `0.3559` | `0.0750` | `0.2809` | `90.7%` | `30.38` | `3.26%` |
| **After II** | Correct | `1.0917` | `0.1100` | **`0.9817`** | `69.9%` | `0.3159` | `0.0750` | **`0.2409`** | `91.5%` | `26.45` | **`3.72%`** |
| **After II** | Deranged | `1.3227` | `0.1100` | `1.2127` | `69.3%` | `0.4379` | `0.0750` | `0.3629` | `88.5%` | `38.10` | `3.19%` |
| **After II** | Pooled | `1.0975` | `0.1100` | `0.9876` | `68.8%` | `0.3559` | `0.0750` | `0.2809` | `90.7%` | `30.38` | `3.26%` |

**Key contrast (per-step vs. sequence-level):** Per step, $\pi_\eta$ is **4.0× worse** than $M_{\eta,t}$ (`0.9588` vs. `0.2405` nats). At the sequence level, $M_{\eta,t}$ carries **`96.4%`** (`96.3%` after Stage II) of total KL divergence.

---

## 2. Four-Arm Oracle Substitution (`LL`, `OL`, `LO`, `OO`)

Matched motions, captions, lengths, geometry, and CRN uniforms (`N_MC = 32`). Teacher posterior frozen.

### Config C (Mean across 3 Seeds)
| Stage | Arm | Node TV ↓ | Edge TV ↓ | Switch MAE ↓ | **Switch 90% Cov** | Grounded MAE ↓ | Grounded 90% Cov | Dur MAE | Onset MAE | Bilat Alt | Bilat Sync |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Before** | **LL** | `0.5591` | `0.5888` | `0.0671` | `75.4%` | `0.1217` | `83.7%` | `22.21` | `0.95` | `0.206` | `0.794` |
| **Before** | **OL** | `0.4474` | `0.4856` | `0.0655` | `72.5%` | `0.1106` | `84.1%` | `19.56` | `0.97` | `0.201` | `0.799` |
| **Before** | **LO** | **`0.0377`** | **`0.0381`** | **`0.0176`** | **`87.8%`** | **`0.0199`** | **`96.9%`** | **`4.79`** | **`0.19`** | `0.180` | `0.820` |
| **Before** | **OO** | `0.0000` | `0.0001` | `0.0122` | `93.8%` | `0.0045` | `100.0%` | `0.91` | `0.12` | `0.172` | `0.828` |
| **After** | **LL** | `0.5433` | `0.5759` | `0.0685` | `68.4%` | `0.1267` | `82.7%` | `22.17` | `0.94` | `0.230` | `0.770` |
| **After** | **OL** | `0.4498` | `0.4906` | `0.0654` | `70.1%` | `0.1178` | `83.9%` | `19.54` | `0.94` | `0.234` | `0.766` |
| **After** | **LO** | **`0.0363`** | **`0.0366`** | **`0.0174`** | **`85.7%`** | **`0.0181`** | **`96.4%`** | **`3.97`** | **`0.18`** | `0.178` | `0.822` |
| **After** | **OO** | `0.0000` | `0.0001` | `0.0122` | `93.8%` | `0.0045` | `100.0%` | `0.91` | `0.12` | `0.172` | `0.828` |

> **Bilateral note:** Conditional independence of L/R feet is retained by construction; the oracle does not introduce cross-foot dependencies.

### Paired Bootstrap 95% CIs (Config C, Seed `3407`, Before Stage II, 128 Source Motions)
- `OL - LL` Node TV: **`-0.0984`** `[-0.1238, -0.0720]`
- `LO - LL` Node TV: **`-0.5043`** `[-0.5387, -0.4704]` (**93.2%** error reduction)
- `OO - LL` Node TV: **`-0.5414`** `[-0.5763, -0.5036]` (exact `OO` max error `7.92e-7 – 1.15e-6`)
- `OL - LL` Switch MAE: `-0.0015` `[-0.0036, +0.0004]` (not significant)
- `LO - LL` Switch MAE: **`-0.0484`** `[-0.0568, -0.0398]`

### Fallback Row Sensitivity (Config C, Seed `3407`, `196,448` valid `(t, i)` rows)
- `eps = 1e-6`: `114,218 / 196,448` (`58.14%`)
- `eps = 1e-9`: `87,607 / 196,448` (`44.60%`)
- `eps = 1e-12`: `30,986 / 196,448` (`15.77%`)
- `eps = 1e-15`: `17,040 / 196,448` (`8.67%`)

### Controls (`A_learned`, `B_fixed_smpl_prior`, Before Stage II, Mean across 3 Seeds)
- **A (`A_learned`):** `KL_π = 0.6346` (`2.24%` share), `KL_M/t = 0.2608`, `Acc_π = 78.9%`, `Acc_M = 90.6%`; Node TV: `LL=0.4383`, `OL=0.4134`, **`LO=0.0177`**, `OO=0.0000`.
- **B (`B_fixed_smpl_prior`):** `KL_π = 0.8573` (`3.18%` share), `KL_M/t = 0.2448`, `Acc_π = 73.4%`, `Acc_M = 90.6%`; Node TV: `LL=0.5352`, `OL=0.4352`, **`LO=0.0406`**, `OO=0.0000`.

---

## 3. Temporal Error Propagation & Initial-State Persistence

Half-life of `||γ_t(LL) - γ_t(OL)||_TV` (Config C):
- Seed `3407`: **`1.20 s`** (`24` frames)
- Seed `3408`: **`1.15 s`** (`23` frames)
- Seed `3409`: **`1.40 s`** (`28` frames)

Initial-state errors are **not** rapidly washed out: because learned transition matrices are strongly self-transitioning, a wrong `π_η` shifts state marginals for over a full second (`23–28` frames at 20 fps). See `figures/temporal_error_propagation.png`.

---

## 4. Transition Matrix KL Breakdown (Config C, Seed `3407`, Before Stage II)

Total occupancy-weighted transition KL: **`6,344.0` nats** across the validation panel.
- **By canonical transition regime:**
  - `FREE`: **`3,684.46`** (`58.1%`)
  - `SLIDE`: **`2,067.09`** (`32.6%`)
  - `STICK`: `592.45` (`9.3%`)
- **By structural transition group:**
  - Ground-to-ground switches: **`3,407.03`** (`53.7%`)
  - Self-transitions: `1,223.40` (`19.3%`)
  - Air-to-ground: `1,170.53` (`18.5%`)
  - Ground-to-air: `543.04` (`8.6%`)
- **Top 8 individual `(i → j)` transition errors:**
  1. `FL_SK → FL_SL`: `754.3` (`11.9%`)
  2. `FL_SK → TT_SK`: `468.5` (`7.4%`)
  3. `TT_SK → TT_SL`: `421.5` (`6.6%`)
  4. `FL_SK → FL_SK`: `379.0` (`6.0%`)
  5. `AIR → FF_SK`: `378.8` (`6.0%`)
  6. `FL_SK → TT_SL`: `322.8` (`5.1%`)
  7. `FL_SL → FF_SK`: `319.4` (`5.0%`)
  8. `TT_SL → AIR`: `288.2` (`4.5%`)

See `figures/transition_heatmaps_C.png`.

---

## 5. Text-Conditioning Effectiveness (`π` vs. `M`, Config C)

| Stage | Comparison | $\Delta\mathrm{KL}_\pi$ (per seq) | $\Delta\mathrm{KL}_M$/t (per trans) | $\Delta\mathrm{KL}_M$ (seq total) |
|---|---|---:|---:|---:|
| **Before II** | Deranged − Correct | **`+0.2394`** | `+0.1073` | **`+10.25`** |
| **Before II** | Pooled − Correct | `+0.0288` | **`+0.0404`** | **`+3.45`** |
| **After II** | Deranged − Correct | **`+0.2310`** | `+0.1220` | **`+11.42`** |
| **After II** | Pooled − Correct | `+0.0059` | **`+0.0400`** | **`+3.93`** |

Relative to **training-pooled unconditional statistics** (the fair baseline without hallucinated wrong-action conditioning), text conditioning gives **negligible benefit to $\pi_\eta$** (`+0.0288 → +0.0059` nats) and provides its real sequence-level gain through **$M_{\eta,t}$** (`+3.45 → +3.93` nats/sequence). See `figures/text_conditioning_split.png`.

---

## 6. Independent Physical Validation (`LL`, `OL`, `LO`, `OO`)

> **UnderPressure partition disclosure:** Only the HumanML3D train-aligned cache (`/disk4/jaehoon/physmard_sensor_research/cache/underpressure_t2m_humanml3d_train_v1.npz`, `test_partition_accessed: false`) exists locally — no separate subject-partitioned raw UnderPressure dataset is available on disk. To avoid evaluating on the 512 motions used for contact-model training, we sampled **`64` motions disjoint from the 512 training IDs**. Claims are restricted to binary foot loading (`1 - P(AIRBORNE)`).

| Benchmark | Config | **LL** | **OL** | **LO** | **OO** |
|---|---|---:|---:|---:|---:|
| **Synthetic 7-state (`exact_smpl_mean`, F1)** | C (3-seed mean) | `0.036` | `0.130` | `0.361` | **`0.365`** |
| **Synthetic 7-state (`offset_plus_2cm`, F1)** | C (3-seed mean) | `0.036` | `0.130` | `0.361` | **`0.365`** |
| **Synthetic 7-state (`kinematic_noise_5mm`, F1)** | C (3-seed mean) | `0.036` | `0.130` | `0.241` | **`0.245`** |
| **UnderPressure binary loading (F1)** | C (3-seed mean) | **`0.9888`** | `0.9838` | `0.9465` | `0.9428` |
| **UnderPressure binary loading (Brier ↓)** | C (3-seed mean) | **`0.0380`** | `0.0406` | `0.0934` | `0.1007` |
| **UnderPressure binary loading (F1)** | A (seed `3407`) | **`0.9882`** | `0.9860` | `0.9445` | `0.9436` |
| **UnderPressure binary loading (F1)** | B (seed `3407`) | **`0.9876`** | `0.9825` | `0.9489` | `0.9451` |

**Critical finding:** Better posterior reproduction (**`LL → OO`**) **improves** synthetic 7-state Macro-F1 (`0.036 → 0.365`, since the prior alone lacks observation conditioning), **but systematically *degrades* real UnderPressure binary foot-loading detection** (`F1: 0.9888 → 0.9428`, `Brier: 0.0380 → 0.1007`, reproduced identically on `A`, `B`, and `C`). This points directly to a **posterior-supervision limitation** for binary contact loading (over-sensitive kinematic likelihoods reassigning loaded frames to `AIRBORNE`), distinct from prior prediction error.

---

## 7. Answers to All 10 Required Questions

1. **How accurately does the model predict $\pi$?** Poorly per sequence: `CE = 1.069`, `KL = 0.959` nats, `Acc = 69.9%` (vs. `A`: `78.9%`, `B`: `73.4%`).
2. **How accurately does the model predict $M$?** Much better per transition: `CE = 0.316`, `KL = 0.241` nats/trans, `Acc = 91.6%` (vs. `A`/`B`: `90.6%`).
3. **Which contributes more to sequence-level KL divergence?** **$M_{\eta,t}$ overwhelmingly (`96.4%` vs. `3.6%` for $\pi_\eta$)** across all configs (`A`: `97.8%`, `B`: `96.8%`, `C`: `96.4%`).
4. **Which contributes more to predictive calibration failures?** **$M_{\eta,t}$**: replacing $M_\eta \to M^*$ (`LO`) raises switch-freq 90% coverage from `75.4% → 87.8%` (and grounded coverage `83.7% → 96.9%`), whereas `OL` leaves switch-freq coverage at `72.5%` (unchanged/slightly worse).
5. **How long do initial-state prediction errors persist?** Long: **`1.15–1.40 s` (`23–28` frames)** half-life in Config C.
6. **Which specific transitions are poorly predicted?** `FREE` (`58.1%` of transition KL) and `SLIDE` (`32.6%`), especially ground-to-ground switches (`53.7%`): `FL_SK → FL_SL` (`11.9%`), `FL_SK → TT_SK` (`7.4%`), `TT_SK → TT_SL` (`6.6%`).
7. **Does text conditioning primarily benefit $\pi$ or $M$?** Relative to pooled unconditional stats, **almost exclusively $M$** (`+3.45 → +3.93` nats/seq vs. `+0.0288 → +0.0059` nats for $\pi$).
8. **Did Stage II distillation improve either component?** No improvement in KL for either (`KL_π: 0.959 → 0.982`, `KL_M/t: 0.241 → 0.241`), and switch-freq 90% coverage dropped (`75.4% → 68.4%`), though **deranged-text advantage on $M$ improved** (`+10.25 → +11.42` nats/seq).
9. **Does improved posterior reproduction translate into improved independent physical accuracy?** **No on UnderPressure binary loading** (`LL → OO`: F1 drops `0.9888 → 0.9428`, Brier worsens `2.65×` from `0.0380 → 0.1007` across A/B/C). **Yes on synthetic 7-state sub-state recovery** (`0.036 → 0.365`).
10. **What is the primary bottleneck?** **A combination of:** (a) **transition-matrix ($M_{\eta,t}$) error** dominating sequence-level KL (`96.4%`), framewise marginal error (`93.2%`), and calibration failures; (b) **slow initial-state decay** (`1.2–1.4 s` half-life); and (c) **posterior-supervision bias** against real UnderPressure binary loading (causing `OO` to underperform `LL`).

---

## 8. Reproduction Commands
```bash
cd /home/sogang/jaehoon/MARDM/fixed_geom_wt
pytest -q research/fixed_geometry_contact/prior_component_diagnostic/test_oracle_utils.py
CUDA_VISIBLE_DEVICES=3 python -u research/fixed_geometry_contact/prior_component_diagnostic/run_diagnostic.py
```
