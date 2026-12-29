# Matched AIR-height continuation: measured results

## Experiment and audit

Two arms resumed the same raw update-2,000 physics checkpoint and each completed exactly 100 updates (2,001–2,100). P0 retained the historical physical objective; P1 added only the calibrated AIR-pad Gaussian likelihood. The checkpoint SHA-256 was `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`. Both arms retained raw/EMA weights, optimizer state (160 entries), scheduler, RNG state, epoch 6, and data offset. Their per-update source/batch, timestep, contact geometry/state, and forward RNG hashes match across all 100 updates. Each arm’s objective reconstructs from its logged components within 0.002; gradient clipping activated on all 100 updates. The fixed-real-batch preflight established P1−P0 = AIR NLL before model divergence. Post-update component values are not subtracted across diverged models.

The calibrated observation parameters were read from the frozen posterior: AIR pad mean 0.12672114 m and SD 0.07805517 m. The AIR support landmark is PAD (index 1). The experiment used four RTX A6000 GPUs; all training ran on GPU. There was one matched training trajectory per arm, so intervals below quantify matched generation seeds, not training-seed variability.

## Table 1 — AIR execution

| Metric | Start | P0 +100 | P1 +100 | P1−P0 (95% CI; n=8 seed blocks) |
|---|---|---|---|---|
| Selected AIR pad height (cm) | 2.198 | 2.962 | 2.956 | -0.007 [-0.012, -0.003] (n=8) |
| Mean minimum whole-foot clearance (cm) | -0.316 | 0.682 | 0.675 | -0.007 [-0.012, -0.002] (n=8) |
| Peak minimum whole-foot clearance (cm) | 2.023 | 3.049 | 3.037 | -0.013 [-0.021, -0.006] (n=8) |
| Prescribed AIR frames above tolerance (%) | 12.176 | 16.641 | 16.696 | 0.056 [0.000, 0.167] (n=8) |
| Lift event recall, onset within 4 frames (%) | 22.222 | 29.861 | 29.861 | 0.000 [0.000, 0.000] (n=8) |
| Absolute lift onset error (frames) | 1.962 | 1.736 | 1.736 | 0.000 [0.000, 0.000] (n=8) |
| AIR horizontal speed (cm/s) | 49.771 | 46.997 | 47.005 | 0.008 [-0.008, 0.029] (n=8) |
| AIR absolute vertical speed (cm/s) | 17.858 | 17.538 | 17.519 | -0.019 [-0.027, -0.011] (n=8) |

Each row summarizes 16 prescribed plans × eight matched seeds (128 motions per checkpoint); the shared start is the existing raw P update-2,000 panel. Lift event recall counts prescribed AIR events with generated clearance-event onset within 4 frames; onset error is averaged over matched physical-clearance events. Whole-foot clearance is the minimum of heel, pad, and toe-tip, reported separately from pad height. The tolerance is 2.0288 cm.

## Table 2 — STICK preservation

| Metric | Start | P0 +100 | P1 +100 | P1−P0 (95% CI; n=8 seed blocks) |
|---|---|---|---|---|
| Grounded STICK support speed (cm/s) | 27.050 | 15.483 | 15.492 | 0.010 [-0.032, 0.041] (n=8) |
| STICK interval displacement (cm) | 19.688 | 15.144 | 15.148 | 0.003 [-0.013, 0.017] (n=8) |
| Grounded STICK fraction (%) | 77.574 | 80.411 | 80.437 | 0.026 [-0.002, 0.052] (n=8) |
| Incorrectly airborne STICK edges (%) | 6.695 | 6.376 | 6.335 | -0.041 [-0.082, -0.010] (n=8) |
| STICK penetration fraction (%) | 60.781 | 52.675 | 52.673 | -0.002 [-0.042, 0.043] (n=8) |
| Grounded-and-stationary success rate | not separately thresholded by the existing evaluator | — | — | — |

The reused evaluator does not define a separate grounded-and-stationary thresholded success rate. Grounded fraction and grounded support speed are reported independently.

## Table 3 — SLIDE preservation

| Metric | Start | P0 +100 | P1 +100 | P1−P0 (95% CI; n=8 seed blocks) |
|---|---|---|---|---|
| SLIDE horizontal support speed (cm/s) | 38.415 | 26.361 | 26.365 | 0.005 [-0.011, 0.020] (n=8) |
| SLIDE absolute vertical speed (cm/s) | 8.905 | 6.194 | 6.186 | -0.008 [-0.029, 0.005] (n=8) |
| Grounded SLIDE fraction (%) | 74.846 | 79.784 | 79.784 | 0.000 [0.000, 0.000] (n=8) |
| SLIDE interval displacement (cm) | 37.458 | 26.666 | 26.668 | 0.002 [-0.026, 0.025] (n=8) |
| Grounded SLIDE horizontal speed (cm/s) | 41.185 | 24.776 | 24.779 | 0.003 [-0.012, 0.016] (n=8) |
| SLIDE penetration fraction (%) | 51.235 | 45.988 | 45.988 | 0.000 [0.000, 0.000] (n=8) |

## Table 4 — General movement and quality

| Metric | Start raw | P0 raw 2100 | P1 raw 2100 | P1−P0 |
|---|---|---|---|---|
| Root-relative joint ROM (m) | 0.2491 | 0.2203 | 0.2203 | 0.0000 |
| Non-foot joint speed (m/s) | 0.3185 | 0.2747 | 0.2747 | 0.0000 |
| Root speed (cm/s) | 19.2803 | 15.9269 | 15.9309 | 0.0040 |
| Root travel (m) | 0.8414 | 0.6948 | 0.6950 | 0.0002 |
| FID | 1.3579 | 1.7557 | 1.7566 | 0.0009 |
| R-Precision top-1 | 30.47 | 30.86 | 30.86 | 0.00 |
| R-Precision top-2 | 44.92 | 44.92 | 45.70 | 0.78 |
| R-Precision top-3 | 55.86 | 60.16 | 59.77 | -0.39 |
| Matching distance | 4.3824 | 4.4259 | 4.4276 | 0.0017 |
| CLIP alignment | 0.5243 | 0.5210 | 0.5208 | -0.0002 |
| Diversity | 8.9004 | 8.8712 | 8.8714 | 0.0002 |

FID, R-Precision, matching distance, CLIP alignment, and diversity use the same fixed 256-motion panel, captions, saved contact schedules, seed 58021, CFG 1, 18 MAR iterations, and 50 DDPM steps. These are single-panel point estimates. EMA quality at 2100: P0 FID 1.69734, P1 FID 1.69664; R-Precision top-1/2/3 was 0.3086/0.4766/0.5859 for both; matching 4.3885/4.3881, CLIP 0.52843/0.52844, diversity 8.9781/8.9770.

## Table 5 — Physical trajectory

| Global update | Arm | AIR mean whole-foot cm | AIR above tolerance % | STICK grounded speed cm/s | STICK displacement cm | STICK grounded % | SLIDE speed cm/s | Root speed cm/s | Root travel m |
|---|---|---|---|---|---|---|---|---|---|
| 2000 | START | -0.32 | 12.18 | 27.05 | 19.69 | 77.57 | 38.41 | 19.28 | 0.84 |
| 2025 | P0 | 0.48 | 17.14 | 15.46 | 15.37 | 77.13 | 27.69 | 16.24 | 0.71 |
| 2025 | P1 | 0.48 | 17.09 | 15.46 | 15.37 | 77.15 | 27.68 | 16.24 | 0.71 |
| 2050 | P0 | 0.57 | 13.87 | 15.91 | 14.64 | 82.15 | 24.47 | 16.15 | 0.71 |
| 2050 | P1 | 0.56 | 13.87 | 15.89 | 14.65 | 82.17 | 24.47 | 16.15 | 0.71 |
| 2100 | P0 | 0.68 | 16.64 | 15.48 | 15.14 | 80.41 | 26.36 | 15.93 | 0.69 |
| 2100 | P1 | 0.68 | 16.70 | 15.49 | 15.15 | 80.44 | 26.37 | 15.93 | 0.69 |

## Raw quality trajectory (same 256-motion panel)

| Global update | Arm | FID | R-Precision top-1 % | R-Precision top-2 % | R-Precision top-3 % | Matching distance | CLIP alignment | Diversity |
|---|---|---|---|---|---|---|---|---|
| 2000 | START | 1.3579 | 30.47 | 44.92 | 55.86 | 4.3824 | 0.5243 | 8.9004 |
| 2025 | P0 | 1.6971 | 31.25 | 47.66 | 58.59 | 4.4291 | 0.5237 | 8.9972 |
| 2025 | P1 | 1.6983 | 30.86 | 47.66 | 58.59 | 4.4289 | 0.5237 | 8.9950 |
| 2050 | P0 | 2.2721 | 30.08 | 46.88 | 57.81 | 4.3851 | 0.5264 | 8.7258 |
| 2050 | P1 | 2.2735 | 30.47 | 46.88 | 57.42 | 4.3854 | 0.5260 | 8.7245 |
| 2100 | P0 | 1.7557 | 30.86 | 44.92 | 60.16 | 4.4259 | 0.5210 | 8.8712 |
| 2100 | P1 | 1.7566 | 30.86 | 45.70 | 59.77 | 4.4276 | 0.5208 | 8.8714 |

## Table 6 — Walking execution by foot (update 2100 and shared start)

| Arm | Step | Foot | AIR pad cm | AIR min-foot cm | AIR above tol % | Target lifts, opposite STICK % | Opposite grounded % | Both execute % | Grounded STICK cm/s | False AIR on STICK edges % | AIR event recall 4f % | Onset error frames |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| START | 2000 | left | 1.682 | -0.839 | 16.016 | 16.016 | 80.859 | 14.844 | 111.837 | 7.167 | 37.500 | 1.200 |
| START | 2000 | right | 1.565 | -0.265 | 12.500 | 12.500 | 44.141 | 4.688 | 67.568 | 7.167 | 31.250 | 2.056 |
| P0 | 2100 | left | 2.349 | 0.205 | 19.531 | 19.531 | 91.797 | 19.531 | 44.672 | 7.000 | 46.875 | 1.682 |
| P0 | 2100 | right | 2.263 | 0.518 | 19.141 | 19.141 | 82.422 | 15.625 | 33.570 | 6.000 | 43.750 | 1.182 |
| P1 | 2100 | left | 2.349 | 0.204 | 19.531 | 19.531 | 91.797 | 19.531 | 44.564 | 7.000 | 46.875 | 1.682 |
| P1 | 2100 | right | 2.265 | 0.518 | 19.531 | 19.531 | 82.812 | 16.016 | 33.568 | 6.000 | 43.750 | 1.182 |

Walking P1−P0 side-specific differences with paired seed-block intervals are in [`walking_paired_differences_2100.csv`](walking_paired_differences_2100.csv).

Walking rows keep the two feet separate and use the original prescribed masks. The CSV also contains update-2,025/2,050/2,100 and side-specific event summaries in the underlying per-motion/per-foot artifacts.

## Contact posterior and counterfactual readouts

Pooled seven-state, AIR/STICK/SLIDE behavior, and grounded/airborne posterior recovery at update 2,100:

| Arm | Readout | Level | Frames | Accuracy | Supported macro-F1 |
|---|---|---|---|---|---|
| P0 | posterior_trained_prior | full7 | 21504 | 0.4382 | 0.2053 |
| P0 | posterior_trained_prior | behavior3 | 21504 | 0.5954 | 0.3285 |
| P0 | posterior_trained_prior | ground2 | 21504 | 0.8841 | 0.5543 |
| P0 | posterior_uniform_prior | full7 | 21504 | 0.4118 | 0.1959 |
| P0 | posterior_uniform_prior | behavior3 | 21504 | 0.5682 | 0.3133 |
| P0 | posterior_uniform_prior | ground2 | 21504 | 0.8884 | 0.5464 |
| P1 | posterior_trained_prior | full7 | 21504 | 0.4383 | 0.2054 |
| P1 | posterior_trained_prior | behavior3 | 21504 | 0.5955 | 0.3286 |
| P1 | posterior_trained_prior | ground2 | 21504 | 0.8842 | 0.5544 |
| P1 | posterior_uniform_prior | full7 | 21504 | 0.4115 | 0.1959 |
| P1 | posterior_uniform_prior | behavior3 | 21504 | 0.5678 | 0.3128 |
| P1 | posterior_uniform_prior | ground2 | 21504 | 0.8884 | 0.5464 |

Per-state precision, recall, and F1 for each readout are in [`posterior_recovery_2100.csv`](posterior_recovery_2100.csv). `posterior_trained_prior` and `posterior_uniform_prior` remain distinct. A zero-support state has undefined recall/F1 and is marked `—`. Plan-family counterfactual top-1 and MRR summaries are in [`plan_identification_summary_2100.csv`](plan_identification_summary_2100.csv); underlying plan/seed scores are in [`physical/plan_identification.csv.gz`](physical/plan_identification.csv.gz), with physical event timing and per-foot confusions in the other compressed CSVs.

## 256-motion selectivity

| Arm comparison | Matched state | n sources | STICK change % | AIR/SLIDE change % | STICK−other (pp) | CI low (pp) | CI high (pp) |
|---|---|---|---|---|---|---|---|
| P0-START | AIR | 184 | -13.181 | 4.547 | -17.729 | -34.575 | -4.229 |
| P0-START | SLIDE | 202 | -12.622 | -2.388 | -10.234 | -19.816 | -1.433 |
| P1-START | AIR | 184 | -13.173 | 4.603 | -17.775 | -34.602 | -4.268 |
| P1-START | SLIDE | 202 | -12.604 | -2.257 | -10.346 | -19.977 | -1.516 |
| P1-P0 | AIR | 184 | 0.018 | 0.117 | -0.099 | -0.300 | 0.036 |
| P1-P0 | SLIDE | 202 | 0.025 | 0.075 | -0.050 | -0.161 | 0.048 |

Percent speed changes are source-paired. AIR uses the evaluator’s ankle/toe horizontal motion speed; STICK and SLIDE use the selected support-point horizontal speed. Sources, feet, and frame windows are matched within each arm comparison.

## Training AIR NLL

| Arm | Updates | Mean AIR NLL | SD across logged batches | Count |
|---|---|---|---|---|
| P0 | all100 | 41.9562 | 11.7010 | 100 |
| P0 | first25 | 42.4633 | 8.7636 | 25 |
| P0 | last25 | 40.4045 | 10.0533 | 25 |
| P1 | all100 | 41.9522 | 11.6997 | 100 |
| P1 | first25 | 42.4617 | 8.7624 | 25 |
| P1 | last25 | 40.3986 | 10.0512 | 25 |

AIR NLL is batch/timestep dependent. The first/last 25 update means are descriptive minibatch traces, not a fixed validation objective.

## Decision answers

1. **Whole-foot clearance:** no incremental improvement from P1. Both continuations increased mean AIR minimum-foot clearance from the shared start, but P1 is slightly lower than P0 at 2,100 (see Table 1 CI).
2. **Genuinely airborne frames:** P1 is only 0.056 percentage points above P0, with a seed-block interval touching zero; no resolved gain.
3. **Correct foot and time:** matched-window target lift and opposite-foot support differences are tiny; event recall/onset results show no material P1 advantage.
4. **Grounded STICK:** P1 preserves P0. Relative to start, both arms continue the marked STICK improvements; the P1−P0 speed/displacement differences are near zero.
5. **SLIDE:** P1 preserves P0, with no resolved change in speed, grounded fraction, or displacement.
6. **Selectivity:** P1 does not change selectivity relative to P0. Both continuations show a larger source-level STICK speed reduction than AIR or SLIDE on motions containing both states, but the paired P1−P0 differential intervals include zero.
7. **Generation quality:** raw FID worsens from 1.3579 at start to about 1.756 for both arms. P1−P0 quality differences are negligible; EMA metrics are also nearly identical.
8. **AIR objective vs motion:** mean sampled AIR NLL fell by about 2.06 from the first to last 25 updates in both arms (42.46 to 40.40 for P0; 42.46 to 40.40 for P1). This change also occurs in P0, and P1 has no corresponding whole-foot clearance advantage.
9. **Attribution:** the AIR execution gains from update 2,000 occur in both continuation arms. P1 adds no meaningful measured AIR, STICK, SLIDE, or quality change over P0 in these 100 updates.
10. **Longer continuation:** these data do not justify prioritizing a longer run of the same calibrated term: no incremental whole-foot lift benefit was resolved, and raw quality was worse for both arms than the shared baseline. This short result does not establish what a longer horizon would do.

## Artifacts

Detailed prescribed motion/foot/state rows, event windows, posterior confusion matrices, plan-identification outcomes, and compressed per-frame measurements are under `physical/`. The 256-motion corrected per-foot source comparisons are under `quality_per_foot/`. Generated motion arrays and six resumable checkpoints remain on the research server under `/disk2/janine/mardm_matched_air_height_continuation/`; their hashes and counts are recorded in `artifact_manifest.json`.
