# Matched temporal denoiser continuation under C2

## Question and scope

This is a single-seed, 100-update architecture screen from the matched physics-trained update-2,000 checkpoint. It asks whether local temporal communication inside the noisy-token denoiser improves selective velocity correction or prescribed contact execution under the existing B + C2 objective. It does not test longer training, and an absence of gains over 100 updates is not evidence that temporal mechanisms cannot help in other settings.

A is the pointwise residual MLP, B the radius-two masked temporal convolution, and C the radius-two local self-attention. All use the same matched objective, training stream and 16-plan contact panel. Raw weights are primary; EMA is reported separately. The source checkpoint SHA-256 is `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` (update 2000, epoch 6, offset 5440); all resumed from its raw weights, saved AdamW and scheduler states. It is the `B_physics` checkpoint, not another similarly named mature continuation.

## Implementation and training verification

Each adapter is inserted after the existing denoiser residual blocks and before the prediction layer. Counts are A 123,681, B 121,347 and C 124,340 trainable parameters (within 2.5%). B/C preserve original selected-token coordinates and only communicate within the same motion, diffusion replica and CFG branch, for offsets −2…+2; absent queries, padding and unavailable targets are masked. No clean target is injected. The existing MAR context path is unchanged.

All arms completed exactly 100 updates (global 2000→2100) with finite losses. The unchanged existing objective is reconstruction + existing physical likelihood components + native-precision C2 increment, at `c_PIDM=0.0003890523122530724`; no other loss or architecture variable changed. The new objective matched the frozen replay exactly on the fixed draw: reconstruction, each physical component, C2, total, prediction hash and shared-generator gradient hash all had zero observed difference. Initial raw/EMA prediction and generation equivalence passed. Existing optimizer moments and 462 parameter slots mapped exactly, new adapter moments started empty, `None`-gradient skip behavior was retained, and disposable AdamW checks were finite. Global clipping activated on all 100 updates for every arm. Across the three arms and 100 updates, matched data/order, timestep, posterior state/geometry and forward RNG hashes had zero mismatches. Runtime was 573 s (A), 621 s (B), 601 s (C). Details: `experiment.json`, `preflight.json`, `optimizer_preflight.json`, and `training_progress_2000_2100.jsonl`.

The first +0 shadow replay exposed a state-restore bug for new adapter parameters that had no saved AdamW moments. The diagnostic stopped on its exact optimizer-state check; no result from that attempt was accepted. A minimal research-only correction now removes state created by disposable updates for originally empty entries. The corrected A/B/C +0 and +100 replays report the model digest and optimizer-state snapshot unchanged.

The pointwise A arm remained directly token-wise in isolated denoiser sensitivity. B and C learned tiny but measurable neighboring-token response. Mean neighbor-to-self response ratio across offsets ±1/±2 and tested timesteps was B: 0, 2.77e−6, 3.66e−6, 5.33e−6 at updates 2000/2025/2050/2100; C: 0, 1.43e−6, 1.36e−6, 1.81e−6. At +100 the largest observed ratios were 1.68e−5 (B) and 7.58e−6 (C); beyond-radius response was zero. Thus the communication path was used, but was extremely weak. Sensitivity is not evidence of useful coordination.

## Native prescribed-contact execution

The existing 16 manual plans, eight seeds, contact tensors, prompts, lengths, geometry and inference protocol were replayed. The corrected per-foot evaluator used prescribed labels; results were never relabeled by posterior states. Fourteen complete 128-motion sets (baseline raw/EMA, all arms raw at +25/+50/+100, all arms EMA at +100) are saved on the research server. Per-motion/per-foot, event, confusion, plan-identification and compressed per-frame measurements are under `results/prescribed/`. Paired comparisons use plan/seed clustered bootstrap intervals (2,000 resamples), not frame-level independent samples. Counts below are matched plan/seed observations; state-specific windows have smaller eligible edge counts as recorded in the per-motion CSVs.

The table reports baseline update 2000 → +100, with paired difference and 95% CI. Speeds are converted from the stored m/s to cm/s. R/P columns are replaced here by the experimental arms A/B/C against the shared baseline.

| Prescribed state / foot / metric | Baseline | A +100 | A−base (95% CI) | B +100 | C +100 | Matched |
|---|---:|---:|---:|---:|---:|---:|
| STICK left horizontal speed (cm/s) | 21.8 | 18.5 | −3.3 (−6.1, −0.5) | 18.5 | 18.5 | 128 |
| STICK right horizontal speed (cm/s) | 25.2 | 20.5 | −4.7 (−7.8, −2.0) | 20.5 | 20.5 | 128 |
| STICK left grounded horizontal speed (cm/s) | 30.8 | 17.9 | −12.9 (−24.6, −3.5) | 17.9 | 17.9 | 124 |
| STICK right grounded horizontal speed (cm/s) | 23.3 | 15.7 | −7.6 (−16.7, −2.5) | 15.7 | 15.7 | 124 |
| STICK left grounded fraction | .815 | .844 | +.028 (−.035, +.097) | .844 | .844 | 128 |
| STICK right grounded fraction | .736 | .749 | +.012 (−.062, +.078) | .749 | .749 | 128 |
| STICK left abs vertical speed (cm/s) | 7.2 | 6.7 | −0.5 (−1.2, +0.2) | 6.7 | 6.7 | 128 |
| STICK right abs vertical speed (cm/s) | 8.1 | 7.3 | −0.8 (−1.5, −0.3) | 7.3 | 7.3 | 128 |
| SLIDE left horizontal speed (cm/s) | 38.2 | 30.7 | −7.5 (−24.9, +10.0) | 30.7 | 30.7 | 16 |
| SLIDE right horizontal speed (cm/s) | 38.9 | 26.2 | −12.7 (−22.9, −3.3) | 26.2 | 26.2 | 8 |
| SLIDE left abs vertical speed (cm/s) | 9.2 | 7.6 | −1.6 (−3.8, +0.5) | 7.6 | 7.6 | 16 |
| SLIDE right abs vertical speed (cm/s) | 8.3 | 6.4 | −2.0 (−4.7, 0.0) | 6.4 | 6.4 | 8 |
| AIR left support height (cm) | −0.67 | 0.80 | +1.47 (+0.51, +3.91) | 0.80 | 0.80 | 56 |
| AIR right support height (cm) | 0.04 | 0.96 | +0.92 (+0.43, +1.47) | 0.96 | 0.96 | 56 |
| AIR left airborne fraction | .120 | .165 | +.045 (−.018, +.173) | .165 | .165 | 56 |
| AIR right airborne fraction | .124 | .200 | +.076 (−.022, +.211) | .200 | .200 | 56 |
| AIR left penetration-frame fraction | .753 | .568 | −.185 (−.377, −.045) | .568 | .568 | 56 |
| AIR right penetration-frame fraction | .700 | .542 | −.158 (−.295, −.042) | .542 | .542 | 56 |

The +100 physical changes are practically identical across temporal mechanisms. On the paired panel, B−A was about −0.08 cm/s in left grounded STICK speed (CI −0.34 to +0.03); C−A about −0.04 cm/s (CI −0.11 to −0.003). Differences for AIR height, AIR fraction and SLIDE speed were around 0.01–0.03 cm/s or 0–0.2 percentage points. There is no substantial temporal-arm advantage in these observations.

The common continuation did reduce STICK speed, including among genuinely grounded frames, so the reduction is not explained solely by prescribed STICK frames being airborne. It also reduced STICK vertical speed and penetration. However, the walking decomposition shows the failure persists: baseline-to-A prescribed walking STICK grounded fraction rose from .736 to .775 (left) and .719 to .812 (right), while grounded STICK speed fell 1.118→0.464 m/s (left) and 0.676→0.327 m/s (right). These are still sizable slips. For prescribed walking AIR, actual airborne fraction rose only .160→.223 left and .125→.215 right; most prescribed AIR frames therefore remained below the evaluator's clearance threshold. AIR mean height did rise about 1.2 cm left and 0.9 cm right, but this is not reliable completion of lift timing. The observed changes are consistent with partial grounding/clearance improvement plus broad motion reduction, not selective temporal execution.

Across the entire panel, baseline root horizontal speed was 19.28 cm/s and travel 84.14 cm; A +100 was 17.00 cm/s and 73.95 cm (travel Δ −10.18 cm, 95% CI −23.01 to −0.44; 128 matched). Mean non-foot joint speed fell 31.85→28.63 cm/s, root-relative joint speed 18.81→16.54 cm/s, and root-relative joint range 24.91→22.64 cm. Some motion reduction accompanies the STICK gains. The modest rise in AIR height and reduction in penetration are also measured, so the change is not uniform suppression alone. SLIDE speed was lower, particularly on the right, and broad locomotion/articulation was reduced: this is a material trade-off, not unqualified improvement.

### Contact recovery (secondary evidence)

Equal-motion mean posterior classification over the prescribed panel improved similarly for all three arms from the shared update-2000 baseline. P1 seven-state accuracy rose .373→.427 (A; B .427, C .427); three-state behavior accuracy .534→.578 (A; B .578, C .578); P2 seven-state accuracy .351→.400 (A; B .400, C .400). Ground/air binary accuracy was about .872→.883 for P1 and .879→.888 for P2. These are posterior readouts, not direct proof of physical execution. Foot-specific confusion matrices, P1/P2, shifted and side-swapped controls, and plan identification are saved. The available fixed-panel evidence shows no measurable improvement attributable to temporal architecture. Event timing rows are retained, but event counts are small and should be interpreted at plan/seed level.

For directly measured physical-clearance AIR events, +100 four-frame event F1 increased from .068 to .095 on the left (paired 95% CI for change −.019 to +.080) and .058 to .086 on the right (CI −.011 to +.086). Left onset absolute error changed by +0.54 frames (CI −0.25 to +1.33); right changed by −0.42 (CI −1.50 to +1.17). These intervals do not establish a timing improvement, and absolute event F1 remains low.

### Matched contact interventions

Enabled-vs-disabled local mixing inference was replayed for B and C at +100 on early/late left/right unilateral lifts, left slide and a walking plan with identical seeds. Mean decoded world-coordinate absolute difference was 0.102 mm for B and 0.040 mm for C. Root travel changed by about 0.023 cm (B) and 0.004 cm (C); prescribed STICK horizontal speed changed by about 0.006 cm/s (B) and effectively zero (C). The effect of disabling the learned communication path is negligible on this subset. This suggests the learned cross-token path is too weak to have materially affected these motions, although the subset does not establish zero effect on every plan.

## Ordinary native quality panel

The existing matched 256-prompt panel produced the following values under one compatible evaluator. Raw update-2000 FID was 1.358; raw +100 A/B/C were 1.452/1.466/1.480. EMA baseline FID was 1.693; EMA +100 A/B/C were 1.671/1.669/1.672. Raw R-Precision@1 changed .305→.316/.316/.320; matching distance 4.382→4.394/4.392/4.393. EMA metrics remained close. These are descriptive panel results without independent training seeds; small differences should not be treated as reliable quality gains. CSV: `results/quality_summary.csv`. The prescribed panel and ordinary generation panel are separate.

## Gradient attribution

The population diagnostic is summarized per source/foot and fixes each longitudinal category to the A/update-2000 classification for the same matched training draw. `population_attribution_summary.csv` contains grouped results; `population_attribution_source_rows.csv.gz` preserves compact source rows. Current completed coverage is three matched training replicates for A/update-2000 and all arms/update-2100, plus A/C at update-2000 for two replicates and B at update-2000 for one. Three missing source-gradient jobs are still running; no held-out validation replay has completed yet. Treat this as training-draw evidence only, not a validation or population-generalization result.

At update 2100, pooling the completed matched training draws, the C2 contribution from the target source alone points in the favorable amplitude direction on 83% of AIR-overpredicted and 79% of SLIDE-overpredicted source/foot rows. C2 contributions from all other sources point favorably on only 19% and 22%, respectively. The complete aggregated C2 direction is favorable on 27% AIR-overpredicted and 42% SLIDE-overpredicted rows. For underpredicted AIR, the corresponding rates are 89% own-source, 94% other-source, and 95% full C2; underpredicted SLIDE is 81%, 69%, and 73%. This is direct evidence of cross-source interference, especially when the target is already too fast. Correct-direction fractions for full training gradient B+C2 at native 1× remain close to baseline B (AIR overpredicted 42%→44%, AIR underpredicted 80%→81%, SLIDE overpredicted 54%→55%, SLIDE underpredicted 56%→58%). Values are descriptive across source/foot rows with dependence by source and replicate; they are not frame-level independent estimates. A/B/C differences are small relative to batch variation.

The saved-state AdamW shadow replays are finite and restore the model/optimizer exactly. In 11 completed train-draw/checkpoint cases, adding native 1× C2 changed the update vector by 0.9–1.2% relative to B, with cosine 0.99993–0.99995. Global clipping was active in every case (clip multiplier 2.60e−5 to 3.67e−5; post-clip norm 1). Yet the finite AdamW updates reduced the original unscaled C2 AIR objective in every recorded case (actual change −0.047 to −0.114) and reduced C2 SLIDE objective in most cases (−0.0053 to +0.0041). Reconstruction also decreased slightly after the C2 update in all recorded cases; these values are local single-step changes, not long-run outcomes. Clipping applies one common scale to the combined gradient and does not erase the incremental C2 direction, but the actual displacement difference is small after AdamW moments and preconditioning. `native_adamw_shadow_summary.csv` retains baseline and native C2 rows only; larger precision rows from older diagnostic invocations are excluded from conclusions.

Numerical checks in the source diagnostic report C1/C2 finite-difference maximum errors below 1.6e−9, zero C2 gradient at the matched stationary case, and unchanged model/optimizer digests after disposable updates. Per-replicate source data and checks are retained in `results/gradient_attribution/`.

## Answers and limitations

1. **Did B/C learn neighboring-token use?** Yes, measurable direct sensitivity emerged, but it was tiny (mean ratios ≤5.33e−6) and disabled-mixing replay barely changed output.
2. **Did either improve fast/slow velocity corrections or gradient interference?** No demonstrated temporal-arm improvement. Source attribution shows cross-source interference for too-fast examples and favorable C2 directions for too-slow AIR, while the complete B+C2 native objective changes correct-direction rates only slightly. The finite AdamW update changes by about 1% and improves the unscaled C2 AIR objective on available train draws. The last matched attribution jobs and held-out validation remain pending.
3. **Did they improve prescribed STICK/AIR/SLIDE?** A/B/C results are effectively tied. The shared continuation reduced STICK speed and penetration and raised AIR height, but grounded slipping remains and most walking AIR frames still failed to clear. SLIDE movement also decreased.
4. **Did temporal arms preserve locomotion and quality?** No demonstrated advantage. All arms showed similar reductions in root/joint movement; +100 raw quality metrics were slightly worse on the 256-prompt panel, EMA nearly unchanged.
5. **Did self-attention beat convolution?** No measured practical difference over 100 updates; C's local response was even smaller than B's.
6. **Does the evidence justify longer continuation?** This short screen does not establish a reason to prefer B or C over A. Any later decision should wait for the completed attribution analysis and weigh the very weak learned communication path against essentially tied behavior. No claim here establishes long-run architectural limits.

All checkpoint, array, configuration, and evaluator provenance is recorded in `experiment.json` and the result manifests. Training checkpoints and world-coordinate motion arrays remain on the research server, not Git.
