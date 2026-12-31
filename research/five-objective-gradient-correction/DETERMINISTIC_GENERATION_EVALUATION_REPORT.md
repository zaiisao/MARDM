# Corrected validation and generation-quality evaluation

## Verdict

The three 100-update arms did **not** show a reliable selective-motion advantage over ordinary AdamW. The corrected deterministic validation confirms a real AIR-under-speed reduction shared by all arms, while AIR-over-speed error increased in all three. C had a small AIR-over improvement relative to A, and both C and D lowered SLIDE-over error relative to A, but those differences do not establish broad success: the absolute changes versus the shared update-2,000 checkpoint are mixed, SLIDE intervals include zero, and the prescribed generation panel shows low absolute AIR lift success with more opposite-foot lift. D reduced actual STICK speed more than A or C, but it did not consistently improve AIR/SLIDE execution. The 256-motion panel shows small shared movement changes and modest raw quality-score differences without uncertainty estimates.

These results do not justify extending this correction comparison to 500 updates on their own. They also do not show that the method cannot help at a longer horizon.

## RNG diagnosis and correction

`eval_panel()` saved and restored the caller's Python/NumPy/Torch RNG states, but it did not reset the RNG to the panel's stored `forward_seed` before calling the train-mode generator. Saving/restoring caller state protects downstream sampling; it does not make the forward draw panel-deterministic. Because the established denoising evaluation keeps the generator in `train()` mode (including its stochastic operations) and the CLIP module in `eval()`, unrelated prior RNG consumption changed predictions.

The minimal correction adds an optional `forward_seed` to `eval_panel()`, applies it immediately before the forward call, and restores the caller RNG in `finally`. The fixed and unseen panel seeds are read from their saved payload (`736907` and `821133`). The common-baseline cohort writer now passes the saved seed through this path. Evaluation mode semantics were preserved.

Empirical check on BASE/update 2000:

- Two calls without explicit panel seeding, with unrelated RNG draws between calls: predictions were not bitwise equal.
- Two calls with fixed seed `736907`, also separated by unrelated RNG draws: predictions were bitwise equal; maximum metric difference was `0`.
- Caller RNG hash before and after seeded evaluation matched.
- The regenerated seeded baseline matched the existing common baseline edge map on all `64,372` compared edges; maximum support-speed difference was `0 m/s`.
- The unseen panel was evaluated with its stored seed `821133` (`64,380` edges).

Thus the initialization disagreement among the former A/C/D validation rows is explained by different stochastic draws, not different initial weights. Those old stochastic validation tables are retained in `results/continuation/` but marked superseded in the original report. The new fixed cohorts use one corrected common update-2,000 map.

## Checkpoints and evaluation protocol

The raw initialization checkpoint is `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`. A/C/D raw checkpoints at +1, +5, +10, +25, +50 and +100 were independently verified against the continuation manifest; per-checkpoint hashes and panel seeds are in [`results/deterministic_validation/checkpoint_manifest.csv`](results/deterministic_validation/checkpoint_manifest.csv).

Fixed validation: the same 64 source motions and saved diffusion inputs at global updates `2000, 2001, 2005, 2010, 2025, 2050, 2100`. Unseen validation: the preselected disjoint 64-source panel at 2000 and 2100. The baseline error cohorts are held fixed. Paired confidence intervals resample source motions; repeated replicas, feet and edges remain clustered within their source. Source-balanced contrasts and edge-level correction/degradation fractions are provided in the CSVs below.

Prescribed-contact generation: the established 16 plans × eight matched seeds (128 generations per checkpoint), same prompts, lengths, initial noise, states and inference setup (CFG 1, 18 MAR iterations, 50 DDPM steps, temperature 1). Prescribed state masks define primary physical outcomes; no post-generation correction was applied. Shared initial arrays and per-motion paired results are in `results/continuation/`.

Quality panel: the existing 256-motion length-stratified generation protocol, deployment contact prior, common sampled contact schedules and same evaluator. Output arrays and contact schedules remain on the server. Raw A/C/D arrays were rerun with the common BASE contact schedules and reproduced the previously published scalar quality metrics exactly. Paired physical measurements were recomputed on the same panel with the existing corrected per-foot evaluator. Posterior readouts are not included in that physical re-evaluation; its physical masks are the common saved deployment-prior contact-state schedules.

## Deterministic denoising validation

Values below are source-balanced changes in mean absolute horizontal speed error from the common baseline, in cm/s; negative is improvement. Brackets are 95% paired source-bootstrap CIs. Fixed-panel sample sizes are 37 sources / 2,109 edges for AIR-over, 41 / 3,790 for AIR-under, 32 / 450 for SLIDE-over, 32 / 354 for SLIDE-under, and 63 sources / 52,864 STICK edges.

| Fixed cohort | A−BASE | C−BASE | D−BASE | C−A | D−A |
|---|---:|---:|---:|---:|---:|
| STICK absolute speed error | +0.056 [+0.020,+0.095] | +0.004 [−0.067,+0.081] | −0.263 [−0.361,−0.178] | −0.052 [−0.112,+0.007] | −0.319 [−0.411,−0.242] |
| AIR initially over-speed | +0.943 [+0.404,+1.507] | +0.713 [+0.110,+1.292] | +0.909 [+0.429,+1.429] | −0.230 [−0.446,−0.015] | −0.034 [−0.313,+0.307] |
| AIR initially under-speed | −1.758 [−2.467,−1.106] | −1.610 [−2.346,−0.937] | −1.764 [−2.555,−1.036] | +0.148 [−0.025,+0.316] | −0.006 [−0.189,+0.177] |
| SLIDE initially over-speed | +0.318 [−0.222,+0.921] | −0.786 [−1.680,+0.128] | −0.473 [−1.141,+0.175] | −1.105 [−1.647,−0.614] | −0.791 [−1.310,−0.379] |
| SLIDE initially under-speed | −0.105 [−0.415,+0.210] | −0.411 [−1.053,+0.134] | −0.004 [−0.482,+0.497] | −0.306 [−0.862,+0.117] | +0.101 [−0.150,+0.361] |

The most consistent pattern is AIR-under error reduction in every arm, paired with AIR-over error worsening in every arm. The very small C−A AIR-over contrast is negative, but C remains worse than the shared baseline. Both correction arms lower SLIDE-over error relative to A; their baseline contrasts have CIs crossing zero. D has a clear decrease in STICK absolute reference error relative to A, but actual persistent STICK speed must be read separately.

On the corrected common fixed panel, edge-weighted persistent STICK speed was `7.035 cm/s` at update 2000, `7.081 cm/s` for A, `7.041 cm/s` for C, and `6.817 cm/s` for D at +100. Source-balanced changes from baseline were A `+0.059 [0.021,0.101]`, C `+0.009 [−0.065,0.097]`, D `−0.242 [−0.355,−0.124] cm/s`. The separate absolute STICK-error row above is not a stationarity measure.

Initially within-tolerance errors were pushed outside the ±5 cm/s band for `18.3% [11.9,25.9]` of AIR edges with A, `19.1% [13.1,26.6]` with C and `15.6% [10.4,22.0]` with D; SLIDE figures were `12.0% [6.8,18.6]`, `14.8% [9.1,21.8]` and `12.3% [8.1,16.7]`. These are source-balanced edge proportions with source-resampled intervals.

The unseen 64-source panel shows a similar shared pattern, rather than a correction-specific separation. AIR-under error decreased by `2.00–2.44 cm/s`; AIR-over error increased by `0.68–1.26 cm/s` with broad intervals. SLIDE-over decreases were largest for C (`−1.18 [−2.68,+0.10] cm/s`), but remained uncertain. The paired fixed/unseen result rows include all milestones and arm contrasts.

![Corrected fixed-panel cohort trajectory](results/deterministic_validation/validation_trajectory.svg)

## Prescribed-contact generation

The generation panel is not the denoising validation. It evaluates generated motions conditioned directly on the 16 prescribed plans. The prior summary remains valid and shows:

- During target AIR intervals, pooled target-foot airborne fraction rose from about `2.2%` at update 2000 to `13.4%` (A), `12.8%` (C), and `10.6%` (D). Left-foot rate: `1.25% → 18.44% / 15.63% / 15.00%`; right-foot rate: `3.13% → 8.44% / 10.00% / 6.25%`.
- Opposite prescribed STICK feet exceeded the ground tolerance more often: about `2.3%` initially versus `7.0% / 7.4% / 6.6%` for A/C/D. Target lift therefore came with more wrong-foot lift events.
- Prescribed SLIDE target horizontal support speed fell from about `38.4 cm/s` to `30.8 / 29.7 / 29.7 cm/s` for A/C/D. C−A and D−A were `−1.17` and `−1.09 cm/s`, with paired seed intervals including zero. Slide displacement also fell in all arms.
- Walking STICK speed and displacement fell for all arms. This is not evidence of selective correction by C/D; the relative changes from A are small.

Results remain available by plan and foot in `prescribed_generation_per_motion.csv`, `prescribed_generation_paired.csv`, `prescribed_generation_summary.csv`, and `prescribed_generation_identity.csv`. Contact plan, state schedule and output hashes are retained in `generation_manifest.json` and `generation_files_manifest.csv`. The available legacy renderer is hard-coded for a two-arm, older file layout and labels; it was not used to produce a misleading BASE/A/C/D animation from incompatible paths.

## Matched 256-motion quality and physical panel

| Weights | Checkpoint | FID | R-Prec top-1 / top-2 / top-3 | Matching distance | CLIP | Diversity |
|---|---|---:|---|---:|---:|---:|
| Raw | BASE | 1.358 | .305 / .449 / .559 | 4.382 | .5243 | 8.900 |
| Raw | A | 1.222 | .328 / .496 / .590 | 4.286 | .5253 | 8.875 |
| Raw | C | 1.165 | .320 / .496 / .602 | 4.240 | .5264 | 8.864 |
| Raw | D | 1.173 | .320 / .496 / .598 | 4.259 | .5247 | 8.837 |
| EMA | A | 1.667 | .313 / .473 / .586 | 4.379 | .5287 | 8.971 |
| EMA | C | 1.667 | .316 / .473 / .586 | 4.379 | .5287 | 8.970 |
| EMA | D | 1.669 | .313 / .473 / .586 | 4.381 | .5286 | 8.972 |

Raw evaluator scores are modestly better than BASE for all three arms: FID is lower by `10.0%` (A), `14.2%` (C) and `13.6%` (D); versus A, C is lower by `4.7%` and D by `4.0%`. Matching distance is lower by `2.2% / 3.2% / 2.9%` versus BASE, while diversity is lower by `0.3% / 0.4% / 0.7%`. Top-1 retrieval changes by `+2.3 / +1.6 / +1.6` percentage points and CLIP changes by `+0.0010 / +0.0021 / +0.0004` (A/C/D). C has the lowest raw FID in this one 256-sample panel, but FID uncertainty/embeddings were not saved for a valid bootstrap, so this small difference is not conclusive. EMA values are reported separately and show higher FID than raw at this short horizon.

Physical measures on the same deployment-prior panel (256 motions, source-clustered paired intervals in `quality_panel_physical_paired.csv`) show mixed, mostly shared shifts. For left/right STICK, grounded support horizontal speed changed from `41.6/29.9 cm/s` to A `25.4/23.2`, C `24.6/23.1`, D `24.3/22.7`; these are conditional on being classified grounded. However, prescribed-STICK grounded fraction fell from `.769/.787` to `.729/.770`, `.721/.765`, `.724/.767`. Lower conditional slipping speed is therefore accompanied by less time grounded, not an unqualified sticking gain. Penetration fractions fell in every arm.

AIR airborne fraction rose from `.165/.153` to A `.266/.231`, C `.268/.234`, D `.263/.233`; AIR pad height also increased on both sides. The paired arm-versus-BASE CIs for AIR horizontal speed include zero on each foot. SLIDE grounded fraction decreased on the left by about 10.5–12.1 percentage points; right-side intervals include zero. SLIDE horizontal support speed changed modestly and with broad intervals. Root travel, root speed and root-relative joint speed shifted only slightly; root-relative joint speed declined around `0.77–0.90 cm/s`, and paired intervals exclude zero. These panel measurements do not show global body slowdown; they do show a state-compliance trade-off. Since these generated motions share one saved sampled state schedule, the panel compares generator motion under matched plans and does not include posterior re-inference.

For a compact all-arm view, equally averaging the two foot means (each row still has paired source-bootstrap evidence in the CSV) gives:

| Metric | BASE | A | C | D | C vs BASE / A | D vs BASE / A |
|---|---:|---:|---:|---:|---:|---:|
| STICK grounded horizontal speed (cm/s) | 35.64 | 23.76 | 23.25 | 22.89 | −34.8% / −2.2% | −35.8% / −3.7% |
| STICK grounded fraction | .778 | .749 | .743 | .746 | −4.5% / −0.8% | −4.2% / −0.5% |
| AIR horizontal support speed (cm/s) | 70.27 | 71.33 | 70.82 | 70.64 | +0.8% / −0.7% | +0.5% / −1.0% |
| AIR airborne fraction | .159 | .248 | .251 | .248 | +57.6% / +1.1% | +55.8% / −0.1% |
| SLIDE horizontal support speed (cm/s) | 51.68 | 53.56 | 51.90 | 51.95 | +0.4% / −3.1% | +0.5% / −3.0% |
| SLIDE grounded fraction | .735 | .661 | .656 | .654 | −10.8% / −0.8% | −11.0% / −1.1% |
| SLIDE support displacement (m) | .0394 | .0434 | .0427 | .0424 | +8.4% / −1.8% | +7.6% / −2.4% |

On the same 256-motion panel, root travel was `2.194 m` at BASE and `2.182 / 2.174 / 2.168 m` for A/C/D (−0.6% / −0.9% / −1.2%). Root speed was `.3599` vs `.3588 / .3575 / .3579 m/s`; root-relative joint speed was `.2390` vs `.2313 / .2315 / .2299 m/s` (−3.2% / −3.1% / −3.8%). The C/D differences from A are small relative to the shared change from BASE.

This view supports a large shared reduction in conditional STICK slip speed, but not a correction-specific improvement in grounded compliance. AIR and SLIDE motion magnitudes remain near BASE; their grounded/airborne classification changes more than their horizontal speed.

## Answers

1. **Did 100 ordinary AdamW updates improve BASE?** Some motion-quality and contact-penetration metrics improved, but AIR-over speed error worsened and planted-state grounding declined on the generated quality panel. There is no uniform improvement.
2. **Did arithmetic averaging outperform A?** C reduced AIR-over error by `0.23 cm/s` versus A with a source-paired interval just below zero; it reduced SLIDE-over error by `1.10 cm/s` with a nonzero interval. These are limited cohort-specific improvements, not an overall selective win; AIR-under error reduction was slightly weaker than A.
3. **Did joint correction outperform A?** D improved SLIDE-over error by `0.79 cm/s` and reduced actual denoising STICK speed more, but did not improve AIR-over error versus A and did not improve prescribed AIR lift or SLIDE compliance consistently.
4. **Did D outperform C?** No general advantage. D's STICK speed was lower, while C was modestly better on the source-balanced AIR-over validation contrast and several generation values; uncertainty and outcomes vary by metric.
5. **Did D improve on BASE?** It lowered actual STICK speed and AIR-under error, but AIR-over error increased. Prescribed AIR lift improved from a low baseline but remained weak and wrong-foot lift also increased.
6. **Did old directional validation gains survive?** Only in part. With deterministic draws and fixed baseline cohorts, AIR-under improvements persist across all arms; AIR-over error is worse for all arms. C/D versus A contrasts are smaller and mixed.
7. **Did gains transfer to generation?** Target AIR airborne fraction rose, but the outcome was not selective enough to establish successful lifting: wrong-foot lift increased and absolute lift rate remained low. C/D did not reliably beat A.
8. **Are planted feet more stationary?** On denoising validation D reduced STICK speed from `7.04` to `6.82 cm/s`; in generated walking, grounded conditional slip speed fell in all arms. But grounded fraction also fell, so contact compliance did not unambiguously improve.
9. **Are AIR feet still moving/lifting?** They remain in motion, and AIR classification increases on the prescribed panel. Absolute target lift success remains low; the matched quality panel shows more airborne AIR frames, with no robust arm separation.
10. **Do SLIDE feet move horizontally and remain grounded?** Horizontal movement remains, but prescribed SLIDE speed drops in all arms and left-foot grounded fraction drops in all arms on the deployment panel. Evidence for preserved sliding is insufficient.
11. **Is there global motion suppression?** Not a broad root-movement collapse: root speed/travel changes are small. There is a mild shared decrease in root-relative joint speed. Evidence is more consistent with small shared motion changes plus state-compliance trade-offs than global suppression.
12. **Did FID or alignment deteriorate?** Raw FID, matching distance and retrieval scores improved modestly across all arms; CLIP changed little. The 256-motion panel is too small and has no saved embedding bootstrap to establish significance. EMA FID was higher than raw.
13. **Does this justify 500 updates?** No. No correction arm has a robust, broad advantage across deterministic validation and prescribed generation. Extending the same comparison would be a new decision and is not recommended based on this evidence alone.

## Reproduction and files

The corrected evaluation command was `python research/five-objective-gradient-correction/run_deterministic_validation.py --arm {BASE,A,C,D} --device cuda:N --panel-file /disk2/janine/mardm_five_objective_continuation/panels.pt`; BASE was evaluated once, and A/C/D read each saved milestone checkpoint without training. `summarize_continuation.py` and `analyze_deterministic_validation.py` build the compact cohort and paired source-bootstrap tables. `summarize_quality_panel_physics.py` reevaluates the already-generated 256-motion arrays with the established corrected physical evaluator.

Main new artifacts are under [`results/deterministic_validation/`](results/deterministic_validation/): fixed/unseen edge rows, source-balanced cohort trajectories, arm contrasts, correction/degradation fractions, prescribed-plan physical metrics, source-paired quality-panel physical metrics, [`checkpoint_manifest.csv`](results/deterministic_validation/checkpoint_manifest.csv), and [`quality_panel_manifest.csv`](results/deterministic_validation/quality_panel_manifest.csv). Large model checkpoints, generated motion arrays and embeddings remain on the research server. No training or inference-time behavior was changed.
