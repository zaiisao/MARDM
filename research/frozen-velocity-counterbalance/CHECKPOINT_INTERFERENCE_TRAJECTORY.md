# Checkpoint interference trajectory — completed available checkpoints

## Coverage and checkpoint status

The mature continuation is distinct from the historical-optimizer run used by the earlier update-2,000 population study. Its raw update-0 generator tensors are identical across reconstruction and physics arms, so that initialization was replayed once. All four mixed-timestep batches (three training batches and the independent validation replay; 64 sources each) completed at update 0 and reconstruction-only update 5,000. Physics update 2,000 completed on all three training batches and validation. The physics update-5,000 checkpoint is absent: the recovery log ends at update 4,810 and no `step_5000.pt` is present. The recovery directory’s surviving checkpoint files match the original mature physics checkpoint hashes, and are not a separate later endpoint.

All completed replays matched the original four batch/source/caption/length hashes and verified exact model and optimizer restoration. They use raw weights, mixed timesteps, the original C2 implementation and native precision. No optimizer step was taken. The latest completed set includes shared update 0, reconstruction update 5,000, and physics updates 100, 500, 1,000 and 2,000, each on all three training batches plus validation. See `results/checkpoint_interference_trajectory/checkpoint_inventory.csv`, `input_identity_checks.csv`, and `completion_checks.csv`.

## Earliest-to-latest comparison currently available: reconstruction-only, update 0 to 5,000

Rates below are pooled across the three training batches. Targets are source-foot-state-family observations; categories are fixed separately at each checkpoint. “Own correct” means the source’s own C2 projection requests movement toward the recorded speed. “Full correct” uses the complete batch C2 gradient. Harmful reversal is `P(full wrong | own correct)`. Since target composition changes over training, these checkpoint-native rates are descriptive; the stable-category paired analysis below is the longitudinal control.

| Family / category | Update | Targets | Own correct | Full correct | Harmful reversals | Mean speed error |
|---|---:|---:|---:|---:|---:|---:|
| AIR, underpredicted | 0 | 191 | 181/191 (94.8%) | 189/191 (99.0%) | 2/181 (1.1%) | 16.86 cm/s |
| AIR, underpredicted | 5,000 | 198 | 194/198 (98.0%) | 195/198 (98.5%) | 2/194 (1.0%) | 21.38 cm/s |
| AIR, overpredicted | 0 | 65 | 48/65 (73.8%) | 11/65 (16.9%) | 39/48 (81.3%) | 5.29 cm/s |
| AIR, overpredicted | 5,000 | 58 | 35/58 (60.3%) | 12/58 (20.7%) | 24/35 (68.6%) | 6.26 cm/s |
| SLIDE, underpredicted | 0 | 74 | 52/74 (70.3%) | 63/74 (85.1%) | 6/52 (11.5%) | 6.38 cm/s |
| SLIDE, underpredicted | 5,000 | 61 | 49/61 (80.3%) | 52/61 (85.2%) | 6/49 (12.2%) | 6.34 cm/s |
| SLIDE, overpredicted | 0 | 134 | 102/134 (76.1%) | 43/134 (32.1%) | 63/102 (61.8%) | 9.33 cm/s |
| SLIDE, overpredicted | 5,000 | 147 | 107/147 (72.8%) | 25/147 (17.0%) | 84/107 (78.5%) | 11.42 cm/s |

### Stable-category matched targets (training batches)

Matching source, foot, family, and retaining only targets with the same under/over category at both checkpoints avoids interpreting changing category composition as reduced interference.

| Family / category | Matched targets | Harmful reversal at 0 | At 5,000 | Paired change (95% source bootstrap CI) | Speed-error change |
|---|---:|---:|---:|---:|---:|
| AIR, underpredicted | 176 | 1.0% | 1.5% | +0.5 pp (−2.4, +3.4) | +4.77 cm/s (+2.10, +7.68) |
| AIR, overpredicted | 43 | 53.4% | 46.6% | −6.9 pp (−27.6, +13.8) | +1.03 cm/s (−0.74, +3.24) |
| SLIDE, underpredicted | 51 | 7.8% | 8.9% | +1.1 pp (−10.0, +12.2) | −0.65 cm/s (−2.14, +0.92) |
| SLIDE, overpredicted | 124 | 44.6% | 56.0% | +11.4 pp (+1.6, +21.7) | +2.55 cm/s (+1.34, +3.76) |

At this early/latest reconstruction-only comparison, interference does not uniformly decrease: stable-category overpredicted SLIDE targets show a significant increase in harmful reversal, while AIR overpredicted targets have a broad interval crossing zero. These are frozen C2 gradient diagnostics on checkpoints that were not trained with C2; they are not observed C2 training updates.

## Mature physics arm at update 2,000 (newly completed)

This is the mature continuation’s own physics update-2,000 checkpoint (SHA-256 `e840c620…c8927fa8`), not the separate historical-optimizer checkpoint used by the earlier population study. It uses the same four mixed-timestep batches and passed exact model/optimizer restoration checks. The update-0 initialization is shared; the longitudinal rows below match source, foot, state family and stable under/over category between update 0 and physics update 2,000.

| Split | Family / category | Targets | Own correct | Full C2 correct | Harmful reversal | Mean speed error |
|---|---|---:|---:|---:|---:|---:|
| Train | AIR, underpredicted | 107 | 83/107 (77.6%) | 47/107 (43.9%) | 39/83 (47.0%) | 17.74 cm/s |
| Train | AIR, overpredicted | 149 | 142/149 (95.3%) | 145/149 (97.3%) | 2/142 (1.4%) | 12.64 cm/s |
| Train | SLIDE, underpredicted | 47 | 29/47 (61.7%) | 19/47 (40.4%) | 18/29 (62.1%) | 4.82 cm/s |
| Train | SLIDE, overpredicted | 161 | 141/161 (87.6%) | 133/161 (82.6%) | 19/141 (13.5%) | 15.07 cm/s |
| Validation | AIR, underpredicted | 35 | 28/35 (80.0%) | 18/35 (51.4%) | 10/28 (35.7%) | 18.90 cm/s |
| Validation | AIR, overpredicted | 38 | 38/38 (100%) | 37/38 (97.4%) | 1/38 (2.6%) | 10.33 cm/s |
| Validation | SLIDE, underpredicted | 20 | 11/20 (55.0%) | 10/20 (50.0%) | 4/11 (36.4%) | 4.75 cm/s |
| Validation | SLIDE, overpredicted | 46 | 41/46 (89.1%) | 36/46 (78.3%) | 8/41 (19.5%) | 10.71 cm/s |

Among training targets that retained the same error direction from update 0 to 2,000, AIR overpredicted harmful reversal fell from 59.1% to 3.4% (63 paired targets; paired change −55.7 percentage points, 95% source-bootstrap CI −70.5 to −38.6). For SLIDE overpredicted targets it fell from 46.8% to 10.0% (129 targets; −36.8 pp, CI −47.4 to −26.3). The paired full-direction correctness rose from 13.6% to 95.5% for AIR and 32.6% to 83.2% for SLIDE. This indicates markedly less cross-source reversal for these stable overpredicted subsets at the physics checkpoint.

For stable underpredicted targets, the pattern went the other way: AIR harmful reversal rose from 2.2% to 34.6% (105 targets; +32.4 pp, CI +21.3 to +43.4), and SLIDE rose from 7.7% to 34.6% (42 targets; +26.9 pp, CI +7.7 to +46.2). Mean absolute speed error nevertheless fell by 6.62 cm/s for stable AIR-underpredicted targets (CI −10.18 to −3.58) and by 2.63 cm/s for stable SLIDE-underpredicted targets (CI −3.90 to −1.37). For stable overpredicted targets, error increased by 10.22 cm/s in AIR (CI +7.53 to +13.36) and 7.16 cm/s in SLIDE (CI +5.18 to +9.30), despite the full C2 gradient more often pointing toward the reference at update 2,000.

Thus, the checkpoint’s C2 gradient alignment and the checkpoint’s prediction error are not interchangeable outcomes. The update-2,000 gradient points correctly more often for already-fast feet, while their measured errors grew over this interval. For slow feet, the gradient reversals become more frequent even as their average speed errors shrink. This diagnostic measures susceptibility of each frozen checkpoint to the C2 gradient; it does not show that the checkpoint moved along that gradient.

## Physics update 100

The physics update-100 replay is now complete on all four batches. The checkpoint-native counts already show strong state/category dependence: among training targets, full-batch C2 is correct for 12/63 overpredicted AIR targets (harmful reversal 40/49 own-correct), 189/193 underpredicted AIR targets (4/184 harmful), 45/131 overpredicted SLIDE targets (58/97 harmful), and 61/77 underpredicted SLIDE targets (10/60 harmful). Validation shows the same broad contrast: full direction correct for 3/15 overpredicted AIR (8/11 harmful), 57/58 underpredicted AIR (1/54 harmful), 15/34 overpredicted SLIDE (12/26 harmful), and 22/32 underpredicted SLIDE (7/26 harmful). These are frozen gradient instructions, not generated-motion updates.

For stable-category training targets matched from update 0 to physics update 100, harmful reversal changed by +1.4 percentage points for AIR-underpredicted (n=189; 95% CI 0.0 to +3.6), +3.5 pp for AIR-overpredicted (n=61; −5.8 to +12.8), +5.6 pp for SLIDE-underpredicted (n=73; −1.6 to +13.5), and −2.0 pp for SLIDE-overpredicted (n=130; −7.7 to +3.6). The corresponding absolute speed-error changes were +0.64 cm/s for AIR-underpredicted (CI +0.30 to +0.97), −0.09 cm/s for AIR-overpredicted (−0.49 to +0.29), +0.36 cm/s for SLIDE-underpredicted (+0.13 to +0.62), and −0.38 cm/s for SLIDE-overpredicted (−0.60 to −0.15). At update 100, therefore, the matched changes are small and mixed; the much larger category shifts observed by update 2,000 do not appear at this early point.

## Newly completed physics updates 500 and 1,000

Both checkpoints are now complete on all four matched replay batches. The following checkpoint-native training rows use all three 64-source training batches; errors are mean absolute speed error. Harmful reversal is conditional on the own-source direction being correct.

| Update | Family / category | Targets | Own correct | Full correct | Harmful reversal | Mean speed error |
|---:|---|---:|---:|---:|---:|---:|
| 500 | AIR under | 192 | 150/192 (78.1%) | 164/192 (85.4%) | 11/150 (7.3%) | 15.66 cm/s |
| 500 | AIR over | 64 | 59/64 (92.2%) | 39/64 (60.9%) | 22/59 (37.3%) | 6.11 cm/s |
| 500 | SLIDE under | 75 | 60/75 (80.0%) | 47/75 (62.7%) | 17/60 (28.3%) | 6.23 cm/s |
| 500 | SLIDE over | 133 | 109/133 (82.0%) | 75/133 (56.4%) | 41/109 (37.6%) | 10.43 cm/s |
| 1,000 | AIR under | 192 | 176/192 (91.7%) | 185/192 (96.4%) | 7/176 (4.0%) | 15.92 cm/s |
| 1,000 | AIR over | 64 | 54/64 (84.4%) | 18/64 (28.1%) | 38/54 (70.4%) | 6.40 cm/s |
| 1,000 | SLIDE under | 69 | 56/69 (81.2%) | 55/69 (79.7%) | 10/56 (17.9%) | 5.78 cm/s |
| 1,000 | SLIDE over | 139 | 108/139 (77.7%) | 50/139 (36.0%) | 68/108 (63.0%) | 11.51 cm/s |

These are not a monotone trajectory: from 500 to 1,000, full-batch direction worsens sharply for overpredicted AIR and SLIDE, while underpredicted AIR improves and underpredicted SLIDE improves modestly. In source-foot targets whose error category stayed stable from update 0, the paired change in harmful AIR-over reversal was −24.4 percentage points at update 500 (n=58; source-bootstrap 95% CI −40.2 to −7.3), then +1.3 pp at update 1,000 (n=55; −15.4 to +16.7), relative to update 0. For SLIDE-over, the change was −16.8 pp at update 500 (n=125; −27.9 to −5.8) and +3.6 pp at update 1,000 (n=126; −6.3 to +12.5). Stable underpredicted targets show increased harmful reversal at 500: AIR +5.6 pp (n=185; +2.3 to +9.7), SLIDE +12.3 pp (n=66; +1.8 to +23.7). At 1,000 those changes are AIR +3.7 pp (n=182; +0.9 to +7.5) and SLIDE +6.7 pp (n=61; −1.9 to +17.3). The trajectory therefore depends on state and error direction, and does not support a general claim that maturation steadily removes interference.

## Newly completed reconstruction-only update 500

Reconstruction-only update 500 is now complete across the same four batches. Training checkpoint-native measurements are:

| Family / category | Targets | Own correct | Full correct | Harmful reversal | Mean speed error |
|---|---:|---:|---:|---:|---:|
| AIR under | 177 | 143/177 | 137/177 | 23/143 (16.1%) | 14.95 cm/s |
| AIR over | 79 | 71/79 | 53/79 | 23/71 (32.4%) | 5.48 cm/s |
| SLIDE under | 74 | 61/74 | 45/74 | 20/61 (32.8%) | 5.88 cm/s |
| SLIDE over | 134 | 112/134 | 84/134 | 34/112 (30.4%) | 11.16 cm/s |

Among source-foot targets that retained their category from update 0 to 500, harmful reversal changed by +12.0 pp for AIR-under (n=172; paired source-bootstrap 95% CI +6.7 to +17.8), −23.3 pp for AIR-over (n=60; −40.7 to −5.8), +14.9 pp for SLIDE-under (n=66; +4.4 to +26.3), and −21.4 pp for SLIDE-over (n=126; −32.3 to −10.4). This again shows opposite longitudinal movement for under- and overpredicted subsets, not a uniform reduction.

## Newly completed reconstruction-only update 1,000

The four update-1,000 replays have now completed and passed identity/restoration checks. Training checkpoint-native results are:

| Family / category | Targets | Own correct | Full correct | Harmful reversal | Mean speed error |
|---|---:|---:|---:|---:|---:|
| AIR under | 181 | 167/181 | 174/181 | 7/167 (4.2%) | 14.56 cm/s |
| AIR over | 75 | 59/75 | 23/75 | 38/59 (64.4%) | 6.25 cm/s |
| SLIDE under | 65 | 51/65 | 51/65 | 9/51 (17.6%) | 5.47 cm/s |
| SLIDE over | 143 | 109/143 | 58/143 | 62/109 (56.9%) | 12.44 cm/s |

For stable-category source-foot targets matched from update 0, harmful reversal changed at update 1,000 by +3.8 pp for AIR-under (n=173; paired source-bootstrap 95% CI +1.0 to +7.6), −4.9 pp for AIR-over (n=57; −22.0 to +11.0), +5.8 pp for SLIDE-under (n=59; −3.8 to +15.4), and 0.0 pp for SLIDE-over (n=128; −9.2 to +9.2). These changes remain state- and direction-dependent.

## Matched update-2,000 comparison: reconstruction-only versus physics

Reconstruction-only update 2,000 is now complete on the same four mixed-timestep batches as mature physics update 2,000. Training split rows below are checkpoint-native and use harmful reversals conditional on own-source C2 being correct. These are two distinct training arms from the same update-0 initialization.

| Arm | Family / category | Targets | Own correct | Full correct | Harmful reversal | Mean speed error |
|---|---|---:|---:|---:|---:|---:|
| Reconstruction | AIR under | 177 | 133/177 | 158/177 | 4/133 (3.0%) | 16.96 cm/s |
| Reconstruction | AIR over | 79 | 65/79 | 30/79 | 40/65 (61.5%) | 7.04 cm/s |
| Reconstruction | SLIDE under | 50 | 40/50 | 40/50 | 6/40 (15.0%) | 5.71 cm/s |
| Reconstruction | SLIDE over | 158 | 126/158 | 78/158 | 57/126 (45.2%) | 13.47 cm/s |
| Physics | AIR under | 107 | 83/107 | 47/107 | 39/83 (47.0%) | 17.74 cm/s |
| Physics | AIR over | 149 | 142/149 | 145/149 | 2/142 (1.4%) | 12.64 cm/s |
| Physics | SLIDE under | 47 | 29/47 | 19/47 | 18/29 (62.1%) | 4.82 cm/s |
| Physics | SLIDE over | 161 | 141/161 | 133/161 | 19/141 (13.5%) | 15.07 cm/s |

Validation checkpoint-native counts follow the same broad directional split: AIR-over harmful reversal is 11/22 (50.0%) for reconstruction and 1/38 (2.6%) for physics; SLIDE-over is 12/29 (41.4%) versus 8/41 (19.5%). Underpredicted AIR is 3/35 (8.6%) versus 10/28 (35.7%), and underpredicted SLIDE is 4/17 (23.5%) versus 4/11 (36.4%). The target counts differ by checkpoint because classification is checkpoint-native.

For update 0→2,000 source-foot targets that retain their under/over category, reconstruction-only harmful reversal changes are AIR-under +2.0 pp (n=166; paired source-bootstrap 95% CI 0.0 to +4.5), AIR-over −16.2 pp (n=54; −32.4 to −1.4), SLIDE-under +2.3 pp (n=47; −9.3 to +14.0), and SLIDE-over −10.2 pp (n=131; −21.4 to +1.0). As with the physics arm, these directional changes cannot be read as actual movement caused by C2: neither arm was trained with C2. The lower physics overprediction reversal rate coexists with larger mean overprediction errors at update 2,000, while physics underpredicted targets show smaller speed errors but more gradient reversals.

## Existing evaluation context

Saved compatible quality-panel metrics show reconstruction-only FID 1.252 at update 0 and 2.491 at update 5,000, while the mature physics update-2,000 panel has FID 1.247 (R-Precision top-1 0.320, matching distance 4.435, CLIP alignment 0.520, diversity 8.517). Saved prompt metrics are also included in `existing_training_evaluation_metrics.csv`. SLIDE speed is unavailable in the saved metric definition. These results are separate evaluation panels and do not establish a causal link between FID and the C2 interference measurements.

## Overall findings

### Coverage and provenance

The available reconstruction-only checkpoints are updates 0, 100, 500, 1,000, 2,000 and 5,000. The available mature physics checkpoints are updates 0, 100, 500, 1,000 and 2,000. The physics update-5,000 checkpoint was not found; the recovery log reaches update 4,810 without a saved update-5,000 file. The physics trajectory therefore stops at 2,000. The reconstruction and physics arms are separate runs after their shared update-0 initialization; their checkpoints are not concatenated into one training path.

All 40 completed checkpoint/batch replays matched the original source IDs, crops, captions, lengths and batch hashes. All 40 reported unchanged model and optimizer digests after replay. The diagnostic used raw generator weights, fixed native mixed-timestep draws, the original C2 likelihood and reduction; no optimizer update was made.

### Answers

1. **Does ordinary training reduce cross-example interference?** Not consistently. Reconstruction-only training has no uniform improvement across state and speed-error direction. In stable-category source-foot matches from update 0 to 5,000, harmful reversal changed by −6.9 pp for AIR-over (n=43; 95% CI −27.6 to +13.8), +11.4 pp for SLIDE-over (n=124; +1.6 to +21.2), +0.5 pp for AIR-under (n=176; −2.4 to +3.4), and +1.1 pp for SLIDE-under (n=51; −10.0 to +12.2). The update-5000 native SLIDE-over reversal rate is 84/107 (78.5%).

2. **Does reconstruction-only training reduce it?** No general reduction is supported. Some checkpoints, including update 500, lower the overprediction reversal rates, while underprediction reversal increases; the effect reverses again by later checkpoints, especially for SLIDE-over at update 5,000.

3. **Does physics-supervised training reduce it more than reconstruction-only?** It changes the pattern by error direction, rather than reducing it uniformly. At update 2,000, physics has lower harmful reversal than reconstruction at the same update for AIR-over (1.4% vs 61.5%) and SLIDE-over (13.5% vs 45.2%), but higher rates for AIR-under (47.0% vs 3.0%) and SLIDE-under (62.1% vs 15.0%). This is a frozen gradient-susceptibility contrast, not evidence that either model trained with C2.

4. **Does substantial interference remain at update 5,000?** Yes for reconstruction-only: 68.6% of own-correct AIR-over targets and 78.5% of own-correct SLIDE-over targets are reversed by the full-batch gradient. The physics update-5,000 value is unavailable.

5. **Does beneficial interference compensate for harmful interference?** Sometimes, and asymmetrically. At physics update 2,000, AIR-over and SLIDE-over full-batch directions are correct for 97.3% and 82.6% of targets, respectively; beneficial corrections among own-wrong targets partly explain this alongside their low harmful reversal rates. For underpredicted targets, beneficial corrections are smaller than harmful reversals: AIR has 3/24 beneficial versus 39/83 harmful, and SLIDE has 8/18 versus 18/29. Reconstruction-only update 2,000 likewise shows much more beneficial correction for AIR-under (29/44 own-wrong) than AIR-over (5/14), but AIR-over still has 40/65 harmful reversals.

6. **Can prediction error improve while interference remains high?** Yes, in some strata, and the reverse also occurs. In the physics arm from update 0 to 2,000, stable underpredicted AIR and SLIDE mean absolute speed error fell by 6.62 and 2.63 cm/s while harmful reversals rose by 32.4 and 26.9 pp. Stable overpredicted AIR and SLIDE errors rose by 10.22 and 7.16 cm/s even as harmful reversal fell by 55.7 and 36.8 pp. Gradient alignment is therefore not a proxy for motion accuracy.

7. **Does this support the idea that training was simply stopped too early?** No. Maturation changes C2 susceptibility, but the changes are non-monotonic and leave strong reversal at reconstruction update 5,000. Most importantly, none of these checkpoints was trained with C2, so this retrospective experiment cannot predict the effect of sustained C2 training.

8. **Is there enough evidence to justify ordinary sustained C2 training from this diagnostic?** No, not on its own. It establishes that susceptibility changes with checkpoint and that physics training strongly shifts over- versus underprediction behavior. It does not establish how C2 gradients behave after training with C2 or whether sustained C2 improves generated motion. No continuation was launched.

The existing compatible quality panel is included in `existing_training_evaluation_metrics.csv`. FID varies non-monotonically during reconstruction-only training (1.252 at update 0, 1.145 at 1,000, 1.230 at 2,000, 2.491 at 5,000); mature physics FID is 1.247 at update 2,000. These are saved evaluation results, not newly run sweeps, and do not causally explain the C2 gradient measurements.


## Reproduction

From this branch, use the project environment and the checkpoint entries/hashes in the inventory with `run_replay.py --conditions mixed --stronger-c2-only --population-attribution --checkpoint ... --checkpoint-sha256 ...`. The summarizer’s `--partial` option reproduces the currently completed checkpoint set. Full aggregate tables and plots are generated by `summarize_checkpoint_interference.py` after the remaining available replays finish.
