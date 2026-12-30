# Checkpoint interference trajectory — interim results

## Coverage and checkpoint status

The mature continuation is distinct from the historical-optimizer run used by the earlier update-2,000 population study. Its raw update-0 generator tensors are identical across reconstruction and physics arms, so that initialization was replayed once. All four mixed-timestep batches (three training batches and the independent validation replay; 64 sources each) completed at update 0 and reconstruction-only update 5,000. Physics update 2,000 completed on all three training batches and validation. The physics update-5,000 checkpoint is absent: the recovery log ends at update 4,810 and no `step_5000.pt` is present. The recovery directory’s surviving checkpoint files match the original mature physics checkpoint hashes, and are not a separate later endpoint.

All completed replays matched the original four batch/source/caption/length hashes and verified exact model and optimizer restoration. They use raw weights, mixed timesteps, the original C2 implementation and native precision. No optimizer step was taken. See `results/checkpoint_interference_trajectory/checkpoint_inventory.csv`, `input_identity_checks.csv`, and `completion_checks.csv`.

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

## Existing evaluation context

Saved compatible quality-panel metrics show reconstruction-only FID 1.252 at update 0 and 2.491 at update 5,000, while the mature physics update-2,000 panel has FID 1.247 (R-Precision top-1 0.320, matching distance 4.435, CLIP alignment 0.520, diversity 8.517). Saved prompt metrics are also included in `existing_training_evaluation_metrics.csv`. SLIDE speed is unavailable in the saved metric definition. These results are separate evaluation panels and do not establish a causal link between FID and the C2 interference measurements.

## Still running

Physics update 2,000 is complete across all four batches. Physics update-100 is complete on all four batches; physics update-500 replicates 0–2 and update-1,000 replicates 0–1 are complete; reconstruction update-100 replicates 0–1 are complete. Other intermediate batches are running in detached tmux sessions. Next I will finish the remaining intermediate checkpoints without rerunning update 0 or completed endpoints. The missing physics update-5,000 result will remain explicitly missing; no interrupted training will be resumed.

## Reproduction

From this branch, use the project environment and the checkpoint entries/hashes in the inventory with `run_replay.py --conditions mixed --stronger-c2-only --population-attribution --checkpoint ... --checkpoint-sha256 ...`. The summarizer’s `--partial` option reproduces the currently completed checkpoint set. Full aggregate tables and plots are generated by `summarize_checkpoint_interference.py` after the remaining available replays finish.
