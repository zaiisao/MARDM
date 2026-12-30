# Checkpoint interference trajectory — interim results

## Coverage and checkpoint status

The mature continuation is distinct from the historical-optimizer run used by the earlier update-2,000 population study. Its raw update-0 generator tensors are identical across reconstruction and physics arms, so that initialization was replayed once. All four mixed-timestep batches (three training batches and the independent validation replay; 64 sources each) completed at update 0 and reconstruction-only update 5,000. Physics update 2,000 validation completed; its three training batches are in progress. The physics update-5,000 checkpoint is absent: the recovery log ends at update 4,810 and no `step_5000.pt` is present. The recovery directory’s surviving checkpoint files match the original mature physics checkpoint hashes, and are not a separate later endpoint.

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

At this early/latest comparison, ordinary reconstruction-only training did not show a consistent reduction in interference. The clearest stable-category result is increased harmful reversal among overpredicted SLIDE targets. AIR overpredicted reversals move down numerically, but the paired interval is broad and includes no change. The update-5,000 AIR and SLIDE speed errors also do not uniformly improve. These are frozen C2 gradient diagnostics on model checkpoints that were not trained with C2; they are not observed C2 training updates.

## Existing evaluation context

Saved compatible metrics show reconstruction-only FID 1.252 at update 0 and 2.491 at update 5,000 on the existing 256-motion quality panel. Saved prompt metrics are also included in `existing_training_evaluation_metrics.csv`. SLIDE speed is unavailable in the saved metric definition. These results are separate evaluation panels and do not establish a causal link between FID and the C2 interference measurements.

## Still running

Physics update 2,000 training replicates 0–2 are running; validation replicate 3 is complete. Next I will publish the full update-2,000 physics comparison, then run available intermediate checkpoints (reconstruction 100/500/1,000/2,000 and physics 100/500/1,000) without rerunning update 0 or completed endpoints. The missing physics update-5,000 result will remain explicitly missing; no interrupted training will be resumed.

## Reproduction

From this branch, use the project environment and the checkpoint entries/hashes in the inventory with `run_replay.py --conditions mixed --stronger-c2-only --population-attribution --checkpoint ... --checkpoint-sha256 ...`. The summarizer’s `--partial` option reproduces the currently completed checkpoint set. Full aggregate tables and plots are generated by `summarize_checkpoint_interference.py` after the remaining available replays finish.
