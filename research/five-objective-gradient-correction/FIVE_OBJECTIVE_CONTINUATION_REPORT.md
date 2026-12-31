# Five-objective gradient correction: 100-update continuation

> **Validation correction (2026-12-31):** The fixed/unseen denoising-validation values and conclusions below were produced without applying each saved panel's `forward_seed` inside `eval_panel()`. They are **superseded** by the deterministic rerun and paired source-clustered results in [`DETERMINISTIC_GENERATION_EVALUATION_REPORT.md`](DETERMINISTIC_GENERATION_EVALUATION_REPORT.md). Training results, prescribed-contact generation results, and the matched quality-panel evaluator outputs were not invalidated by this RNG issue. See the new report for the reproducibility test and corrected interpretation.

## Verdict

Repeated five-objective correction did **not** establish a generalizable advantage over ordinary AdamW in 100 updates. On the matched fixed validation panel, arithmetic correction (C) and joint correction (D) stayed very close to ordinary AdamW (A); paired source-bootstrap intervals for the four baseline-defined AIR/SLIDE speed-error cohorts overlap zero. The five validation objectives did not all improve. Prescribed-contact generation showed a modest increase in target-foot AIR classification for all three arms, but also more opposite-foot lift, and the corrected arms did not outperform A consistently. The synthetic five-update result therefore did not carry over as a reliable PhysMARD-specific benefit in this 100-update test.

The experiment supports shared changes during continued training, but does not support attributing a reliable incremental gain to either correction rule. It does not establish that the approach could never help at longer horizons. These are single trajectories per arm and one fixed plus one preselected unseen evaluation panel.

## Design and integrity

All arms started independently from raw checkpoint `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` (update 2000, epoch 6, offset 5440). The common initial raw model digest was `d24bdc5494009b243f9f9cf6fcc6ab0c1031cc78f43fc0c3f2289906b51bca31`. Arms A, C and D each completed 100 consecutive updates with the saved AdamW moments and native objective, `c_PIDM=0.0003890523122530724`, and C2 precision 1x. The selected output parameters were only `DiffMLPs.net.final_layer.linear.weight` and `.bias` (918,016 parameters). C and D replaced that layer's AdamW step with a direction at the current step's native selected-layer displacement radius; optimizer moments continued to track the native gradient. No correction fallback occurred in any arm.

For all 100 updates the three arms had matching hashes for sources, batches, sampled states, geometry, timesteps and forward RNG before/after. Update 1 passed the published frozen-replay gate. Final selected-layer displacement-radius relative errors were 0 (A), `2.88e-8` (C) and `2.91e-8` (D). Final checkpoint SHA-256 and server paths are in [`continuation_checkpoint_manifest.json`](results/continuation/continuation_checkpoint_manifest.json). Training ran on three NVIDIA RTX A6000 GPUs; A/C/D elapsed times were 596/608/608 seconds.

An earlier pilot was found to add rather than replace the selected-layer displacement. Its C/D outputs are explicitly excluded and preserved on the server under `/disk2/janine/mardm_five_objective_continuation/pilot_invalid_additive_selected_update/`. The results below use the corrected run only.

The primary fixed validation panel is the exact shared 64-motion frozen replay. A separate 64-motion unseen panel was preselected with seed 20261231, disjoint from the fixed panel. Evaluation used common baseline-defined speed-error categories, so corrected edges remain in their original cohorts. Uncertainty is source-clustered; replicas, feet and edges are not treated as independent sources.

## Fixed validation: baseline-defined cohorts

Entries are source-balanced changes in mean absolute horizontal speed error from update 2000 to 2100, in cm/s; negative is improvement. Brackets are 95% source-cluster bootstrap intervals. Initial edge-weighted cohort error is listed in the second column.

| Cohort | Initial error | A ordinary | C arithmetic | D joint |
|---|---:|---:|---:|---:|
| STICK speed | 7.04 | +0.70 [−0.08, +1.54] | +0.63 [−0.14, +1.41] | +0.39 [−0.39, +1.19] |
| AIR initially over-speed | 17.33 | +5.40 [−0.21, +12.22] | +5.42 [−0.32, +12.12] | +5.26 [−0.59, +11.84] |
| AIR initially under-speed | 33.23 | −0.99 [−10.89, +10.20] | −1.08 [−10.62, +9.91] | −0.75 [−10.67, +9.70] |
| SLIDE initially over-speed | 21.57 | −1.78 [−7.31, +4.98] | −1.97 [−7.30, +4.76] | −1.83 [−7.35, +4.65] |
| SLIDE initially under-speed | 15.08 | −2.52 [−5.17, +0.18] | −2.47 [−5.13, +0.34] | −2.55 [−5.26, +0.04] |

C−A / D−A paired differences were small. For AIR over-speed: `+0.02 [−0.09,+0.13]` / `−0.14 [−0.37,+0.06]` cm/s; AIR under-speed: `−0.09 [−0.50,+0.21]` / `+0.24 [−0.08,+0.74]`; SLIDE over-speed: `−0.19 [−0.49,+0.08]` / `−0.05 [−0.24,+0.15]`; SLIDE under-speed: `+0.04 [−0.23,+0.40]` / `−0.04 [−0.20,+0.11]`. None resolves an incremental correction-arm benefit. All three arms worsened the fixed AIR-over cohort mean, with broad intervals; all three showed small, uncertain reductions for the SLIDE cohorts. STICK speed rose slightly in all arms.

The unseen panel shows the same broad shared pattern rather than separation by correction rule. At +100, AIR-under error fell by about 12.2–12.3 cm/s and SLIDE-over error by 8.5–9.0 cm/s in all arms; AIR-over changes were near zero with wide intervals. But initially within-tolerance edges worsened substantially on that panel: AIR error rose about 13 cm/s and SLIDE error about 6–7 cm/s. This is evidence of both movement changes and collateral error, not a uniformly selective correction. Full per-source trajectories and paired intervals are in [`validation_five_objectives_fixed_cohort.csv`](results/continuation/validation_five_objectives_fixed_cohort.csv), [`validation_five_objectives_per_source.csv`](results/continuation/validation_five_objectives_per_source.csv), and [`validation_arm_contrasts.csv`](results/continuation/validation_arm_contrasts.csv).

![Fixed-cohort validation trajectory](results/continuation/validation_five_objectives_trajectory.png)

## Training-draw and gradient diagnostics

At update +100, the fresh training draw's pre-update fixed masks gave these objective changes (STICK, AIR-over, AIR-under, SLIDE-over, SLIDE-under; raw objective units):

| Arm | Change vector |
|---|---|
| A | `(+5.77e-5, +9.64e-4, −1.991e-3, +3.57e-4, −8.83e-5)` |
| C | `(+3.55e-5, −4.30e-4, −2.857e-3, −5.223e-3, −4.017e-3)` |
| D | `(−4.127e-4, +4.58e-4, −2.519e-3, −4.50e-5, −5.711e-4)` |

C reduced all five values on that one training draw, but this did not translate into a five-objective validation improvement. These are new-draw, per-step checks, not a fixed training validation set. All scheduled gradient norms, cosine matrices, Gram condition/effective rank, selected-layer radius and fallback records are preserved in [`training_gradient_diagnostics.csv`](results/continuation/training_gradient_diagnostics.csv), [`training_gradient_cosines.csv`](results/continuation/training_gradient_cosines.csv), and [`training_five_objectives_by_milestone.csv`](results/continuation/training_five_objectives_by_milestone.csv).

## Motion and prescribed-contact generation

On fixed denoising validation, the aggregate motion measures changed only modestly and similarly across arms. From update 2000 to 2100, root travel per motion changed +1.11 cm (A), +0.07 cm (C), +0.82 cm (D); whole-body speed changed +0.23, +0.12, +0.18 cm/s; jitter changed +0.00233, +0.00233, +0.00195 m/s². AIR horizontal speed fell about 1.6–1.9 cm/s in all arms. These metrics do not show a broad, correction-specific motion shift.

The raw prescribed-contact panel reused all 16 original plans and eight matched seeds: 128 outputs per arm and 128 exact update-2000 baseline outputs (512 NPZ files total). Plan-state identities matched with zero mismatches; inference was CFG 1, 18 MAR iterations, 50 DDPM steps, temperature 1, with prescribed states passed directly.

During LIFT-family target AIR intervals, target-foot airborne fractions increased from 2.2% pooled at update 2000 to about 13.4% (A), 12.8% (C), and 10.6% (D), paired across the eight seeds. The foot-specific changes were uneven: left 1.25% to 18.44%/15.63%/15.00% (A/C/D); right 3.13% to 8.44%/10.00%/6.25%. The corrected arms did not beat A reliably; D was lower than A on the left by 3.44 percentage points (paired CI −8.13 to 0.00) and on the right by 2.19 points (−6.88 to +0.63). Meanwhile, the prescribed opposite STICK foot exceeded the ground-tolerance threshold more often: pooled about 2.3% at initialization versus 7.0%/7.4%/6.6% for A/C/D. Thus the increase in target lift classification co-occurred with more wrong-foot clearance events.

Prescribed SLIDE target horizontal speed fell from about 38.4 cm/s at initialization to 30.8/29.7/29.7 cm/s for A/C/D. C−A was −1.17 cm/s and D−A −1.09 cm/s, with paired seed intervals including zero. Slide net displacement also fell in every arm. These data do not demonstrate that the correction arms preserve desirable sliding better than ordinary continuation. Walking STICK speed and displacement fell for all three arms, with small C/D differences versus A. Full per-motion, per-foot physical and posterior readouts, paired seed intervals, and identity records are in the `prescribed_generation_*.csv` files under `results/continuation/`.

## Motion quality panel

The existing 256-motion length-stratified raw panel was evaluated with seed 58021 and the same CFG/MAR/DDPM settings. No bootstrap uncertainty is available for these panel-wide evaluator metrics.

| Weights | Arm | FID | R-Prec top-1 / top-2 / top-3 | Matching distance | CLIP | Diversity |
|---|---|---:|---|---:|---:|---:|
| Raw | Init | 1.358 | .305 / .449 / .559 | 4.382 | .5243 | 8.900 |
| Raw | A | 1.222 | .328 / .496 / .590 | 4.286 | .5253 | 8.875 |
| Raw | C | 1.165 | .320 / .496 / .602 | 4.240 | .5264 | 8.864 |
| Raw | D | 1.173 | .320 / .496 / .598 | 4.259 | .5247 | 8.837 |
| EMA | A | 1.667 | .313 / .473 / .586 | 4.379 | .5287 | 8.971 |
| EMA | C | 1.667 | .316 / .473 / .586 | 4.379 | .5287 | 8.970 |
| EMA | D | 1.669 | .313 / .473 / .586 | 4.381 | .5286 | 8.972 |

Raw quality metrics improved versus the shared initial panel for all three arms, with C/D close to A and slightly lower diversity. EMA results were similar to one another and had higher FID than raw at this short horizon. The panel does not establish a causal quality advantage for C or D.

## Answers

1. **Does repeated correction improve all five validation objectives?** No. The fixed-cohort AIR-over error increased in all arms, STICK speed increased slightly, and uncertainty for several other cohorts is wide. The dynamic masks can make training-draw averages look better, so fixed baseline cohorts are the primary comparison.
2. **Does it outperform ordinary AdamW or arithmetic averaging?** No resolved broad advantage. C and D paired source-level contrasts versus A are small and intervals cross zero for all four AIR/SLIDE error groups.
3. **Do gains accumulate, plateau or reverse?** The validation curves show a common trajectory with no stable separation; group-specific changes vary over time. No monotonic correction-arm gain is established.
4. **Do initially fast feet slow while initially slow feet speed up?** Not consistently. AIR overspeed error worsens on the fixed panel; AIR underspeed and both SLIDE strata trend better but with intervals that include no change. Near-correct unseen edges worsen.
5. **Is STICK preserved without suppressing movement?** The denoising STICK speed rises slightly in all arms. Prescribed walking STICK speed and SLIDE speed fall for all arms; there is no clear C/D advantage over A.
6. **Do effects transfer to an unseen panel?** Shared AIR-under and SLIDE-over error reductions are present, but the correction-specific contrasts remain small; within-tolerance edges worsen. The unseen panel is a single fixed 64-source cohort.
7. **Do effects appear in actual generation?** Target AIR classification rises for all arms, but remains low in absolute terms and is accompanied by more opposite-foot lift. C/D do not outperform A consistently; generated SLIDE speed decreases for all arms.
8. **Is quality degraded?** Raw FID/retrieval/matching improve across all arms on this panel, not selectively for C/D. Diversity declines slightly. EMA FID is higher at this short continuation. No uncertainty across training seeds is available.
9. **Did the synthetic result carry over?** Not as a reliable generalizable five-objective improvement. C's update-100 training draw improved all five fixed-mask objectives, but the validation panel did not; finite generated behavior was mixed and largely shared with A.
10. **Does evidence support going beyond 100 updates?** This experiment alone does not justify an extension: no correction arm showed a consistent held-out advantage over ordinary continuation, and generation did not verify selective movement improvement. Longer-horizon behavior remains untested, not disproven.

## Reproduction and artifacts

The three corrected 100-update commands and exact panel/checkpoint configuration are documented in `run_continuation.py`, `panel_manifest.json`, `matched_training_stream.csv`, and `continuation_checkpoint_manifest.json`. Large raw/EMA checkpoints and generated arrays remain on the server under `/disk2/janine/mardm_five_objective_continuation/`; compact tables and panel summaries are committed under `results/continuation/`. The prescribed generation file hashes are in `generation_files_manifest.csv`.

Relative to starting commit `06474621d34597b56929eda264f7c9599eaafe8d`, six research-only Python files add 849 lines: `run_continuation.py` +529, `summarize_continuation.py` +142, `summarize_prescribed_generation.py` +68, `generate_continuation_contact_panel.py` +41, `write_common_baseline_cohorts.py` +31, and `prepare_continuation_panels.py` +38; there are no deletions in these Python files. The complete branch diff is 39 files, +131,872 lines, mostly compact per-motion and per-source CSV evidence. No production model, likelihood, trainer, inference path or previous branch was modified. The original corrected training run remains exactly 100 updates per arm; no training continued beyond update 2100.

Example exact launch commands (one process per GPU; outputs stayed outside Git):

```bash
python research/five-objective-gradient-correction/run_continuation.py \
  --arm A --device cuda:0 \
  --out /disk2/janine/mardm_five_objective_continuation/A \
  --panel-file /disk2/janine/mardm_five_objective_continuation/panels.pt
python research/five-objective-gradient-correction/run_continuation.py \
  --arm C --device cuda:1 \
  --out /disk2/janine/mardm_five_objective_continuation/C \
  --panel-file /disk2/janine/mardm_five_objective_continuation/panels.pt
python research/five-objective-gradient-correction/run_continuation.py \
  --arm D --device cuda:2 \
  --out /disk2/janine/mardm_five_objective_continuation/D \
  --panel-file /disk2/janine/mardm_five_objective_continuation/panels.pt
```
