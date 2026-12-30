# Population-level C2 gradient interference trace

## Direct answer

Motion 9581 is an instance of a repeated mechanism in these four frozen mixed-timestep batches. For already-overpredicted source/foot targets, the C2 gradient from the target's **entire own source** usually still points toward slower motion; adding C2 gradients from the other sources often changes that direction to acceleration. Across training AIR and SLIDE targets, this occurred for 87 of 155 targets whose own-source C2 direction was correct (56.1%). The fraction was 33/51 for AIR and 54/104 for SLIDE. It appeared in each of the three training batches and in the separate validation batch.

This is a cross-source reversal in raw parameter-gradient projection, before clipping or AdamW. The population pass does not separately isolate a single target block, opposite foot, or other diffusion replica. Consequently, “own source correct” is a deliberately broader condition than “the target block is correct”: it includes every C2 block from that source, both feet, and all four diffusion replicas. The exact isolated-block proof remains the motion-9581 singleton result in [REVERSAL_TRACE.md](REVERSAL_TRACE.md).

At native C2 precision, the interference exists in C2's own gradient, but the directional derivative of the complete B+C2 objective generally retains B's direction on the fast targets: 93.2% for AIR and 73.8% for SLIDE. At 64x precision those fractions fall to 62.7% and 62.3%. In the existing disposable AdamW motion replay, among strictly selected already-fast targets for which every applicable overpredicted block individually requested deceleration, C2 at 1x nevertheless moved faster than B in 46/64 AIR sources and 58/98 SLIDE sources. At 64x it did so in 57/64 and 65/98. Speed error versus B improved in only 18/64 AIR and 40/98 SLIDE sources at 1x, and 7/64 and 32/98 at 64x. Thus this is not only a strong-precision phenomenon, although B offsets much of the raw C2 direction at 1x.

## Provenance and method

- Checkpoint SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`.
- Four batches are the exact prior three training batches (replicates 0–2, 64 motions each) and separate validation batch (replicate 3, 64 motions). Source IDs and batch hashes match the original replay exactly. There are 192 distinct source IDs across the training draws and 64 in validation.
- The replay used the original mixed timestep draws, masks, sampled contact paths, noise, model, frozen AE, normalization, geometry, observation scales and native C2 code. Each completion record confirms the expected checkpoint hash and unchanged model and optimizer state. It ran on four NVIDIA RTX A6000 GPUs, one replay per GPU. No optimizer step was taken.
- The target observable is the mean scalar horizontal support speed for one source, one foot and one family (AIR states 0; SLIDE states 2, 4, 6), aggregated across its persistent eligible edges and the original four diffusion replicas. The category is fixed before the hypothetical optimizer update: reference speed below 0.02 m/s is near-stationary; otherwise the target is underpredicted or overpredicted by mean speed.
- `D = -dot(grad(target speed), grad(component))`; `Q = sign(reference speed - predicted speed) * D`. Positive Q points toward the recorded mean speed. These are first-order parameter-space projections, not speed changes in cm/s. C2 uses its native per-block losses summed and divided by the original repeated-batch denominator (4 replicas × 64 sources = 256). No per-block, per-foot, per-source, or state-family averaging is introduced in the training loss.
- The exact attribution is `own-source C2` and `other-source C2 = full C2 − own-source C2`. The latter subtraction preserves the native loss denominator and gives an exact additive identity. We do not reconstruct or renormalize source gradients.

The checkpoint and source manifests, completion digests, four per-target CSVs and derived tables are under `results/population_reversal_trace/`. Full server outputs remain at `/disk2/janine/mardm_frozen_velocity_counterbalance/population_reversal_trace/milestone3_foot/`. The reproduction commands are:

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --replicate 0 --split train --conditions mixed --stronger-c2-only \
  --population-attribution --device cuda:0 \
  --out /disk2/janine/mardm_frozen_velocity_counterbalance/population_reversal_trace/milestone3_foot
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/summarize_population_reversal.py \
  --population-server /disk2/janine/mardm_frozen_velocity_counterbalance/population_reversal_trace/milestone3_foot
```

The first command is repeated for replicates 1 and 2 on `cuda:1` and `cuda:2`, and replicate 3 with `--split val` on `cuda:3`.

## Table 1 — Population coverage

Target records count source × foot × family combinations with at least one eligible block. Excluded targets are the possible foot slots in that split with no block in that family. Blocks and edges come from the original C2 block partition (up to eight persistent exact-state edges).

| Split | Batches | Motion draws | Family | Target records | Excluded foot slots | Blocks | Singleton blocks | Edges |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 0–2 | 192 | AIR | 256 | 128 | 5,868 | 484 | 32,976 |
| Train | 0–2 | 192 | SLIDE | 208 | 176 | 2,960 | 1,620 | 5,996 |
| Validation | 3 | 64 | AIR | 73 | 55 | 1,700 | 164 | 9,488 |
| Validation | 3 | 64 | SLIDE | 66 | 62 | 1,028 | 588 | 2,016 |

The training batch-by-batch and left/right counts are in `coverage_by_batch.csv`. Singleton blocks split by pre-update block speed category are: train AIR 319 under / 161 over / 4 near-stationary; train SLIDE 716 under / 904 over / 0 near-stationary; validation AIR 92 / 68 / 4; validation SLIDE 290 / 290 / 8. These are block counts, not independent statistical replicates.

## Table 2 — Directional reversal prevalence

Percentages are source-balanced within the frozen source-foot target records. “Own source” includes both feet and all replicas of that source. The reversal column is the fraction of all overpredicted target records that were correct under own-source C2 but wrong under full-batch C2.

| Split | Family | Foot | Over targets | Own-source correct | Full C2 correct | Own-correct → full-wrong |
|---|---|---:|---:|---:|---:|---:|
| Train | AIR | Left | 33 | 87.9% | 33.3% | 60.6% (42.4–75.8) |
| Train | AIR | Right | 26 | 84.6% | 38.5% | 50.0% (30.8–69.2) |
| Train | SLIDE | Left | 65 | 76.9% | 38.5% | 46.2% (33.8–58.5) |
| Train | SLIDE | Right | 65 | 83.1% | 50.8% | 36.9% (26.2–49.2) |
| Validation | AIR | Left | 11 | 54.5% | 36.4% | 18.2% |
| Validation | AIR | Right | 7 | 85.7% | 14.3% | 71.4% |
| Validation | SLIDE | Left | 16 | 81.2% | 62.5% | 25.0% |
| Validation | SLIDE | Right | 19 | 68.4% | 52.6% | 21.1% |

Across training batches, 51/59 fast AIR targets and 104/130 fast SLIDE targets have a correct own-source projection. Adding the other-source contribution reverses 33 and 54 of those, respectively, while rescuing 3 AIR and 8 SLIDE targets that were wrong at own-source level. The intervals in parentheses are 95% source-cluster bootstrap intervals conditional on these batches. Own-source and full-batch direction fractions by batch are in `causal_summary.csv`; all three training batches show overprediction reversals in AIR and SLIDE.

For underpredicted training targets, full C2 points toward the reference for AIR left 96.8%, AIR right 94.2%, SLIDE left 72.7%, and SLIDE right 73.3%. Therefore cross-source aggregation is not a universal reversal: it generally preserves or rescues AIR underprediction, while its effect on SLIDE underprediction is less consistent.

The source-balanced mean Q projections for overpredicted training targets show the source split directly:

| Family | Own-source Q | Other-source Q | Full C2 Q |
|---|---:|---:|---:|
| AIR | +13.57 | −14.98 | −1.42 |
| SLIDE | +1.19 | −9.43 | −8.24 |

The units are gradient-projection units, so these values quantify directional contributions and must not be read as m/s.

## Table 3 — Where the direction changes

| Stage or question | Measured result |
|---|---|
| Isolated one-edge C2 instruction | For a nonzero singleton velocity, C2 is a direct speed-magnitude Gaussian and points toward reference speed. Motion 9581 verifies its autograd and finite-difference derivative. Population-wide isolated-block parameter projections were not computed. |
| Own-source aggregation | For fast AIR/SLIDE targets, own-source C2 is correct for 155/189 targets (82.0%). It is wrong for 34/189. Because own-source includes other blocks, feet and replicas, those 34 cannot be called isolated target-block likelihood failures. |
| Add other source motions | 87/155 own-source-correct targets become wrong; 11 own-source-wrong targets are rescued. This is the first population stage directly demonstrated to cause reversals. |
| Original B direction on fast targets | Correct for 93.2% of AIR and 73.8% of SLIDE targets. |
| B + C2 at 1x | Correct for 93.2% AIR and 73.8% SLIDE: the sign fractions match B, although finite AdamW motion can still differ. |
| B + C2 at 64x | Correct for 62.7% AIR and 62.3% SLIDE. Strong C2 reduces B's deceleration direction on already-fast targets. |
| B + C2 for underpredicted targets | At 1x, the complete direction is correct for 7.1% AIR and 39.7% SLIDE; at 64x it is correct for 64.0% and 50.0%. The stronger term counters B's movement suppression on slow targets but also worsens some fast targets. |
| Clipping, AdamW, finite-step reversal prevalence | Not newly attributed across the population. Saved B/C2 finite AdamW outcomes are reported in Table 5. The motion-9581 trace separately shows a raw batch-gradient reversal before clipping and AdamW. |

This is asymmetric. The full C2 gradient tends to provide the intended acceleration on underpredicted AIR, while underpredicted AIR blocks exert the largest incorrect contribution on already-fast AIR and SLIDE targets. The mechanism is present in the native mixed-timestep population; at 1x the original B gradient often masks its sign at the total-objective level, while the finite update can still move faster than B.

## Table 4 — Which C2 groups project onto target speed

Mean Q contribution from each all-batch C2 block category, pooled over training source-foot targets. Positive moves the target toward its recorded speed; negative moves it away. These category gradients partition full C2 up to floating-point/reduction-order residuals (maximum absolute projection residual 0.125; maximum full projection magnitude exceeds 2,100 in the same table).

| Target family/category | Under AIR | Over AIR | Near AIR | Under SLIDE | Over SLIDE |
|---|---:|---:|---:|---:|---:|
| AIR underpredicted | +161.20 | −65.65 | −0.18 | +1.85 | −8.27 |
| AIR overpredicted | −69.31 | +49.67 | +15.31 | −1.63 | +4.55 |
| SLIDE underpredicted | +14.85 | −6.25 | −0.59 | +6.77 | −5.45 |
| SLIDE overpredicted | −32.93 | +16.71 | −1.63 | −19.45 | +29.07 |

Training contributor block counts are AIR under 3,260 (17,355 edges), over 2,344 (13,685 edges), near-stationary 264 (1,936 edges); SLIDE under 1,388 (3,086 edges), over 1,572 (2,910 edges). Thus underpredicted AIR has more blocks than overpredicted AIR and its mean projection is also large. The saved aggregation does not separate per-block gradient norms, effective timestep precision, speed-error magnitude, or alignment, so those possible reasons for the contribution magnitude cannot be independently identified here.

By trainable parameter group, full C2's mean Q on fast AIR targets is MAR transformer −3.96, contact projection −0.38, other DiffMLP +8.41, remaining parameters −5.48. On fast SLIDE it is −2.61, −0.18, −2.75, and −2.70. These projections identify which groups align with the target speed gradient; they do not show exclusive motion control by a group. Source-level group details are in `population_attribution_*.csv`.

## Table 5 — Existing finite AdamW outcomes for strictly eligible fast targets

“Accelerated vs B” is the count whose C2 one-step predicted speed is greater than B. Positive speed-error improvement means C2 reduced error relative to B; negative means it increased error. The eligibility subset requires every selected overpredicted block in that source/family to individually request deceleration under C2 and the directional/movement block counts to match.

| Split | Family | Precision | Eligible sources | Mean speed change vs B (cm/s) | Accelerated vs B | Speed error improved vs B | Mean error improvement (cm/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | AIR | 1x | 64 | +0.0105 | 46 (71.9%) | 18 (28.1%) | −0.0105 |
| Train | AIR | 4x | 64 | +0.0247 | 54 (84.4%) | 10 (15.6%) | −0.0247 |
| Train | AIR | 16x | 64 | +0.0769 | 58 (90.6%) | 6 (9.4%) | −0.0769 |
| Train | AIR | 64x | 64 | +0.2511 | 57 (89.1%) | 7 (10.9%) | −0.2511 |
| Train | SLIDE | 1x | 98 | +0.0010 | 58 (59.2%) | 40 (40.8%) | −0.0011 |
| Train | SLIDE | 4x | 98 | +0.0049 | 59 (60.2%) | 39 (39.8%) | −0.0049 |
| Train | SLIDE | 16x | 98 | +0.0149 | 60 (61.2%) | 38 (38.8%) | −0.0147 |
| Train | SLIDE | 64x | 98 | +0.0481 | 65 (66.3%) | 32 (32.7%) | −0.0486 |
| Validation | AIR | 1x | 25 | +0.00013 | 13 (52.0%) | 12 (48.0%) | −0.00013 |
| Validation | AIR | 4x | 25 | +0.0082 | 19 (76.0%) | 6 (24.0%) | −0.0082 |
| Validation | AIR | 16x | 25 | +0.0308 | 22 (88.0%) | 3 (12.0%) | −0.0308 |
| Validation | AIR | 64x | 25 | +0.1174 | 21 (84.0%) | 4 (16.0%) | −0.1174 |
| Validation | SLIDE | 1x | 29 | +0.0012 | 17 (58.6%) | 12 (41.4%) | −0.0012 |
| Validation | SLIDE | 4x | 29 | +0.0045 | 18 (62.1%) | 11 (37.9%) | −0.0045 |
| Validation | SLIDE | 16x | 29 | +0.0069 | 20 (69.0%) | 9 (31.0%) | −0.0069 |
| Validation | SLIDE | 64x | 29 | +0.0225 | 17 (58.6%) | 12 (41.4%) | −0.0221 |

These are matched one-step outcomes, not independent training-seed replications. The direction percentages and mean source-level error changes are in `eligibility_and_outcomes.csv`.

## Table 6 — Offline reduction counterfactuals

Correct direction is measured on source-foot targets using the same native C2 gradient projections. The reweightings are algebraic attribution controls only, with a common positive scale; they are not trained configurations.

| Reduction | AIR slow correct | AIR fast correct | SLIDE slow correct | SLIDE fast correct |
|---|---:|---:|---:|---:|
| R0 native | 95.4% | 35.6% | 73.1% | 44.6% |
| R2 equal under/over weight within each family | 85.3% | 62.7% | 67.9% | 50.8% |
| R3 equal AIR/SLIDE contribution mass | 95.4% | 39.0% | 71.8% | 57.7% |
| R4 same-source C2 only | 82.7% | 86.4% | 76.9% | 80.0% |

R2 improves the direction on fast targets but reduces it on slow targets. R3 has a smaller AIR effect and improves the SLIDE fast direction, with a modest slow-SLIDE reduction. R4 removes cross-source contributions and substantially improves fast-target directions, but it also changes underpredicted-target directions. These results make aggregation a reasonable priority for subsequent experiments, not an established training fix. R1 equal-source reweighting needs saved per-source gradient vectors and was not computed. R5 same-replica and R6 isolated-target-block parameter projections were also not computed. The algebraic results and source-bootstrap intervals are in `reduction_summary.csv`.

## Table 7 — Singleton blocks

| Split | Family | Underpredicted | Overpredicted | Near-stationary | Total singleton blocks |
|---|---|---:|---:|---:|---:|
| Train | AIR | 319 | 161 | 4 | 484 |
| Train | SLIDE | 716 | 904 | 0 | 1,620 |
| Validation | AIR | 92 | 68 | 4 | 164 |
| Validation | SLIDE | 290 | 290 | 8 | 588 |

For a one-edge block, the C2 features reduce to the direct speed magnitude `||v||`; the centered variation coordinate is structurally zero. The isolated loss is `(||v|| − ||v*||)^2 / (2 tau_eff²)` plus fixed normalization and native batch scaling. For positive predicted and reference speeds its scalar-speed gradient necessarily points toward the reference speed. The server artifacts do not include a separate parameter VJP for every singleton target, so the population singleton-specific own-source-to-full reversal rate is not available. Do not infer that rate from the source-foot aggregate rows, which mix singleton and multi-edge blocks.

## Reduction and statistical details

Across edges, C2 evaluates its two movement features per block (one active coordinate for a singleton); it does not average block likelihoods. Block NLLs are summed. Feet, sources, contact families and diffusion replicas are likewise summed in the numerator, then divided by the native repeated batch dimension of 256. A common positive rescaling cannot change a direction; R2 and R3 change relative group weights, which is why they can.

The confidence intervals in the CSVs bootstrap source IDs, keeping their sampled source-foot targets together. The three training batches have no duplicate source IDs across them. These intervals describe source variation conditional on these four replay batches; they do not quantify training-seed variation. The validation replay is a separate frozen batch, not a training-update transfer evaluation. Reversals across the three training batches are consistent, but target counts and composition differ by batch.

## Answers and scope

1. **Representative or unusual?** The same cross-source sign reversal occurs in each training batch and the validation batch, so motion 9581 is not an isolated example. Its exact magnitude and specific edge remain a single-motion case.
2. **How often?** Among fast training source-foot targets whose own-source C2 projection is correct, other sources reverse 87/155 (56.1%): 33/51 AIR and 54/104 SLIDE.
3. **Contribution split?** The own-source versus other-source split is exact. Other-source Q averages −14.98 on fast AIR and −9.43 on fast SLIDE, against own-source +13.57 and +1.19. Opposite foot versus other replicas versus same-foot intervals are pooled inside own-source and remain unresolved.
4. **Symmetric?** No. Underpredicted AIR blocks strongly support slow AIR targets (+161.2 mean Q) but exert the largest wrong-way contribution on fast AIR (−69.3) and SLIDE (−32.9) targets. Overpredicted AIR blocks exert correct deceleration pressure on fast targets (+49.7 AIR, +16.7 SLIDE).
5. **Native mixed-timestep?** Yes. C2's own gradient is already wrong on many fast targets at 1x, and the existing 1x finite update moves faster than B in the strictly eligible subset. The complete B+C2 first-order sign usually stays B-like at 1x.
6. **Native versus stronger precision?** Both. At 1x B offsets much of C2's incorrect fast-target contribution; by 64x the complete B+C2 correct-direction fraction on fast targets is lower. The finite outcome worsening fraction generally increases with precision in training AIR and mildly in SLIDE.
7. **Local likelihood itself wrong?** The one-edge local C2 direction is mathematically correct except norm degeneracies. The population parameter analysis does not isolate each target block, so the local-mismatch frequency for multi-edge blocks is not identified. The own-source aggregate is wrong on 34/189 fast source-foot targets, but that is not proof of an individual block defect.
8. **Singletons?** Many are present (2,856 total). Their direct isolated speed instruction is unambiguous; a separate singleton-target parameter projection was not computed, so singleton reversal prevalence remains unknown.
9. **Does B offset or amplify?** B points correctly on most fast targets and masks much of the C2 reversal at 1x. At 64x the combined direction is less often correct. Component-wise reconstruction/height/pitch/penetration attribution was not repeated population-wide.
10. **Clipping, AdamW, finite steps?** The first demonstrated cause on motion 9581 is raw C2 batch aggregation before those operations. Population finite outcomes are consistent with a practical consequence, but their optimizer stages were not separately attributed; do not claim a population rate for optimizer-induced reversals.
11. **Do simple reductions help?** Equalizing under/over family mass improves fast-target direction and harms some slow-target direction; equal AIR/SLIDE mass modestly improves SLIDE fast-target direction. Same-source-only is markedly different, supporting further aggregation study but not selecting a final reduction.
12. **Prioritize aggregation?** Yes, for the next controlled diagnostic. The observed own-source to other-source reversals are frequent and appear in all sampled batches. This does not justify implementing aggregation changes or asserting they solve the broader training failures.
13. **What generalizes?** These results apply to the 256 source draws, their native mixed-timestep batches and frozen update-2,000 checkpoint. They do not establish sustained-training behavior, generation quality, or prevalence outside these batches.

## Reproduction and limitations

No training, persistent parameter updates, optimizer changes, production likelihood changes or checkpoint modifications were made. The exact source-level attribution CSVs and derived summaries are committed. Detailed server outputs (including completion digests and source manifests) are retained under `/disk2/janine/mardm_frozen_velocity_counterbalance/population_reversal_trace/milestone3_foot/`.

The population pass establishes own-source versus other-source attribution and contributor-family projections, but not the complete requested A–E decomposition, original B component attribution, or optimizer-stage frequency. We report those as unavailable rather than infer them from aggregate movement outcomes. Exact source/batch counts and finite outcomes are retained for further offline analysis.
