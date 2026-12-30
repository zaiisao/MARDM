# Four-arm frozen AdamW replay for C2 aggregation

## Direct answers

At the native 1× C2 scale, balancing and PCGrad changed the actual predicted-clean velocity errors by only a few thousandths of a cm/s; they did not materially fix the interference. At 64×, all three alternatives reduced the average worsening of already-fast AIR and SLIDE relative to native C2, while retaining some correction of slow examples. They did not make the fast groups improve on average relative to the frozen checkpoint. Balanced+PCGrad (D) gave the strongest training-batch fast-error result, but lost more of the slow-AIR gain; the independent validation replay did not confirm a consistent D advantage. PCGrad changed the raw direction more than balancing, but its results were sensitive to projection order and did not establish a robust actual-motion win.

**Recommendation: none is sufficiently supported for a continuation yet.** D at 64× is the most promising single training-batch result for the fast-error problem, but it is a high-precision, one-step result with trade-offs and mixed validation evidence. This diagnostic does not establish sustained-training behavior.

| Question | Measured answer |
|---|---|
| Did balanced aggregation improve actual correction? | At 64× it improved mean fast-AIR error change by 0.117 cm/s and fast-SLIDE by 0.030 cm/s versus A, with source-paired 95% CIs [0.098, 0.136] and [0.022, 0.038]. It also reduced slow-AIR error improvement by 0.141 cm/s [−0.164, −0.120]. At 1× the effects were negligible. |
| Did PCGrad improve actual correction? | At 64× it improved fast-AIR by 0.124 cm/s [0.095, 0.159] and fast-SLIDE by 0.038 cm/s [0.024, 0.054] versus A; slow-AIR improvement fell by 0.044 cm/s [−0.075, −0.012]. These effects were not a reliable native-scale gain. |
| Did balanced+PCGrad improve actual correction? | At 64× it improved fast-AIR by 0.183 cm/s [0.146, 0.225] and fast-SLIDE by 0.047 cm/s [0.033, 0.064] versus A. Slow-AIR improvement fell by 0.117 cm/s [−0.151, −0.084]. |
| Were fast feet slowed without sacrificing slow feet? | Not without trade-off. Slow examples still improved relative to the frozen checkpoint, but their gains were smaller than A at 64× for all alternatives (especially AIR). Fast examples still worsened on average relative to the frozen checkpoint. |
| Was STICK preserved? | The scalar STICK objective decreased for all arms. Global STICK speed changes were tiny (about 0.01–0.014 cm/s at 64×); no clear deterioration was observed. |
| More jitter or broad motion change? | All one-step global changes were small. At 64× all arms slightly increased root travel, whole-body speed and jitter; B and D were smaller than A in the pooled training means. |
| Effective at native precision and after AdamW? | Not materially at 1×. The 64× effects survived the actual clipped AdamW replay, but remain small and directionally mixed. |
| Advance a method? | No unconditional advance. D/64× merits consideration only as a candidate if the team later chooses a tightly matched continuation; this replay alone is insufficient justification. |

## Protocol and provenance

This was a frozen, disposable one-step replay. It used three 64-source training batches and one separate 64-source validation batch, each with the original four mixed-timestep diffusion replicas. No training or persistent optimizer update occurred. Every candidate restored the same raw model and historical AdamW state, applied global clipping once, performed one disposable AdamW step, reevaluated the same draw, and restored the state. All four completion records report exact model and optimizer restoration.

Checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`; SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`. Device: NVIDIA RTX A6000; project environment `/disk4/anaconda3/envs/MARDM/bin/python`. The original C2, physical objective, c_PIDM, masks, sampled states, reference motion, noise, timesteps, model, frozen AE, optimizer state and reductions were reused.

The arms are A native, B historical R2 balanced, C native PCGrad, D balanced PCGrad. Each ran at C2 precision 1×, 4×, 16× and 64×. `base_only` is the matched no-C2 control. “Training” and “validation” below refer to separate same-batch disposable replays; validation is not a training-derived update evaluated out of sample.

The population coverage and R2 check reproduce the prior analysis: source-foot-family eligible targets were 464 for pooled training and 139 for validation. R2 changed the sign of the full raw objective on **0/464 training** and **0/139 validation** targets at native C2 scale. Block coverage was:

| Split / batch | Sources | AIR blocks | SLIDE blocks | Singleton blocks | Eligible source-foot-family targets | Excluded |
|---|---:|---:|---:|---:|---:|---:|
| Train 0 | 64 | 2,052 | 748 | 604 | 153 | 103 |
| Train 1 | 64 | 1,984 | 1,280 | 848 | 155 | 101 |
| Train 2 | 64 | 1,832 | 932 | 652 | 156 | 100 |
| Train pooled | 192 | 5,868 | 2,960 | 2,104 | 464 | 304 |
| Validation 3 | 64 | 1,700 | 1,028 | 752 | 139 | 117 |

The existing R2 weights were retained: AIR-under 0.873867, AIR-over 1.215361, SLIDE-under 1.035321, SLIDE-over 0.914139, and each near-stationary group 0.970963. The primary weights use counts pooled over the training split and separately over validation, matching the earlier R2 definition. Per-batch weights are in the supporting output.

## Gradient conflict and raw directions

The four group Gram matrices and cosines are saved in `results/four_arm_gradient_replay/group_conflicts.csv`. Mean cosine across four batches shows real conflicts, strongest between AIR under- and over-prediction. It is not a universal four-way conflict: several pairs are aligned, and PCGrad only operates between the four broad groups.

| Group pair | Mean cosine | Batches with negative dot (of 4) |
|---|---:|---:|
| AIR under / AIR over | −0.481 | 4 |
| AIR under / SLIDE under | +0.043 | 0 |
| AIR under / SLIDE over | −0.070 | 4 |
| AIR over / SLIDE under | −0.039 | 4 |
| AIR over / SLIDE over | +0.081 | 0 |
| SLIDE under / SLIDE over | −0.036 | 3 |

PCGrad performed 6–9 projections per batch (12 possible). It did not remove gradient mass overall: the resulting auxiliary norm was 1.136–1.435× the native auxiliary norm for C, and 1.158–1.428× for D, because projection removed cancellation. At 64×, mean actual gradient preclip norms across the training batches were 34,149 (A), 34,143 (B), 34,896 (C), and 34,855 (D). Clipping factors were around 2.9e−5 to 3.0e−5. Thus the final update is strongly controlled by the global clipping and historical AdamW state.

At native scale, the offline full-objective sign check found no R2 flips, independently reproduced here. Aux-only group directions do shift: for example, the training AIR-over aux-correct fraction changes from 28.4% (A) to 56.8% (B), 59.1% (C) and 69.3% (D), while AIR-under shifts from 93.5% (A) to 84.3%, 72.6% and 65.7%. That trade-off is largely hidden in the full objective at 1×. At 64×, full-objective correct-direction fractions (A/B/C/D) were AIR-under 61.3/40.9/45.7/39.1%, AIR-over 60.2/73.9/75.0/78.4%, SLIDE-under 46.2/42.4/46.2/45.5%, and SLIDE-over 59.6/67.7/63.1/64.6%. These are source-foot directional projections, not block-level outcomes or AdamW outcomes.

PCGrad order sensitivity was appreciable in the eight-seed raw-direction diagnostic at 64×. For C, full-direction correct fractions ranged AIR-under 18.5–73.5%, AIR-over 53.3–96.3%, SLIDE-under 45.0–57.7%, and SLIDE-over 56.4–82.9%. D ranged 16.9–67.6%, 60.0–96.3%, 45.0–53.1%, and 59.0–80.5%. Actual AdamW replays use one predeclared deterministic order per batch; these ranges are not multiple optimizer replays.

## Actual predicted-clean movement after AdamW

The following is the mean source-balanced improvement in absolute speed error relative to the original frozen checkpoint, in cm/s. Positive means the update moved closer to the recorded speed; negative means farther away. The source is the bootstrap unit, with 4,000 source-clustered resamples. “Improved source” is the proportion of source means with positive improvement, not a frame fraction. Training uses 127 AIR-under, 123 AIR-over and 112 each SLIDE category sources.

| Category | Arm | 1× mean [95% CI]; source improved | 64× mean [95% CI]; source improved |
|---|---|---|---|
| AIR under | A | +0.095 [0.074, 0.116]; 85.8% | +0.639 [0.508, 0.804]; 99.2% |
|  | B | +0.091 [0.071, 0.112]; 86.6% | +0.497 [0.384, 0.641]; 98.4% |
|  | C | +0.093 [0.072, 0.115]; 85.0% | +0.595 [0.450, 0.781]; 95.3% |
|  | D | +0.092 [0.072, 0.114]; 84.3% | +0.522 [0.386, 0.698]; 91.3% |
| AIR over | A | −0.059 [−0.080, −0.039]; 22.0% | −0.301 [−0.369, −0.238]; 9.8% |
|  | B | −0.057 [−0.078, −0.037]; 22.0% | −0.184 [−0.242, −0.131]; 20.3% |
|  | C | −0.059 [−0.079, −0.038]; 25.2% | −0.177 [−0.253, −0.104]; 27.6% |
|  | D | −0.056 [−0.077, −0.035]; 26.0% | −0.118 [−0.192, −0.047]; 37.4% |
| SLIDE under | A | +0.015 [+0.001, +0.029]; 54.5% | +0.081 [+0.053, +0.112]; 68.8% |
|  | B | +0.014 [−0.001, +0.029]; 53.6% | +0.071 [+0.046, +0.098]; 68.8% |
|  | C | +0.014 [+0.000, +0.029]; 56.2% | +0.080 [+0.049, +0.114]; 69.6% |
|  | D | +0.013 [−0.000, +0.026]; 56.2% | +0.072 [+0.043, +0.106]; 66.1% |
| SLIDE over | A | −0.015 [−0.032, +0.001]; 40.2% | −0.060 [−0.098, −0.022]; 33.9% |
|  | B | −0.012 [−0.029, +0.004]; 41.1% | −0.030 [−0.064, +0.004]; 42.0% |
|  | C | −0.015 [−0.032, +0.001]; 42.0% | −0.022 [−0.066, +0.022]; 42.0% |
|  | D | −0.012 [−0.029, +0.004]; 44.6% | −0.013 [−0.055, +0.030]; 46.4% |

At 64×, paired differences in improvement versus A were B/C/D respectively: AIR-under −0.141 [−0.164, −0.120] / −0.044 [−0.075, −0.012] / −0.117 [−0.151, −0.084]; AIR-over +0.117 [+0.098, +0.136] / +0.124 [+0.095, +0.159] / +0.183 [+0.146, +0.225]; SLIDE-under −0.011 [−0.017, −0.004] / −0.002 [−0.010, +0.008] / −0.009 [−0.018, −0.001]; SLIDE-over +0.030 [+0.022, +0.038] / +0.038 [+0.024, +0.054] / +0.047 [+0.033, +0.064] cm/s. The alternatives therefore improve already-fast outcomes relative to A, but do so partly by giving up slow-AIR improvement. SLIDE-over paired CIs include zero relative to the frozen checkpoint for B/C/D at 64×; the favorable paired difference vs A should not be mistaken for mean absolute correction.

At 4× and 16×, the pattern is intermediate and is retained in `source_balanced_speed_summary.csv`; it is not a clean monotone win. At 1×, candidate-minus-A paired effects are near zero. Precision is the strongest determinant of magnitude.

The separate validation replay at 64× is mixed. AIR-under mean improvement was A +0.392, B +0.295, C +0.487, D +0.455 cm/s (all 92.5% of 40 source means improved). AIR-over was A −0.219 (2.9% improved), B −0.139 (14.3%), C −0.241 (5.7%), D −0.205 (8.6%). SLIDE-under was +0.053, +0.045, +0.067, +0.064 (77.1%, 77.1%, 77.1%, 74.3%). SLIDE-over was −0.031, −0.002, −0.047, −0.042 (38.9%, 41.7%, 36.1%, 33.3%). Validation therefore does not identify a consistent winner, and its source counts are smaller.

## AdamW and collateral movement

At 1×, mean training update norms were 0.067712 (A), 0.067708 (B), 0.067713 (C), 0.067711 (D); update cosine versus A was effectively 1. At 64×, norms were 0.072215, 0.071391, 0.073355, 0.072894; cosine versus base-only was 0.9346, 0.9451, 0.9159, 0.9216. Relative update-vector difference versus base-only was 0.3865, 0.3502, 0.4426, 0.4250. Candidate changes survive AdamW, but do not correspond to a simple scalar rescaling.

At 64×, actual scalar reconstruction changes (A/B/C/D) were −145.18/−146.42/−142.59/−143.40, and STICK loss changes were −0.00452/−0.01870/−0.01363/−0.02081. All improved these scalar objectives on average. The pooled training global motion deltas were small: root travel +0.63/+0.44/+0.50/+0.40 cm per motion; whole-body speed +0.093/+0.066/+0.075/+0.062 cm/s; jitter +0.000222/+0.000173/+0.000210/+0.000184 m/s² (A/B/C/D). Mean STICK speed changes were about +0.014/+0.010/+0.013/+0.011 cm/s. Minimum whole-foot AIR clearance changes were +0.0092/+0.0054/+0.0081/+0.0063 cm. These are tiny one-step changes, not evidence of meaningful AIR clearance restoration. Full metric breakdowns, per batch, are in `adamw_updates_summary.csv`.

## PCGrad and aggregation interpretation

PCGrad addresses negative alignment between broad group gradients, and these groups do conflict. But the target-level failure also includes interference within each group and between individual target observables. The actual movement gains at 64× were modest and order-sensitive; PCGrad alone slightly retained more slow-AIR correction than B/D while also improving fast-AIR relative to A, but not consistently on validation. The four-group PCGrad result cannot isolate or fix within-group conflicts by construction.

R2 balancing did not flip any full-objective raw target directions at native precision. This independently confirms the prior result that a split-level reweighting alone barely changes which target directions the complete native objective requests. At high precision it changes the balance and actual movement responses, but does not eliminate fast-group error or avoid a slow-AIR trade-off. No inference here establishes that a different loss-reduction rule would fix sustained training.

## Reproduction, artifacts, and limitations

Run the replay from the project environment, one replicate per GPU (the original inputs and server output path are required):

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --four-arm-c2 --stronger-c2-only --conditions mixed --replicate 0 --split train \
  --device cuda:0 --out /disk2/janine/mardm_frozen_velocity_counterbalance/four_arm_gradient_replay
```

Use replicate 1/2 with `--split train` and replicate 3 with `--split val`; assign free devices as available. The compact summaries are generated with:

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/summarize_four_arm_replay.py \
  --server-dir /disk2/janine/mardm_frozen_velocity_counterbalance/four_arm_gradient_replay
```

The original 1× A and 64× A replay reproduced canonical displacement norms to within 1.6e−6 relative across batches; decoded metric differences against the earlier replay were at most 6.8e−4 in the stored metric units. This is a small residual numerical/path discrepancy, but it does not change the broad findings. Every latest replay reports unchanged model digest and optimizer state after restoration.

Supporting outputs are in `results/four_arm_gradient_replay/`, including per-source paired outcomes, group Gram matrices, projection alignments, order sensitivity, batch coverage, R2 verification, norms and updates. The large per-block CSVs remain on the server at `/disk2/janine/mardm_frozen_velocity_counterbalance/four_arm_gradient_replay/four_arm_motion_blocks_{0,1,2,3}.csv`; they are intentionally not committed. SHA-256: rep0 `5f53a2d42bc83b93353774a0c80d841ae9388999008c4bb87e268502e978513a`, rep1 `391ae8e4017bf66b25194cdb1293f9e327f018faaca5beefb0abcacc024cf995`, rep2 `11ed0ef443ffc43ef3ae5baa42ad66422a7ead01c5a69561501bc2474d6096c3`, rep3 `4640357b6e5fd332428b237d4cfd0db8d1c723af21d0cf79a866511156228cd8`.

Uncertainty intervals resample source motions within the observed replay sets. There are three training batches and one validation batch, not independent training seeds. The diagnostic measures frozen-checkpoint single steps only. It does not establish long-run generation quality or justify a production change.
