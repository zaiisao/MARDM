# Direct causal intervention on gradient interference

## Decision

**The projection produced a small, measurable one-step trade-off, not a sufficiently selective correction to justify a continuation.** Across all three training replays, constraining the full AdamW displacement reduced the finite speed error of already-fast AIR targets relative to ordinary B+C2 by **0.051–0.083 cm/s** (source-paired 95% intervals excluded zero in each batch). It also made already-slow AIR targets **0.032–0.074 cm/s worse** relative to ordinary B+C2, again with intervals excluding zero. Some SLIDE overspeed improvement transferred, but it was smaller and less consistent. The full displacement changed direction very little (cosine 0.99958–0.99983), and the intervention constrained a grouped set of targets through only the final diffusion MLP layer.

This is evidence that a reduced-subspace displacement intervention can change actual one-step motion errors in the intended direction for overspeed AIR, with a corresponding underspeed AIR regression. It is not evidence that individual full-generator interference was eliminated, that contact behavior improves under generation, or that sustained training would help. **Stage Two was not started.**

## Protocol and exact state

The experiment used raw weights from `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` (update 2000, epoch 6, offset 5440). Four existing mixed-timestep batches were replayed: three 64-source training batches and one separate 64-source validation batch. The native B+C2 objective, C2 precision 1, saved AdamW state and identical frozen forward draws were retained. Every replay reports exact model and optimizer restoration; device was NVIDIA RTX A6000.

For each batch, the solver constrained source × foot × AIR/SLIDE family × frozen speed-error category groups, while measuring post-update errors for the fixed C2 blocks. This was the finest resource-feasible grouping in the existing implementation. The projected parameter subset was `DiffMLPs.net.final_layer` (7,344,128 of 290,938,368 trainable parameters, 2.52%); the ordinary displacement contribution outside that subset was included as a fixed term in each constraint. Therefore these results are a grouped, reduced-subspace intervention, not a projection of every individual block against every generator parameter.

## Feasibility and displacement

| Replay | Groups constrained | C2 blocks evaluated | Active constraints | Max primal violation | Stationarity residual | Full-update norm: ordinary → constrained | Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train 0 | 278 | 2,800 | 121 | 2.62e-8 | 5.25e-19 | 0.070524 → 0.070535 | 0.999719 |
| Train 1 | 287 | 3,264 | 144 | 1.04e-8 | 5.21e-19 | 0.070753 → 0.070761 | 0.999828 |
| Train 2 | 285 | 2,764 | 135 | 3.50e-8 | 5.42e-19 | 0.072293 → 0.072310 | 0.999582 |
| Validation self replay | 250 | 2,728 | 110 | 8.91e-9 | 5.12e-19 | 0.070760 → 0.070771 | 0.999772 |

There were no zero-subset-gradient constraints. The three training full-projection solver statuses stopped on relative objective reduction before meeting the configured strict `1e-8` primal threshold; their measured maximum violations were 1.0e-8 to 3.5e-8, with zero dual violation and very small complementarity/stationarity residuals. This is numerical tolerance, not evidence of infeasibility. The validation self replay met the primal threshold. The full displacement was not degenerate, but the intervention modified it only slightly. The magnitude-matched ordinary control changed displacement magnitude by less than 0.03%, and its target outcomes remained close to ordinary, so the AIR overspeed effect is not explained by simply taking a smaller step.

Projection of the C2 increment alone changed the full displacement even less: the increment norm was 0.00030–0.00084 against total update norms around 0.071, and its projected total remained almost collinear with ordinary. Protecting only the C2 increment did not provide a comparably distinct intervention.

## Finite speed-error response

Values below are source-balanced paired differences in **absolute speed-error reduction**: constrained full minus ordinary B+C2. Positive means the constrained update reduced error more. Units are cm/s. Intervals resample sources within the corresponding replay; they describe source variation conditional on these frozen batches, not variation across training seeds.

| Replay | AIR too fast | AIR too slow | SLIDE too fast | SLIDE too slow |
|---|---:|---:|---:|---:|
| Train 0 | +0.051 [ +0.036, +0.066 ] | −0.032 [ −0.048, −0.014 ] | +0.045 [ +0.017, +0.081 ] | +0.008 [ −0.020, +0.035 ] |
| Train 1 | +0.060 [ +0.040, +0.081 ] | −0.041 [ −0.062, −0.023 ] | +0.036 [ +0.022, +0.050 ] | +0.008 [ −0.004, +0.022 ] |
| Train 2 | +0.083 [ +0.049, +0.117 ] | −0.074 [ −0.103, −0.046 ] | +0.052 [ +0.026, +0.081 ] | +0.020 [ +0.001, +0.040 ] |
| Held-out on update from train 0 | +0.025 [ +0.013, +0.039 ] | −0.032 [ −0.044, −0.021 ] | +0.002 [ −0.011, +0.016 ] | +0.006 [ −0.001, +0.014 ] |
| Held-out on update from train 1 | +0.037 [ +0.023, +0.052 ] | −0.041 [ −0.055, −0.029 ] | +0.019 [ +0.008, +0.033 ] | −0.003 [ −0.009, +0.004 ] |
| Held-out on update from train 2 | +0.062 [ +0.039, +0.089 ] | −0.070 [ −0.095, −0.047 ] | +0.027 [ +0.005, +0.052 ] | −0.003 [ −0.013, +0.007 ] |

The same AIR trade-off appears when each training-derived displacement is applied to its independent validation examples: fast AIR errors improve, while slow AIR errors worsen. That is short-range transfer of this one-step displacement, not training generalization. SLIDE overspeed response is positive in all training batches; its independent-batch intervals exclude zero in two of three. SLIDE underspeed changes are small and inconsistent.

The intervention did not achieve balanced correction of both error directions. It made no promise to guarantee every actual finite block error: constraints were grouped and linearized, and the finite decoded motion can differ from the local prediction.

## Named motion 9581 check

The additional fixed-timestep replay used the original training batch, replicate 1, source 9581, diffusion replica 1, right foot, AIR state, pad support, edge 34→35. It is a one-edge block: reference speed 58.3040 cm/s; initial speed 76.3246 cm/s. At native C2 precision 1:

| Displacement | Post-update speed | Change from initial |
|---|---:|---:|
| B only | 75.7136 cm/s | −0.6110 cm/s |
| Ordinary B+C2 | 75.7800 cm/s | −0.5446 cm/s |
| Constrained full | 75.7800 cm/s | −0.5446 cm/s |
| Magnitude-matched ordinary | 75.7269 cm/s | −0.5976 cm/s |
| Constrained C2 increment | 75.6504 cm/s | −0.6741 cm/s |

The full projection made no change to this target because the native-precision full update already requested deceleration. The previously reported 9581 reversal was at C2 precision 64x; it is not the condition tested here. The single-edge amplitude error also decreased for the ordinary and constrained-full updates. Compact exact-case rows and replay identity are saved in `results/motion9581_t12/`.

## Other motion and objective effects

All candidate forwards and measurements were finite. In the replayed batches, the constrained full step retained the large reconstruction decrease and did not show a consistent broad STICK degradation; some metrics improved slightly and some varied by batch. The per-batch decoded-motion summaries include reconstruction, STICK, AIR, SLIDE, root, whole-body and jitter deltas. Differences are very small at this step scale, and no full prescribed-contact generation panel was run. These results do not establish preserved long-term fidelity or contact execution.

The exact stage-one interpretation is **selective but incomplete correction with a directional trade-off**. The projection changes actual AIR overspeed error beyond the magnitude-matched control and transfers that effect to independent held-out examples, but it weakens AIR underspeed correction. It does not establish that all velocity interference is causal or that a full-parameter, individual-block intervention would behave the same way.

## Answers to the causal questions

1. **Can a meaningful non-worsening displacement be constructed?** For the grouped constraints in the final-layer subspace, the dual projection found near-feasible solutions with no zero-gradient rows. It does not enforce every individual block in the full generator.
2. **How much of the update changed?** The full vector stayed within cosine 0.99958–0.99983 of ordinary and its norm changed by about 0.01–0.02%. The final-layer selected proposal moved by approximately 0.0013–0.0021 in Euclidean norm; this was enough for small target-specific changes.
3. **Does it improve over a magnitude-matched control?** The AIR overspeed benefit is direction-specific and exceeds the magnitude-matched ordinary outcome. The trade-off against AIR underspeed remains.
4. **Does it help both fast and slow feet?** No. It helps overly fast AIR and degrades already-slow AIR. SLIDE effects are smaller and not consistently resolved in held-out examples.
5. **Does it transfer?** The same training-derived displacement shows the AIR trade-off on independent validation inputs. This is one-step transfer only.
6. **Is protecting the C2 increment enough?** No distinct effect was observed; the C2 AdamW increment is small compared with the total displacement.
7. **Are reconstruction and other physics preserved?** No large one-step regression was observed, but the intervention is too narrow and the measurements too local to claim general preservation.
8. **Should training proceed?** No. The evidence is mixed and the intervention is grouped/reduced-subspace, with a repeatable AIR underspeed cost. A positive Stage One decision was not reached, so no training was launched.

## Artifacts and reproduction

- Source-clustered target summaries and paired intervals: `results/final_summaries/source_clustered_target_summary.csv`.
- Compact training replay outputs: `results/training_r0/`, `results/training_r1/`, `results/training_r2/`.
- Validation self-projection output: `results/validation_self_replay/`.
- Named 9581 edge: `results/motion9581_t12/`.
- Large displacement bundles remain on the server under `/disk2/janine/mardm_constrained_gradient_intervention/`; they are not committed.

The mixed runs took about 40–46 minutes apiece for grouped gradient extraction, projection and replay. Each reports restoration of both raw model and optimizer state. No persistent optimizer update, scheduler advance, EMA update, or training run occurred.
