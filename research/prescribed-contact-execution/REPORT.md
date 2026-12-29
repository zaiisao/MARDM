# Externally prescribed contact execution audit

## Findings

The generator can use externally prescribed contact information; the deployment contact prior is not needed for this experiment. This is directly shown by above-chance recovery of many same-caption alternative plans from the generated motion, and by matched plan interventions changing generated motion. Execution is incomplete and strongly action-dependent. The strongest reproducible behavior is plan-sensitive walking/alternating movement and increased movement for many prescribed slide intervals. Lifting laterality and event timing remain unreliable; sticking feet still move appreciably; and contact-region identity is only partly expressed. Posterior agreement is a measurement, not independent ground truth.

No single architecture dominates. At update 2,000, B (direct + MAR conditioning) has the highest pooled AIR/STICK/SLIDE classification agreement and plan identification for SLIDE; D (dual + paired supervision) does best on LIFT identification and has several favorable left-lift / event results. A and D are similar on pooled physical behavior. C (direct + paired supervision without MAR-side conditioning) is a severe outlier: generated movement and contact-state measurements are abnormal, and the existing 256-motion quality panel is substantially worse. The evidence supports dual conditioning as useful in some tasks but does not establish a uniform benefit or a clean factorial effect on physical execution.

### Primary update-2,000 measurements

Pooled frame confusion matrices (both feet, all 16 plans and eight seeds; proportions are frame-weighted; unsupported full-state classes are not silently treated as correct):

| Arm | P1 full-7 accuracy | P1 AIR/STICK/SLIDE accuracy | P2 AIR/STICK/SLIDE accuracy | P1 binary-ground accuracy |
|---|---:|---:|---:|---:|
| A | 48.6% | 64.3% | 60.7% | 90.9% |
| B | 49.8% | 66.7% | 62.8% | 91.1% |
| C | 13.3% | 15.7% | 17.2% | 65.9% |
| D | 48.5% | 64.5% | 60.7% | 90.4% |

P1 is the trained text/geometry prior plus motion observation factors. P2 uses uniform initial and transition potentials and the same observation factors. P1-to-P2 differences are small relative to the cross-arm/action pattern, so these results are not explained solely by the learned text prior. Neither readout is ground truth. The seven-state confusion is notably weaker than binary grounding; full-7 accuracy also cannot be used to claim region-specific execution. States 4 and 6 (forefoot-slide, toe-tip-slide) are absent from the deliberately limited panel.

Length-normalized candidate-plan identification uses summed marginal log probabilities, not exact joint path likelihood. Chance is 25% LIFT, 50% ALTERNATE, 33.3% SLIDE, and 50% TOE/WALK. P1 top-1 at update 2,000:

| Arm | LIFT | ALTERNATE | SLIDE | TOE | WALK |
|---|---:|---:|---:|---:|---:|
| A | 46.9% | 56.3% | 54.2% | 50.0% | 87.5% |
| B | 43.8% | 56.3% | 66.7% | 56.3% | 87.5% |
| C | 43.8% | 81.3% | 29.2% | 56.3% | 75.0% |
| D | 56.3% | 75.0% | 58.3% | 50.0% | 87.5% |

P2 scores give broadly similar rankings (full values in `results/plan_identification_summary.csv`). Walk is most identifiable; toe alternatives are near chance. High plan identification is not equivalent to physical compliance, and related plans can share large parts of their sequence.

Independent prescribed-state physical measures at update 2,000 (means over the panel, prescribed masks, no generated-height filtering; support speeds m/s):

| Arm | STICK support speed | SLIDE support speed | AIR ankle horizontal speed | root horizontal speed | root travel |
|---|---:|---:|---:|---:|---:|
| A | 0.157 | 0.337 | 0.611 | 0.161 | 0.704 m |
| B | 0.147 | 0.290 | 0.580 | 0.155 | 0.679 m |
| C | 0.542 | 0.849 | 0.899 | 0.325 | 1.365 m |
| D | 0.151 | 0.271 | 0.515 | 0.145 | 0.629 m |

A/B/D have substantial residual movement during prescribed sticking. Sliding support speeds exceed sticking speeds, but are not by themselves proof of successful slide execution. Grounded coverage for prescribed STICK is 87.8%, 88.8%, 47.0%, and 88.5% for A–D; for SLIDE it is 73.8%, 77.5%, 34.6%, and 74.0%. Prescribed AIR frames are frequently still near/under the floor: grounded fractions are 25.0%, 28.9%, 12.5%, and 27.4%, respectively. Thus state-label agreement must be read alongside physical geometry. Penetration also remains common under the repository's ground-height convention; the CSVs report penetration separately from the ±20 mm grounded test.

### Matched causal comparisons and timing

Paired same-caption / same-seed comparisons show incomplete laterality. For early left lifts, the fraction with greater target-side clearance than contralateral support is A .375, B .500, C .375, D .625; for early right lifts, all arms are 0. Late lift results are also asymmetric (left: A .50, B .50, C .25, D .625; right: 0). None of the arms achieves both-side lift success across the matched samples. In slide plans, the instructed support moves faster than the opposite sticking support in 75–88% of the left/right matched cases for A/B/D; C ranges from 62.5–87.5%, but its markedly lower grounded fraction and poor motion quality make that speed contrast unreliable as contact execution. These are seed-level frequencies, not independent frame counts.

Timing is not robust. For the left slide early-versus-delayed comparison (requested +16 frames), the event matcher found comparable events in only 37.5% of A, 25% of B, 0% of C and 50% of D seeds at update 2,000. Conditional timing gains were A .75, B .94, D .94; C is unavailable. The unconditional correct-direction fractions equal the match rates. Lift event matching was 0 for the corresponding update-2,000 comparisons, so no lift timing-gain estimate is warranted. Event F1 and unmatched/missing/extra counts are in `results/events.csv`; do not read conditional timing error without the low match rate.

Root/relative-foot decomposition uses the same world-space support points and subtracts world root translation before differences, retaining heading effects. Matched summaries in `results/counterfactual_summary.csv` retain root and relative support components separately. They show that responses cannot be summarized as left/right label changes alone: common root translation contributes to both feet, while some intended-side differences are relative-limb changes. No aggregate evidence supports a single root-only or limb-only explanation. Use signed component rows rather than subtracting speed magnitudes.

### Training update and architecture comparison

The 1k-to-2k comparison is mixed, not a monotone rise in execution. B improves pooled behavior-three accuracy slightly and its SLIDE plan-identification score rises, while lift event timing remains mostly unmatched. D improves some left-lift and alternate identification measures, but its slide timing match rate changes and physical measures do not uniformly improve. A changes little on several measures. C remains the clear failure at both checkpoints. The paired update/arm CSV provides the exact per-family comparisons and source/seed resampling; a small number of action families and a single training seed limit inference. Nonsignificance is not evidence of equivalence.

The existing 256-motion update-2,000 quality panel (same raw checkpoints and inference family; not recomputed on this small hand-authored panel) is:

| Arm | FID ↓ | R-Prec @1 ↑ | Matching ↓ | CLIP ↑ | Diversity |
|---|---:|---:|---:|---:|---:|
| A | 2.044 | .293 | 4.371 | .5035 | 9.899 |
| B | 2.714 | .285 | 4.501 | .4936 | 9.948 |
| C | 28.525 | .156 | 7.016 | .2589 | 6.000 |
| D | 3.791 | .309 | 4.758 | .4911 | 9.657 |

B/D do not show a clear quality win over A; C's prescribed-plan measurements are confounded by severe broad quality/motion deterioration. Full values and original JSON locations are in `results/quality_panel_2000.csv`.

## Answers to the research questions

1. **Can explicit plans affect output without the deployment prior? Demonstrated, yes, for trained arms.** Matched plans produce differentiable motion changes and plan identification exceeds chance in several families. The update-zero control is exactly invariant across same-caption alternatives (max native/world difference 0 across 256 paired comparisons), confirming that learned conditioning is required.
2. **Can the posterior recover the supplied plan? Partly.** Binary grounding is high but partly reflects long grounded intervals; AIR/STICK/SLIDE is moderate; full region-and-behavior agreement is weak. P2 retains most of the same pattern. Posterior limitations and geometric approximation prevent treating this as truth.
3. **Left/right and timing? Incomplete.** Walking/alternating plan identity is often recoverable, but lift execution is strongly asymmetric and lift event matches are often absent. Sliding shows a detectable speed contrast, not reliable timing or guaranteed ground contact.
4. **STICK versus SLIDE? Supported but incomplete.** Mean slide speed exceeds stick speed for A/B/D and most matched slide target-versus-opposite cases, with about three-quarters grounded coverage. This panel supports some behavior distinction, not exact selected-point compliance.
5. **Support regions? Supported but incomplete.** The forefoot/toe plans alter heel-versus-tip heights and pitch in the intended broad direction in many examples, but seven-state accuracy is low and 22-joint reconstructed geometry limits region certainty.
6. **Does the uninstructed foot remain unchanged? Not reliably.** Root motion is shared, and relative contralateral movement also occurs. Matched component data show both pathways; attribution varies by plan and source.
7. **Which architecture wins? No universal winner.** B leads pooled behavior classification and slide identification; D leads LIFT and ALTERNATE plan identification. A is competitive and has the best FID. C is unacceptable on the measured panel and broad quality metrics. The evidence does not establish statistically reliable factorial superiority.
8. **Does ability to execute establish a generator-side limitation independently of the prior? Demonstrated in a bounded sense.** A/B/D still miss physical execution with the plan supplied directly, so the learned deployment prior cannot be the only limitation. The plans are kinematic and may not uniquely determine a feasible body motion; posterior errors and action coverage remain caveats.

## Protocol and provenance

- Base implementation: `research/four-arm-contact-conditioning` at `0494beb2185f06d999066d606204e50544fbdd72`; audit branch is separate. All A–D checkpoints are raw; paths and hashes, initialization, AE, posterior and normalization hashes are recorded in `checkpoint_manifest.json`.
- Native 67D motion, frozen native AE, canonical normalization, fixed mean SMPL geometry; lengths exactly 80 or 96 frames; 20 Hz; CFG 1, 18 MAR iterations, native stochastic 50-step DDPM, temperature 1. No length estimator, prior sampling, physical correction or postprocessing.
- 16 supplied schedules × 8 seeds × 4 arms × 2 trained checkpoints = 1,024 primary generations, plus 512 update-zero controls. Seeds: 2026122901–2026122908. Corresponding one-example calls reset the full RNG before generation. The matched update-zero arrays were exactly identical for same-caption/length plan alternatives.
- Prescribed schedules go directly to every enabled conditioning path. After generation, P1 and P2 use exact node/edge marginal routines; the plan is never input to posterior inference. Marginals were recalculated in float64 score arithmetic. Max node/edge normalization deviations after correction: P1 nodes 1.79e-7, P2 nodes 1.79e-7, P1 edges 2.38e-7, P2 edges 2.38e-7.
- Decoder output is denormalized exactly once before `recover_from_ric`; saved physical measures use prescribed foot-specific masks without height filtering. Grounding is a separate geometric measure.
- Full per-motion world/native arrays remain on the server at `/disk2/janine/mardm_prescribed_contact_execution/step_{0,1000,2000}/...`; full synchronized GIFs are on server at `/disk2/janine/mardm_prescribed_contact_execution/visuals_step2000/` and are not committed. Eight frame previews are included below/in `results/visuals/`.

Reproduce validation and the panel summary with `PYTHONPATH=.` and the MARDM environment:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/run_prescribed_contact.py validate
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/summarize_prescribed_contact.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/counterfactual_summary.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/render_examples.py
```

Compact CSVs are gzip-compressed in this branch. The generation source can regenerate saved panels, but should only be run against the recorded checkpoint manifest and fixed seeds; it refuses CPU generation.

## Scope and decision

The audit isolates contact-prior bypass from generator execution. It establishes that the generator can receive and sometimes express prescribed contact plans, but it does not establish physically correct full-body dynamics, arbitrary-contact coverage, or statistical superiority of one conditioning architecture. There is no unique ground-truth trajectory for these plans. The largest remaining issues are reliable unilateral lift timing/laterality, grounded airborne separation, residual sticking drift, and poor support-region/event precision. The existing results justify keeping dual conditioning as a candidate, not declaring it the winner. Further work should target the specific lift/timing and physical-support failures under matched plans while retaining broad quality checks; no training was launched in this audit.

## Representative synchronized previews

Each preview shows all four raw update-2,000 arms with the same plan family and seed, fixed world-axis camera, ground plane, and desired state ribbon. Ankle is a circle and toe a triangle; colors indicate prescribed AIR/STICK/SLIDE.

![Left versus right lift](results/visuals/lift_left_vs_right_frame24.jpg)

![Early versus late lift](results/visuals/lift_early_vs_late_frame24.jpg)

![Left versus right slide](results/visuals/slide_left_vs_right_frame32.jpg)

![Alternating support](results/visuals/alternate_side_frame24.jpg)

![Toe support](results/visuals/toe_left_vs_right_frame32.jpg)

![Bilateral forefoot support](results/visuals/bilateral_forefoot_frame32.jpg)

![Jump](results/visuals/jump_frame36.jpg)

![Opposite first walking side](results/visuals/walk_first_side_frame18.jpg)
