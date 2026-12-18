# Context for reviewing the stationary-contact videos

## What the videos show

These two clips compare generated motion with prescribed contact plans and with D, which is an archived generated-motion replay. In the videos, the contact annotations for A, B, and C look steady for long stretches. The J3-inferred labels in D change between states occasionally. The anatomical support points continue to move in all rows, including intervals prescribed as sticking. This is the main visual observation to discuss.

The condition rows have specific meanings:

| Row | Motion source | Contact supplied to the generator |
|---|---|---|
| A | Generated | Contact plan sampled from the text-conditioned prior. Its states can change over time. |
| B | Generated | Both feet fixed to state 1, flat sticking, on every valid frame. |
| C | Generated | Both feet fixed to state 2, flat sliding, on every valid frame. |
| D | Archived A replay | Same archived generated motion as A, re-encoded with the fitted geometry encoder before posterior analysis. It is not an independent reference motion. |

Thus the changing labels in D are posterior estimates. They are not prescribed generator conditions or independent ground-truth contact labels. A is a sampled plan, so it can contain state changes even when it appears mostly steady in a clip. B and C are the two constant counterfactual plans, with different state values.

## Measured support motion

Horizontal speed is calculated in world coordinates from the anatomical support point selected by the J3 MAP state. The prescribed-sticking warning uses the support point selected by the supplied condition. The 5 cm/s warning threshold is illustrative and is not a formal acceptance criterion.

| Motion | Row B, flat sticking | Row C, flat sliding | Root speed B / C | Local joint speed B / C |
|---|---:|---:|---:|---:|
| `001212` (`ab_03`) | 13.69 cm/s | 14.46 cm/s | 0.0449 / 0.0535 m/s | 0.0837 / 0.1053 m/s |
| `M010213` (`ab_09`) | 4.19 cm/s | 5.98 cm/s | 0.0291 / 0.0387 m/s | 0.0335 / 0.0490 m/s |

Both generated motions show support-point movement during flat-sticking conditioning. The lower speeds under B for `M010213` occur alongside lower root and local-joint speeds. This small comparison cannot tell how much of the change comes from foot coordination versus reduced overall movement.

The fitted J3 posterior is used for the displayed MAP state, confidence, grounded probability, and support-point color. In `M010213`, its average state-1 probability is 97.7% under B and 96.1% under C. This indicates that its frame-level posterior changes little between these counterfactual motions. The historical B6 evaluator is retained in the numerical records for comparison, but it does not supply the displayed D labels.

## Cases and reproducibility

The cases are fixed validation-panel entries, each generated with the exact `Verified_J3_EMA` configuration. A uses the archived batch ordering and paired seed. B and C reuse A's sampled geometry and the captured post-contact-sampling random state. The original generated arrays were reproduced with zero mean and maximum absolute difference. The seven companion motions in each batch were unchanged by target-only counterfactual conditioning.

* `ab_03` is panel index 39, motion `001212`, 96 frames, seed 730004.
* `ab_09` is panel index 167, motion `M010213`, 196 frames, seed 730020.
* Generation used MAR 18, DDPM50, CFG 4.5, and temperature 1.
* The rendering uses saved motion arrays and J3 posterior probabilities. No model was retrained or changed.

## Files to attach

The easiest single attachment is [`stationary_contact_chatgpt_bundle.zip`](stationary_contact_chatgpt_bundle.zip). It contains this context, both annotated videos, the concise report, numerical summaries, frame-level results, the saved motion arrays, the diagnostic manifest, and the diagnostic script.

The videos are also available separately as [`ab_03_A_B_C_annotated.mp4`](videos/ab_03_A_B_C_annotated.mp4) and [`ab_09_A_B_C_annotated.mp4`](videos/ab_09_A_B_C_annotated.mp4). For a quick visual review, attach those videos and this handoff. For numerical or implementation questions, attach the complete ZIP.


## Important correction

The earlier handoff called D a recorded reference. That was incorrect. D reuses the archived Verified J3 generated motion also shown in A, with geometry re-encoded for posterior analysis. The annotated videos now label D accurately. Do not use D as a ground-truth or independent reference comparison. A true reference motion is included in the separate physical-likelihood transfer diagnostic.
