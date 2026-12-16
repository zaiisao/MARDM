# Corrected contact-likelihood recovery

## Outcome

Completed on `research/contact-likelihood-recovery`, based on
`research/nelbo-full-geometry-gradient`. The transition correction and physical
measurement geometry boundary were committed before training (`88655db`). The
final branch head contains the P3, P0, J3 and fixed-panel result manifests. Model
checkpoints and generated motion arrays remain outside Git; their paths and
SHA-256 identities are recorded below and in the JSON manifests.

## Corrections and verification

`classify_transition` in `models/foot_contact/semantics.py` is shared by the
recorded-motion contact likelihood C and generated-motion physical likelihood
B. It classifies self-transitions of states 1, 3 and 5 as sticking, remaining
transitions within the same non-airborne region as sliding, and all other pairs
as free. Scalar and vectorized forms agree on all 49 state pairs. The generated
measurement path detaches geometry at the measurement boundary; geometry still
receives gradients through geometry-conditioned generation and through C and D.
The existing physical-tolerance detachment is retained. Targeted tests passed:
`3 passed`.

The local manuscript PDF could not substantiate the Section 15.1 reference in
the request: the available Section 15.1 is titled “Stage-specific checkpoint
contents” and does not describe a geometry stop-gradient. The explicitly
requested boundary behavior was implemented and this source discrepancy is
left visible in [README.md](README.md).

## P3 refit

P3 was refit from anatomical initialization, not from the fitted historical
posterior. It reused the historical 512/128 train/validation clip IDs, 20 weakly
supervised epochs (four geometry draws, weak-path weight 10, AdamW 2e-4, weight
decay 1e-4, gradient clip 5), followed by the historical 64-update label-free
adaptation with the text geometry population frozen (seed 20261204). The final
checkpoint is
`/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P3/posterior_update_64.pt`,
SHA-256 `e7d098313a608faf622d05f18e5ff18906de0429f5ac85b81c7497d980e65e9f`.

Corrected held-out results: negative log partition -391.434, geometry KL
17.199, and weak-path NLL 313.761. The posterior geometry mean is
[-0.144, -0.524, 0.787, -0.225, 1.273, -0.053]; its mean marginal SD is
[0.0248, 0.0193, 0.0356, 0.0237, 0.0964, 0.0612]. The text population mean is
[-0.134, -0.461, 0.818, -0.114, 1.082, -0.131], with mean marginal SD
[0.0426, 0.0920, 0.0525, 0.0854, 0.1898, 0.1235].

| State | Meaning | Occupancy | Episode mean / median (frames) |
|---:|---|---:|---:|
| 0 | airborne | 0.1494 | — |
| 1 | flat sticking | 0.6460 | 31.90 / 15 |
| 2 | flat sliding | 0.0271 | 1.02 / 1 |
| 3 | forefoot sticking | 0.0261 | 21.49 / 10 |
| 4 | forefoot sliding | 0.0246 | 1.05 / 1 |
| 5 | toe-tip sticking | 0.1035 | 7.35 / 4 |
| 6 | toe-tip sliding | 0.0232 | 1.25 / 1 |

The transition rate is 0.1176 per frame. The full 7-by-7 transition matrix is
in [P3_results.json](results/P3_results.json). Weak-label MAP agreement is
0.686 and posterior mass on the heuristic weak state is 0.677; these are
diagnostics, not ground-truth contact accuracy. Fitted physical scales are:
air-height mean 0.1163 m and SD 0.0690 m; contact-height SD 0.0253 m; flat-pitch
SD 0.1022 rad; other-pitch mean -0.4265 rad and SD 0.2985 rad; stick, slide and
free speed SDs 0.0604, 0.2212 and 0.4995 m/s.

The historical posterior had KL 6.126, transition rate 0.1313 per frame and
occupancy [0.1456, 0.6575, 0.0335, 0.0322, 0.0310, 0.0796, 0.0206]. Its
likelihood classified all nonzero self-transitions as sticking, so these P3
statistics are historical context, not a matched comparison under corrected
semantics. The corrected fit shifts some occupancy from flat sticking toward
toe-tip sticking; its corrected-likelihood episode distributions are listed
above.

## P0 recovery and contact intervention

Corrected P0 started from the same S2-B EMA generator initialization and used
the corrected P3 posterior. It completed the 3,000 + 1,000 + 1,000 continuation
schedule (seed 2026121601, batch 16, AdamW betas 0.9/0.99, weight decay 1e-5,
contact LR 1e-4, conditioning-facing head LR 1e-5, contact EMA 0.99, head EMA
0.999). The final checkpoint is
`/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt`,
SHA-256 `ce82a5640218015639f524bad4da739a49935ea8087adb4c62bde0ee46e4cc6a`.
Its last logged native loss is 0.00910 and unclipped gradient norm 0.01081.

The fixed intervention screen used 32 panel motions, two seeds, and matched
natural, shifted, sticking, sliding, and airborne plans (320 generated cases).
Paired mean effects (left minus right) were:

| Comparison | Fixed sticking speed (m/s) | Support speed (m/s) | Contact displacement (m) | Airborne fraction |
|---|---:|---:|---:|---:|
| natural − shifted | -0.1059 | +0.0575 | +0.0211 | -0.0191 |
| stick − slide | -0.0257 | -0.0707 | -0.0287 | -0.0163 |
| air − stick | +0.0327 | +0.1382 | +0.0651 | +0.0338 |

The response is directionally consistent for natural-vs-shifted and
air-vs-grounded controls, but sticking-versus-sliding separation is modest.
Absolute response metrics and the fixed P3 conditions are an intervention
screen, not contact ground truth. The per-case CSV, paired differences and
protocol are in [P0_intervention_summary.json](results/P0_intervention_summary.json)
and [P0_intervention_per_case.csv](results/P0_intervention_per_case.csv).

## J3 training

One corrected J3 run completed 1,000 updates using corrected P0/P3, the same
training split, seed, batch size 4, optimizer, learning rates, 75-update warmup
and EMA 0.99 as the previous full-geometry-gradient experiment. AdamW used
betas 0.9/0.99 and weight decay 1e-5; generator LR was 1e-4, geometry/contact
posterior LR 1e-5 and physical-tolerance LR 1e-6. Gradient clipping remained
disabled. The objective remained `A_VLB + B_height + B_pitch + B_velocity - C +
D`, including the two-call differentiable DDIM estimator and sequence-summed
reductions. No penetration term or additional weight was used.

Checkpoints at steps 100, 300 and 1,000 are external. The step-1,000 checkpoint
SHA-256 is `5f4dfad3710ceb1d841b3ba9fac80ee7cbf349c3d1ae6a1deb0117445adfbcb5`.
All 1,000 logged objectives and gradients were finite. Mean A/B/C/D were
-18599.03/-1218.93/793.09/22.42; mean native reconstruction MSE was 0.00575.
The final logged values were A -24687.64, B -1511.78, C 1256.58, D 14.51 and
MSE 0.00278. Final generator gradient norms for B height, pitch and velocity
were 170.33, 2597.85 and 615.67. The maximum unclipped joint gradient norm was
379342.84; this is retained as observed because the historical protocol does
not clip gradients.

## Matched fixed-panel results

The same 256-entry panel and evaluator were used for ground truth, AE
reconstruction, original released MARDM, the 48k initializer, previous J3,
corrected P0 and corrected J3. Corrected generation used ordinary text
conditioning with learned geometry/contact priors, MAR 18, CFG 4.5, temperature
1 and the panel's fixed paired seeds. It did not use recorded-motion posterior
conditions or scripted teacher plans. “B6 coverage” and persistent sticking
speed below are inferred by the packaged historical frozen B6 teacher; they are
not independent contact annotations. Contact episode displacement and the
low/high-frequency components come from the separate restored causal evaluator
and its B6 estimate. These are distinct B6 inference outputs and should not be
read as one common posterior. Penetration uses the historical four
ankle/toe joint-center proxy against ground height zero, not a mesh collision
test. Geometric speed, drift, jitter and cancellation are reported separately.

| Model | B6 contact coverage | Persistent stick speed (m/s) | Low-frequency drift (cm/s) | High-frequency jitter (cm) | Contact episode displacement (cm) | Near-ground geometric speed (m/s) | Joint penetration >1 mm | Max joint depth (mm) | Root-foot cancellation | FID | R-precision @1 | Root speed (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ground truth | 0.783 | 0.0191 | 13.87 | 0.389 | 4.73 | 0.058 | 0.00% | 0.0 | 0.831 | 0.000* | 0.172 | 0.388 |
| AE reconstruction | 0.786 | 0.0233 | 14.38 | 0.427 | 5.02 | 0.077 | 0.52% | 5.5 | 0.743 | 0.590 | 0.176 | 0.388 |
| Original released MARDM | 0.698 | 0.0354 | 28.56 | 0.671 | 9.78 | 0.280 | 0.94% | 211.8 | 0.573 | 1.221 | 0.152 | 0.479 |
| Reconstructed 48k initializer | 0.724 | 0.0378 | 28.91 | 0.700 | 9.85 | 0.247 | 1.64% | 77.4 | 0.572 | 0.810 | 0.137 | 0.497 |
| Previous J3 EMA | 0.773 | 0.0383 | 28.08 | 0.709 | 10.65 | 0.264 | 2.37% | 336.5 | 0.521 | 1.107 | 0.156 | 0.402 |
| Corrected P0 EMA | 0.774 | 0.0386 | 27.94 | 0.708 | 10.58 | 0.238 | 1.92% | 103.8 | 0.557 | 1.220 | 0.145 | 0.439 |
| Corrected J3 EMA | 0.760 | 0.0383 | 28.43 | 0.729 | 10.75 | 0.258 | 2.32% | 356.3 | 0.530 | 1.104 | 0.117 | 0.408 |

The P0 contact-conditioning intervention improved B6 coverage and slightly
reduced low-frequency drift and geometric near-ground speed relative to the
released model. Persistent sticking speed, jitter, contact-episode displacement
and joint-center penetration did not improve together. Joint training then
slightly worsened those physical summaries relative to corrected P0, while FID
improved from 1.220 to 1.104 and diversity increased from 9.379 to 9.706;
R-precision@1 fell from 0.145 to 0.117. The fixed panel therefore does not show
a general physical-quality restoration from J3. The 1 mm joint penetration
rate rises from 1.92% at P0 to 2.32% at J3, and the maximum depth is an extreme
356 mm single-marker outlier. These values should be inspected in per-motion
results rather than treated as typical depth.

Mean motion amplitude was 0.0869 m for P0 and 0.0830 m for J3 (0.0853 m for the
released model). Full physical metrics, caption strata, semantic measures and
paired per-motion differences are in
[evaluation_summary.json](../historical-physical-evaluation/results/evaluation_summary.json)
and the matched historical B6/geometry output is
[physical_suite_256.json](results/physical_suite_256.json). Corrected P0/J3
per-motion rows are in
[Corrected_P0_EMA_per_motion.json](../historical-physical-evaluation/results/Corrected_P0_EMA_per_motion.json)
and
[Corrected_J3_EMA_per_motion.json](../historical-physical-evaluation/results/Corrected_J3_EMA_per_motion.json).

## Visual examples and artifacts

Twelve cases were selected from the preregistered, outcome-blind panel list:
walking, running, dancing, jumping and stationary motions. The synchronized
20-fps clips use identical views and a fixed ground plane, with full-body and
close-up foot views. A/B labels are anonymous in
[corrected_visual_examples.zip](results/corrected_visual_examples.zip); the
separate key is [ANSWER_KEY.json](results/videos/ANSWER_KEY.json). The clip
selection and captions are in [clip_manifest.json](results/videos/clip_manifest.json).

The fixed-panel generated arrays are external:

* P0: `/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/Corrected_P0_EMA/generated_dev_panel_256.npz`, SHA-256 `ac57e7add6b4eb6738605a4764f486342e4fa895cefaa3d4b8471e1534f337f2`.
* J3: `/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated/Corrected_J3_EMA/generated_dev_panel_256.npz`, SHA-256 `610e0ac825dd3a800b386d54ae1518ddc64b942c22fc900c33907df4ecaa6224`.

`*` FID is a panel self-comparison for ground truth and is numerically zero up
to floating-point roundoff. B6 labels remain inferred states. The evaluation
contains one fixed panel and one controlled J3 run; it does not estimate
training-seed uncertainty or establish statistical significance. The
historical P3 baseline used the incorrect transition likelihood, and the
historical joint-training result is only a matched initialization/budget
reference, not a retrained baseline under corrected semantics.
