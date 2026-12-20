# Full-dataset contact-conditioned diffusion recovery

## Decision — FAIL for native contact execution

The single 10,000-update run greatly improved held-out reconstruction. It did not establish reliable execution of supplied contact plans during native generation. At CFG 1, correct-plan event F1 was 0.125, compared with 0.712 on recordings and 0.561 after AE reconstruction. Sticking speed remained 35.10 cm/s. Plan timing changes elicited only a weak aligned response, and swapping feet produced essentially no aligned response. The conditional reconstruction signal is measurable, but it does not meet the native execution objective.

## Phase I

[DECISIONS.md](DECISIONS.md), [phase1.json](phase1.json) and [phase1.py](phase1.py) contain the bounded objective comparison. The screen uses two training motions and a separate two-motion validation batch, fixed noise and masks, and fresh AdamW moments with dropout disabled. The physical estimator uses the production two-call DDIM path and full masking. It is a diagnostic, not the native reconstruction estimator.

At fixed timestep, native and VLB gradients were effectively collinear. Across uniformly sampled timesteps, the canonical VLB gradient norm was 674,945 versus 0.591 for native mean MSE, with clipping factors 0.00000148 and 1. Fresh AdamW diffusion-head update norms were 0.741 and 0.745. The VLB update direction differed substantially from native on the mixed-timestep batch. The one-step validation advantages were too small to establish a durable ordering. Raw gradient scale alone does not explain long-run conditioning degradation.

Native MSE averages feature errors on selected tokens. The canonical VLB sums feature and token contributions per sequence, averages sequences and corrects uniform timestep sampling. The endpoint uses continuous Gaussian NLL. Native uniform-timestep MSE was selected as the simplest reconstruction-only reference, avoiding VLB timestep reweighting and additional physical terms. The normalized VLB in the screen was a diagnostic rescaling.

## Training and provenance

The corrected P0 EMA supplies the recovered conditioning interface over the S2-B initialization. J3 was retained as a historical comparison because its physical adaptation also suppressed movement. Fixed side-specific SMPL means and the verified frozen Arm C posterior and deployment prior were used throughout. The native AE and text encoder were frozen. The generator had 301,528,960 trainable parameters.

Training used native MSE, ordinary production MAR masking, uniform diffusion timesteps, AdamW at 2e-5 with betas 0.9 and 0.99, batch size 16, gradient clipping at 1, EMA 0.999 and seed 3407. No physical loss was enabled. Exact temporal FFBS paths were sampled from the frozen posterior and cached per motion-caption crop. Length-bucketed shuffled scheduling used the full eligible caption pool. Crops were at most 196 frames and rounded to the AE stride.

The run completed 10,000 updates and 159,988 examples, equivalent to 2.843 passes over 56,284 eligible pairs. It visited 18,808 motion entries and 9,404 source IDs, with zero source overlap with validation. The full available pool contains 18,810 entries and 9,405 sources. Crop length median was 144 frames, with 10th and 90th percentiles of 60 and 196. [DATA_COVERAGE.json](DATA_COVERAGE.json) records the deterministic schedule and length histogram. [CONTACT_COVERAGE.json](CONTACT_COVERAGE.json) estimates state occupancy with independent draws on a systematic training-schedule sample.

Raw and EMA checkpoints were saved at 1k, 3k, 5k and 10k, with the initial EMA at step 0. [CHECKPOINT_MANIFEST.json](CHECKPOINT_MANIFEST.json) records paths, byte sizes and SHA-256 hashes, including the frozen dependencies. [ARTIFACT_MANIFEST.json](ARTIFACT_MANIFEST.json) indexes generated arrays, animations and the final resumable optimizer state. The latter is mutable if training is resumed. A resumed run would regenerate uncached FFBS paths and may differ from the uninterrupted trajectory.

## Reconstruction

The fixed held-out panel contains 32 distinct sources. Per-source errors average the four timesteps and two mask ratios before bootstrapping. Corruptions preserve each source's valid frames. [TEACHER_SUMMARY.json](TEACHER_SUMMARY.json) contains timestep, mask and motion-category breakdowns. Intervals use 2,000 source-level resamples.

| Metric | Initialization | 10k |
|---|---:|---:|
| Correct MSE | 0.07478 | 0.01210 |
| Shifted minus correct MSE | 0.00109 | 0.00108 |
| Shuffled minus correct MSE | 0.00134 | 0.00193 |
| Absent minus correct MSE | 0.00044 | 0.00200 |

At 10k the shifted advantage has a 95% interval of [0.00044, 0.00181]. Its paired change from initialization is -0.000008 [ -0.00155, 0.00108 ]. The absent advantage increased by 0.00156 [ -0.00043, 0.00293 ]. Thus the large reconstruction gain does not establish an increase in temporal conditioning advantage. The final shifted advantage is 0.000011 at t=0 and 0.00370 at t=49. It is 0.00013 at mask ratio 0.5 and 0.00204 at ratio 1.

The training monitor uses batch-weighted errors and older padded-state corruptions, so its values differ from the source-weighted diagnostic above. Its correct MSE was 0.0600, 0.0263, 0.0123, 0.0119 and 0.0120 at 0, 1k, 3k, 5k and 10k. The plateau after 5k did not justify extending training. See [validation.json](validation.json), [train_log.json](train_log.json) and [training curves](figures/training_curves.png).

## Native generation

The fixed panel contains 18 distinct held-out sources across locomotion and stationary categories. All comparisons use matched prompts, lengths, geometry and noise, 18 MAR iterations and native 50-step DDPM. Contact plans come from the frozen temporal posterior. Shifted plans use a 12-frame cyclic shift within valid frames. Reversed plans have a time-reversed recorded kinematic witness. Shuffled plans are negative controls. Absent removes state conditioning while retaining geometry. Prior plans come from the frozen deployment prior. Cyclic shifts can introduce a boundary seam, and none of these interventions establishes dynamic feasibility for every caption.

Source means appear below. Sticking velocity uses the supplied transition labels and the same destination support point on both frames. Event F1 matches per-foot ground-proximity changes within two frames at 20 Hz. Ground proximity uses the lowest anatomical support point within 4 cm of ground. These are geometric proxies, not independent contact annotations. Text cosine uses the frozen motion-text evaluator.

| Condition | Stick cm/s | Drift cm | Penetration cm | Event F1 | Root m/s | Swing m/s | Text cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recorded | 2.73 | 0.90 | 0.462 | 0.712 | 0.355 | 1.904 | 0.666 |
| AE | 13.47 | 4.76 | 0.470 | 0.561 | 0.361 | 1.893 | 0.550 |
| P0 | 44.36 | 24.15 | 0.488 | 0.115 | 0.367 | 0.591 | 0.543 |
| Historical J3 | 17.89 | 9.23 | 0.763 | 0.083 | 0.176 | 0.301 | 0.399 |
| 1k | 44.36 | 21.77 | 0.557 | 0.078 | 0.351 | 0.617 | 0.512 |
| 3k | 47.30 | 24.69 | 0.440 | 0.135 | 0.363 | 0.609 | 0.479 |
| 5k | 44.11 | 21.88 | 0.448 | 0.128 | 0.348 | 0.614 | 0.470 |
| 10k, CFG 1 | 35.10 | 15.25 | 0.430 | 0.125 | 0.301 | 0.618 | 0.438 |
| 10k, CFG 4.5 | 68.18 | 27.52 | 0.508 | 0.187 | 0.418 | 0.685 | 0.618 |

The 10k minus P0 paired sticking difference is -9.27 cm/s [ -30.41, 7.41 ], and drift is -8.90 cm [ -25.73, 2.82 ], both n=18. Event F1 changes by 0.017 [ -0.074, 0.112 ], n=17. Root speed changes by -0.066 m/s [ -0.199, 0.036 ], n=18. Swing speed changes by 0.028 m/s [ -0.162, 0.236 ], n=16. Text cosine falls by 0.105 [ -0.183, -0.038 ], n=18. The sliding improvement is uncertain and cannot be credited to better coordination. J3's lower sliding comes with markedly lower root and swing speeds.

At CFG 1, correct, shifted, shuffled, absent, prior and side-swapped plans respectively yield event F1 of 0.125, 0.187, 0.076, 0.124, 0.129 and 0.184. Each is scored against its supplied plan. Across changed frames, the generated grounding response projected onto the requested change is 0.105 [0.045, 0.167] for shifted plans, 0.113 [0.038, 0.207] for reversed plans and -0.003 [-0.007, 0.000] for swapped feet, each n=16. A projection of one would indicate full alignment under this proxy. These results support weak temporal response and negligible laterality response.

For correct plans at CFG 1, onset precision/recall is 0.256/0.112 (10 matched, 39 predicted, 89 reference) and release is 0.283/0.165 (15, 53, 91). These are pooled event counts, not independent statistical samples. CFG 4.5 adds 33.08 cm/s of sticking speed [14.73, 54.92] and 12.28 cm drift [2.89, 25.53], n=18. Text cosine increases by 0.181 [0.080, 0.284]. Stronger text guidance therefore trades physical adherence for semantic score on this panel.

[GENERATION_SUMMARY.json](GENERATION_SUMMARY.json) contains per-mode means and paired contrasts. [RESULTS_FOCUS.json](RESULTS_FOCUS.json) contains source-bootstrap contrasts, response projections and event counts. Compressed metrics and [event_details.json.gz](event_details.json.gz) preserve per-source observations. [Residual distributions](figures/residual_distributions.png) show pooled height, pitch and horizontal velocity histograms with fixed display ranges. Timing plots and server-side matched skeleton GIFs are indexed in [animation_manifest.json](figures/animation_manifest.json).

## Interpretation and limitations

The clearest result is the gap between reconstruction and free-running semantic execution. Contact information is useful to the final teacher-forced predictor, especially at high masking, yet native generation responds weakly to timing and almost not at all to laterality edits. The experiment does not isolate reverse diffusion, generated MAR context or within-token interpretation as the cause. Nor does it prove that adding a physical objective would fix the problem.

There is one training seed, one generation draw per source and a small evaluation panel. The bootstrap intervals quantify variation across these sources conditional on the run. They do not capture training-seed uncertainty. P0 and historical J3 are reference checkpoints with different training histories. Contact plans are inferred, and the ground proxy can disagree with true loading. Physical residual plots are descriptive and do not establish calibrated likelihoods.

## Recommendation

Do not advance to physical-supervision training on the strength of this run. The native contact-execution acceptance criterion failed, and text alignment declined relative to P0. Retain the checkpoint as a reconstruction reference without promoting it to a validated contact generator.
