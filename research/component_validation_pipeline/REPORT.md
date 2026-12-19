# PhysMARD component validation and failure attribution

## Direct answers

- Geometry prior agreement with inferred geometry is weak. The nominal 95% prior ellipsoid contains 39.4% of posterior draws on 64 sources. Anatomical truth is unavailable.
- Contact prior text discrimination is measurable at 0.012 [0.006, 0.018] nats/frame. Synthetic planted and airborne states are recovered, while sliding and roll remain ambiguous.
- P0 and J3 respond to correct contact timing under teacher forcing. At t=49, shifted-plan MSE penalties are 0.00545 [0.00175, 0.00976] and 0.00153 [0.00011, 0.00407].
- With native generation at CFG1, P0/J3 prescribed sticking speeds are 40.859 [24.816, 62.931] / 23.260 [13.421, 36.335] cm/s. J3 minus P0 is -17.599 [-31.470, -7.047] cm/s. Root travel changes by -1.360 [-2.326, -0.730] m, limiting interpretation as improved coordination.
- CFG4.5 minus CFG1 sticking speed is 15.097 [5.527, 25.088] cm/s for P0 and 34.470 [21.820, 50.412] cm/s for J3.
- The first divergence depends on the residual. The matched trace and probability screens below show observed discrepancies. They do not identify an additive causal failure budget.
- Next, independently annotate contact timing and foot geometry on a small source panel, then test feasible plans against the same frozen generator. This separates upstream label error from execution error without training.

## Scope and methods

The base commit and checkpoint SHA-256 values are in the manifests. The diagnostic panel has 24 sources and the confirmation panel 64, including 40 additional sources. Sources are excluded from training by canonical ID. Repeated draws are averaged within source before paired 2,000-resample bootstrap intervals. All physical measurements use native 20 Hz coordinates and fixed supplied geometry and states. The corrected P3 posterior is an inference model. Its labels are not independent ground truth.
The native sampler uses 18 MAR passes and 50 DDPM steps. P0 and J3 share P3 plans. The released model has no contact input and is evaluated against the same external plans. Manual plans are heuristic templates. The physical probability curves describe virtual observations, not a required generated marginal. No model was trained or modified.

## Historical evidence and compatibility

| Evidence | Reuse and limitation |
|---|---|
| Consolidation and issue register | Base 1ec2460; production native RIC, corrected P3 and P0/J3 deltas. |
| Contact likelihood recovery and prior coherence | Rechecked with corrected P3 and temporal FFBS. Historical weak labels are not independent truth. |
| Velocity-gated and loss-isolation reports | Historical evidence of suppression and conditioning confounds. No training arms were repeated. |
| Uncertainty propagation and additive variance reports | Inform residual interpretation. Different variance schedules and masks preclude pooling numerical estimates. |
| Verified PhysMARD and manuscript | Native direct xstart, sequence likelihood and temporal state semantics checked against code. Physical likelihood is composite and ground reference is fixed. |

## Geometry and contact

Raw geometry KL 25.114 [15.835, 37.108], mean contribution 21.289 [12.709, 32.393], covariance contribution 3.825 [2.954, 4.854] nats/foot. Mean posterior/prior coordinate SD 0.047 [0.042, 0.052] / 0.101 [0.097, 0.104]. The training floor is relu(KL−0.1) per foot, summed over feet. The weak validity screen passes 95.3% / 92.4% of posterior/prior samples.
Prior mean versus posterior mean changes measurement log partition by -0.949 [-1.654, -0.387] nats/frame. Vertical motion offsets +5/−5 cm relative to the fixed ground change it by -1.587 [-1.758, -1.431] / -0.708 [-0.964, -0.437]. These are likelihood sensitivities and cannot establish anatomical accuracy.
On 40 sources outside the diagnostic panel, the prior exceeds a stationary transition-frequency control by 0.026 [0.018, 0.035] nats/frame. The control is estimated on the 24 diagnostic sources. Category-specific durations, occupancy and bilateral statistics are in contact_prior_summary.json.
Synthetic full-chain accuracies are planted 1.000, sliding 0.538, airborne 1.000, roll 0.637, alternating 0.988, grounded_slip 0.538. The first fixture used an inconsistent flat pitch and is retained for audit. The refined fixture uses the geometry-derived angle.

## Teacher forcing and conditioning

| Model | t | Correct MSE | Shifted minus correct MSE |
|---|---:|---:|---:|
| P0 | 0 | 0.00100 [0.00078, 0.00127] | 0.00001 [0.00001, 0.00002] |
| P0 | 10 | 0.00735 [0.00607, 0.00887] | 0.00010 [0.00005, 0.00015] |
| P0 | 25 | 0.02028 [0.01612, 0.02533] | 0.00100 [0.00059, 0.00150] |
| P0 | 40 | 0.04433 [0.03342, 0.05858] | 0.00262 [0.00160, 0.00376] |
| P0 | 49 | 0.05916 [0.04150, 0.08038] | 0.00545 [0.00175, 0.00976] |
| J3 | 0 | 0.00180 [0.00145, 0.00223] | -0.00000 [-0.00001, 0.00001] |
| J3 | 10 | 0.02308 [0.01797, 0.02961] | -0.00025 [-0.00073, 0.00015] |
| J3 | 25 | 0.05036 [0.03885, 0.06571] | 0.00016 [-0.00020, 0.00052] |
| J3 | 40 | 0.06419 [0.04787, 0.08383] | 0.00081 [0.00011, 0.00170] |
| J3 | 49 | 0.06918 [0.05114, 0.09054] | 0.00153 [0.00011, 0.00407] |

These are direct xstart estimates from matched q-noised targets with full masking. Endpoint NLL and reverse KL are separate per-token quantities in teacher_summary.json. The half-mask and absent/shuffled controls are also recorded. Counterfactual reconstruction error measures transmission relative to the original target and does not imply the edited plan is compatible.
The exact production full-mask physical estimator gives velocity NLL 1417.277 [741.499, 2297.225] for P0 and -525.857 [-743.483, -283.214] for J3 per sequence. Correct and shifted plans, all three physical terms, and native corrupted-context MSE/VLB are reported separately in training_estimator_summary.json.
Within-token reversal at t=49 changes masked latent predictions by RMS 0.01339 [0.01033, 0.01782] for P0 and 0.00241 [0.00198, 0.00290] for J3 on changed tokens. A change in hidden features establishes transmission, not correct physical interpretation.
Actual reverse-state moments against the forward-noised reference proxy are in reverse_noise.json on server storage. This comparison alone does not establish exposure bias.

## Native generation

| Setting | Stick cm/s | Episode cm | Root travel m | Swing m/s | Body m/s | Proxy event error s | Text cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| recorded_24 | 3.544 [2.713, 4.519] | 1.174 [0.990, 1.362] | 2.998 [1.922, 4.259] | 1.891 [1.522, 2.262] | 0.555 [0.412, 0.715] | 0.225 [0.180, 0.271] | 0.597 [0.505, 0.676] |
| ae_24 | 4.963 [4.033, 5.983] | 1.463 [1.263, 1.680] | 3.006 [1.929, 4.268] | 1.894 [1.524, 2.267] | 0.559 [0.418, 0.717] | 0.237 [0.194, 0.280] | 0.595 [0.503, 0.674] |
| gen_24_P0_correct_cfg1 | 40.859 [24.816, 62.931] | 21.625 [16.130, 27.975] | 2.612 [1.604, 3.986] | 0.649 [0.453, 0.888] | 0.467 [0.330, 0.632] | 0.419 [0.390, 0.449] | 0.548 [0.489, 0.605] |
| gen_24_J3_correct_cfg1 | 23.260 [13.421, 36.335] | 11.702 [7.379, 16.718] | 1.253 [0.740, 1.832] | 0.267 [0.167, 0.382] | 0.241 [0.162, 0.328] | 0.469 [0.455, 0.481] | 0.452 [0.381, 0.525] |
| gen_24_P0_correct_cfg4.5 | 55.956 [41.234, 73.536] | 31.350 [23.651, 39.816] | 3.117 [2.130, 4.328] | 0.812 [0.607, 1.040] | 0.647 [0.504, 0.805] | 0.421 [0.393, 0.447] | 0.654 [0.595, 0.704] |
| gen_24_J3_correct_cfg4.5 | 57.730 [39.713, 79.465] | 27.306 [20.818, 34.237] | 3.096 [1.973, 4.524] | 0.694 [0.503, 0.956] | 0.627 [0.472, 0.823] | 0.434 [0.411, 0.456] | 0.660 [0.598, 0.717] |
| gen_24_released_correct_cfg1 | 46.232 [27.786, 69.330] | 25.871 [16.141, 40.385] | 2.671 [1.618, 4.011] | 0.448 [0.288, 0.626] | 0.474 [0.341, 0.632] | 0.447 [0.420, 0.471] | 0.493 [0.415, 0.568] |
| gen_24_released_correct_cfg4.5 | 67.448 [47.130, 92.023] | 33.964 [25.344, 43.266] | 3.592 [2.344, 5.317] | 0.676 [0.445, 0.954] | 0.730 [0.542, 0.954] | 0.432 [0.402, 0.459] | 0.699 [0.642, 0.748] |

Intervals are source bootstrap 95% CIs. Event error matches onset/release events of a fixed-geometry height proxy to supplied states, with 0.5 s penalty for unmatched events. This is not independent annotation. The 10% movement warning is a screening margin. Source-paired effects and disjoint 40-source confirmation are in paired_effects.json and confirmation_new40.json.
Re-inferred sticking speed and state reassignment are reported separately in motion_summary.json. The J3–P0 comparison is a checkpoint contrast, and cannot isolate one training term. Changed plans may be incompatible with the recorded motion. CFG changes text extrapolation under the native sampler. A difference between generated and reference motion also includes differences in intent and stochasticity.

## Disjoint confirmation

The 40 sources outside the diagnostic panel provide the independent source check. Each setting uses one matched draw.
| Setting | Stick cm/s | Root travel m | Swing m/s | Text cosine |
|---|---:|---:|---:|---:|
| gen_64_P0_correct_cfg1 | 43.563 [31.693, 57.666] | 2.368 [1.805, 2.997] | 0.609 [0.459, 0.782] | 0.570 [0.506, 0.632] |
| gen_64_J3_correct_cfg1 | 19.681 [14.147, 26.522] | 1.072 [0.859, 1.307] | 0.305 [0.213, 0.406] | 0.493 [0.411, 0.572] |
| gen_64_P0_correct_cfg4.5 | 71.736 [54.018, 93.607] | 3.522 [2.653, 4.518] | 1.032 [0.749, 1.351] | 0.644 [0.592, 0.695] |
| gen_64_J3_correct_cfg4.5 | 63.865 [50.613, 79.233] | 2.904 [2.325, 3.578] | 0.826 [0.659, 1.009] | 0.642 [0.592, 0.688] |
J3 minus P0 at CFG1 changes sticking speed by -23.882 [-34.468, -14.783] cm/s and root travel by -1.296 [-1.780, -0.857] m.

## Contact execution controls

| Model / supplied plan | Proxy contact F1 | Event error s | Reassigned fraction | Re-inferred stick cm/s |
|---|---:|---:|---:|---:|
| P0 / correct | 0.777 [0.669, 0.869] | 0.419 [0.390, 0.449] | 0.459 [0.363, 0.556] | 7.540 [6.847, 8.273] |
| P0 / shifted | 0.771 [0.665, 0.867] | 0.420 [0.386, 0.453] | 0.478 [0.386, 0.569] | 7.699 [6.944, 8.546] |
| P0 / manual | 0.745 [0.649, 0.836] | 0.485 [0.476, 0.492] | 0.658 [0.539, 0.756] | 8.358 [7.578, 9.034] |
| P0 / prior | 0.829 [0.753, 0.891] | 0.457 [0.438, 0.473] | 0.508 [0.440, 0.570] | 7.433 [6.888, 7.977] |
| P0 / shuffled | 0.778 [0.679, 0.865] | 0.469 [0.454, 0.481] | 0.506 [0.405, 0.602] | 7.704 [6.966, 8.435] |
| P0 / absent | 0.759 [0.660, 0.851] | 0.448 [0.423, 0.471] | 0.567 [0.484, 0.651] | 7.942 [7.231, 8.568] |
| J3 / correct | 0.772 [0.674, 0.859] | 0.469 [0.455, 0.481] | 0.473 [0.364, 0.591] | 5.383 [4.719, 6.088] |
| J3 / shifted | 0.762 [0.651, 0.858] | 0.467 [0.453, 0.481] | 0.483 [0.377, 0.595] | 5.439 [4.756, 6.150] |
| J3 / manual | 0.746 [0.650, 0.833] | 0.486 [0.475, 0.496] | 0.714 [0.582, 0.820] | 5.652 [4.975, 6.337] |
| J3 / prior | 0.820 [0.733, 0.890] | 0.481 [0.471, 0.490] | 0.434 [0.374, 0.495] | 5.327 [4.717, 5.973] |
| J3 / shuffled | 0.762 [0.660, 0.853] | 0.483 [0.477, 0.489] | 0.488 [0.383, 0.598] | 5.302 [4.650, 5.992] |
| J3 / absent | 0.767 [0.667, 0.858] | 0.471 [0.457, 0.483] | 0.487 [0.379, 0.598] | 5.779 [5.093, 6.480] |
Plans differ across rows, so fixed-state speed denominators also differ. Re-inference can select low-speed intervals and conceal violations. The planar standing and sliding templates have constructive feasibility checks in plan_contracts.json; other manual templates remain heuristic.

## Native reverse trace

Sticking speed is in cm/s on seven matched sources per trace. Clean estimates retain committed MAR tokens. Each trace uses its own native trajectory and random stream.
| Model | MAR0 t49 | MAR0 t0 | MAR8 t25 | MAR17 t0 | Final |
|---|---:|---:|---:|---:|---:|
| P0 | 25.621 [5.956, 56.865] | 55.094 [37.836, 82.124] | 37.775 [16.266, 69.570] | 35.971 [16.447, 64.995] | 35.971 [16.447, 64.995] |
| J3 | 4.505 [3.437, 5.604] | 5.164 [4.422, 5.853] | 14.682 [4.160, 33.117] | 15.310 [4.742, 34.486] | 15.310 [4.742, 34.486] |

On 24 sources, AE minus recorded sticking speed is 1.419 [0.990, 1.893] cm/s. This is a paired intrinsic reconstruction difference.

## Physical probability screens

The following table reports pooled standardized mean and SD on the same trace sources. Each entry is mean / SD. Signed components use Gaussian targets. Horizontal magnitudes use the Rayleigh distribution induced by two isotropic Gaussian components. Coverage, tails, NLL, episode dispersion and quantiles are in physical_distributions.json.

| Residual | Recorded | AE | Teacher t25 | Reverse MAR8 t25 xstart | Final CFG1 | First screen divergence* |
|---|---:|---:|---:|---:|---:|---|
| air_height | 0.26 / 1.59 | 0.23 / 1.59 | 0.03 / 1.45 | -0.83 / 0.93 | -0.68 / 1.13 | recorded_24_tracepanel |
| contact_height | 0.12 / 0.79 | 0.07 / 0.78 | 0.22 / 0.76 | 0.40 / 1.35 | 0.43 / 1.49 | recorded_24_tracepanel |
| flat_pitch | -0.05 / 0.65 | -0.06 / 0.65 | -0.18 / 0.88 | -0.67 / 2.08 | -0.38 / 1.89 | recorded_24_tracepanel |
| other_pitch | -0.49 / 1.68 | -0.48 / 1.67 | -0.36 / 1.21 | -0.60 / 0.98 | -0.49 / 1.02 | recorded_24_tracepanel |
| stick_vx | 0.02 / 0.54 | 0.02 / 0.77 | -0.00 / 2.84 | -0.11 / 6.08 | 0.11 / 5.34 | recorded_24_tracepanel |
| stick_vz | -0.00 / 0.58 | -0.00 / 1.08 | -0.10 / 3.98 | -0.37 / 8.91 | 1.16 / 8.21 | recorded_24_tracepanel |
| slide_vx | 0.08 / 0.91 | 0.11 / 0.93 | 0.12 / 1.58 | -0.51 / 4.21 | -0.11 / 3.51 | teacher_P0_t25_tracepanel |
| slide_vz | 0.15 / 0.95 | 0.19 / 0.99 | 0.05 / 2.22 | 0.66 / 4.71 | 1.60 / 5.55 | teacher_P0_t25_tracepanel |
| free_vx | -0.10 / 2.47 | -0.10 / 2.47 | -0.01 / 2.48 | -0.02 / 1.76 | -0.17 / 2.36 | recorded_24_tracepanel |
| free_vz | 0.19 / 4.04 | 0.19 / 4.04 | -0.01 / 3.21 | 0.75 / 2.83 | 0.23 / 2.44 | recorded_24_tracepanel |
| stick_speed | -1.22 / 0.99 | -0.90 / 1.75 | 3.79 / 4.81 | 5.37 / 14.78 | 4.38 / 13.68 | recorded_24_tracepanel |
| slide_speed | -0.13 / 0.96 | -0.06 / 1.00 | 1.49 / 2.41 | 3.76 / 7.89 | 3.50 / 8.78 | teacher_P0_t25_tracepanel |
| free_speed | 3.76 / 4.48 | 3.78 / 4.48 | 2.91 / 3.88 | 1.40 / 4.02 | 1.10 / 4.23 | recorded_24_tracepanel |

*Exploratory screen uses |standardized mean| >0.5 or SD outside 0.8–1.2. It was selected for summarization after data collection and has no scientific acceptance status. Coverage and tails must be inspected alongside it. The reverse column is a hybrid clean estimate at a real native sampling step, with previously committed tokens retained. Stages are not a unique causal decomposition. The trace panel has seven sources.
Penetration is measured geometrically. No penetration likelihood is active in the evaluated P3 configuration. Physical residual figures show empirical density, Q–Q and ECDF against target curves. A mismatch at recorded motion can arise from geometry, floor reference, noise or likelihood specification.

## Component verdicts

| Component | Verdict | Evidence and scope |
|---|---|---|
| G1 | PARTIAL | Posterior anatomy is mostly within simple bounds; no independent real-foot geometry labels. Synthetic known-support recovery is a separate identifiable contract. |
| G2 | FAIL | Prior 95% ellipsoid contains 39.4% of posterior draws; raw KL 25.114 [15.835, 37.108] nats/foot. This screens prior agreement with inferred geometry. |
| G3 | PARTIAL | Refined planted and airborne fixtures recover intended states; sliding and roll are ambiguous. Independent seven-state annotations are unavailable; binary cross-domain loading is screened separately below. |
| G4 | PARTIAL | Correct text improves posterior-path score by 0.012 [0.006, 0.018] nats/frame. Scores use model-derived paths. |
| G5 | PARTIAL | At t=49 full mask, shifted-minus-correct MSE P0 0.00545 [0.00175, 0.00976], J3 0.00153 [0.00011, 0.00407]. |
| G6 | FAIL | Fixed-plan P0/J3 CFG1 sticking speeds 40.859 [24.816, 62.931] / 23.260 [13.421, 36.335] cm/s. Timing uses a geometric proxy and heuristic geometry. Event errors exceed the provisional 0.1 s screen; independent contact truth is unavailable. |
| G7 | PARTIAL | Individual residual screens follow below. The virtual likelihood does not require equality of generated marginal distributions. |
| G8 | FAIL | CFG1 root travel P0/J3 2.612 [1.604, 3.986] / 1.253 [0.740, 1.832] m. J3 fails the 10% movement-preservation screen versus P0 at CFG1. Semantic cosine is a proxy; independent quality judgments are unavailable. |

## Failure attribution matrix

| Component | Mechanism and evidence | Confidence | Smallest justified next action |
|---|---|---|---|
| Geometry prior | Mean/covariance disagreement with inferred posterior; matched log-partition control favors posterior geometry. | Moderate for disagreement, low for anatomical cause | Obtain independent foot geometry or calibrated surface measurements. |
| Geometry posterior | Synthetic support inversion has rank two; encoder is sensitive to vertical offsets. Real anatomy and ground reference are confounded. | Low for real accuracy | Validate on repeated calibrated foot observations. |
| Contact posterior | Full-chain synthetic slide accuracy is lower than edge-only; the prior is deliberately standing text in this control. | Moderate in fixture | Repeat with independently labeled sliding intervals and matched text. |
| Contact prior | Positive text score and stationary-control advantage coexist with category duration and bilateral discrepancies. | Moderate for score, low for timing truth | Validate event timing on independent labels. |
| Denoiser / conditioning | Correct-plan teacher advantage is stronger in P0 at high noise. Phase and unilateral interventions localize signal transmission. | Moderate for paired inputs | Use feasible independent plans to test semantic execution. |
| Native generation | Fixed-plan sticking errors and motion changes persist; CFG increases error on matched samples. | High for measured contrast, limited for cause | Compare motion-preserving adherence on independent contact annotations. |
| Representation / likelihood | AE and recorded residuals are separately measured. Virtual targets can disagree before generation. | Moderate for measured floor, low for a defect | Calibrate observation geometry and tolerances on independent measurements. |

## Limitations

No independent seven-state labels or ground-truth anatomy are available for the HumanML panel. The separate UnderPressure screen uses approximate cross-domain landmarks and binary loading labels. Text cosine is an embedding proxy. Checkpoint differences bundle training changes. Geometry posterior and path scores share model assumptions. The 40-source disjoint confirmation is small per category. Source bootstrap intervals do not cover training-seed uncertainty. Physical target distributions need not be generated marginals. No production behavior, checkpoints or training were changed.

## Artifacts

Large arrays, per-motion residual CSV and videos are under /disk3/jaehoon/component_validation_pipeline_20261219. Video checksums and selection rules are in video_index/index.json and video_index/contrasts.json. Compact metrics, figures, manifests and scripts are committed here.

## Targeted component and stage interventions

All intervals below are 95% bootstrap intervals over source motions unless noted. The 40-source panel excludes the 24 diagnostic sources.

### Context and reverse process

The native49 contrast changes visible reference versus generated context during native sampling. The q25 versus Gaussian25 contrast changes initialization at the same starting timestep with a fixed context; q25 is a forward-noised reference proxy. The full-mask contrast compares direct clean prediction with actual reverse sampling from that same q25 state. These effects are not additive. Negative reference-minus-generated means lower sticking speed with reference context.

| Panel/model | Native reference − generated (cm/s) | q25 − Gaussian25, reference (cm/s) | Full-mask reverse − direct (cm/s) | Native reference − generated root travel (m) |
|---|---:|---:|---:|---:|
| diagnostic P0 | -16.74 [-30.89, -5.41] | -4.98 [-6.55, -3.83] | 9.62 [7.84, 11.45] | 0.37 [-0.20, 0.96] |
| diagnostic J3 | -5.67 [-20.47, 4.41] | -3.17 [-4.58, -2.13] | 1.95 [1.08, 2.93] | 1.55 [0.97, 2.23] |
| new40 P0 | -14.26 [-22.49, -6.89] | -6.01 [-7.35, -4.70] | 10.90 [9.61, 12.23] | 0.28 [-0.16, 0.73] |
| new40 J3 | 1.41 [-9.32, 10.02] | -4.57 [-5.86, -3.32] | 2.62 [1.82, 3.45] | 1.47 [0.94, 2.04] |

Reference context reduces P0 native sticking error on both panels. The J3 context contrast is uncertain and its root travel changes. Reverse sampling worsens the full-mask q25 sticking metric for both models. The q/Gaussian comparison mixes reference information with initialization distribution and does not establish exposure bias.

### Feasible plan execution

Constant neutral text, geometry and noise are matched. Plans have constructive planar foot trajectories; whole-body feasibility is unverified. Timing is the early-minus-late left-foot height response to early versus late hops. Lateral response is the left-minus-right early height contrast for unilateral versus bilateral hops. Positive timing/lateral values indicate the requested direction.

| Panel/model | Timing (m) | Lateral (m) | Slide − stick root travel (m) | Stick speed (cm/s) |
|---|---:|---:|---:|---:|
| diagnostic P0 | 0.0153 [0.0106, 0.0204] | -0.0011 [-0.0052, 0.0018] | 2.01 [1.50, 2.53] | 10.18 [6.70, 14.38] |
| diagnostic J3 | 0.0019 [0.0015, 0.0024] | 0.0000 [-0.0001, 0.0002] | 0.76 [0.49, 1.08] | 8.36 [4.32, 13.63] |
| new40 P0 | 0.0204 [0.0089, 0.0348] | -0.0044 [-0.0093, -0.0004] | 1.83 [1.37, 2.33] | 11.98 [9.20, 14.96] |
| new40 J3 | 0.0031 [0.0014, 0.0057] | -0.0002 [-0.0008, 0.0003] | 0.34 [0.22, 0.46] | 11.47 [7.89, 15.56] |

The constructed hop has mean airborne height 0.147 m in the seven-frame window. The ideal timing contrast is 0.294 m and lateral contrast 0.147 m. These are planar-foot reference values, with whole-body feasibility unverified. Sliding permits movement and does not require a prescribed speed.

### Independent binary loading screen

UnderPressure is an InterDigital product. See Mourot et al. (2022), https://doi.org/10.1111/cgf.14635, and the source license. Official S8–S10 held-out insole labels were evaluated on 90 existing windows from 66 sequences. Approximate Xsens-to-HumanML ankle/toe mapping and coarse text limit transfer. Binary loading cannot validate seven-state semantics. Sequence-level bootstrap intervals do not account for having only three subjects.

| Method | F1 | Brier | Log loss |
|---|---:|---:|---:|
| full | 0.82 [0.78, 0.87] | 0.16 [0.13, 0.19] | 1.38 [0.94, 1.83] |
| physical_only | 0.77 [0.73, 0.81] | 0.20 [0.18, 0.23] | 1.34 [0.93, 1.76] |
| prior_only | 0.75 [0.73, 0.78] | 0.31 [0.29, 0.34] | 0.94 [0.87, 1.02] |

full_minus_physical_only F1: 0.05 [0.04, 0.06]; Brier: -0.04 [-0.05, -0.03].

full_minus_prior_only F1: 0.07 [0.02, 0.12]; Brier: -0.15 [-0.19, -0.11].

The full chain improves binary F1 and Brier over the prior-only control, while log loss can be worse. This is a cross-domain screen, not independent validation of stick/slide or anatomical states.

### Identifiability and contact evidence

Synthetic known anatomy, 128 fixtures: all support points identifiable in 62.50 [54.69, 71.09]% of fixtures. Encoder error 0.22 [0.21, 0.23] geometry units versus anatomical-mean error 0.03 [0.03, 0.03]. Linear inversion error on identifiable fixtures 1.99e-06. The encoder sees ankle/toe observations without support identities, and real anatomical accuracy remains unknown.

Geometry posterior between-mean SD / within RMS SD: 0.227 / 0.066. Prior: 0.080 / 0.114. Weak invalid sample fraction: 7.92 [6.98, 8.82]%. Prompt contrasts are reported in geometry_prior_controls.json.

The 64-source composite posterior-path versus shifted-path score advantage is 110.77 [83.63, 141.69] nats/frame. It is model-relative, not independent ground truth. Halving velocity SD changes log partition by -7.83 [-10.39, -5.49] nats/frame; doubling changes it by 1.10 [0.50, 1.75]. Different SDs change normalizers and density units.

Base composite log partition per scalar physical observation is -0.26 [-0.77, 0.21] nats. Expected frame and velocity log densities per scalar are 0.10 [-0.63, 0.71] and -0.47 [-0.97, -0.01]. These densities depend on measurement units.

| Prompt | Left contact | Right contact | Bilateral alternation | Air episodes |
|---|---:|---:|---:|---:|
| A person stands still. | 0.95 | 0.92 | 0.13 | 0.03 |
| A person walks forward. | 0.82 | 0.79 | 0.31 | 1.22 |
| A person runs forward. | 0.88 | 0.82 | 0.26 | 0.75 |
| A person stands on their left leg. | 0.93 | 0.93 | 0.14 | 0.16 |
| A person stands on their right leg. | 0.94 | 0.91 | 0.15 | 0.03 |
| A person jumps once and lands. | 0.83 | 0.77 | 0.31 | 1.31 |
| A person jumps repeatedly. | 0.83 | 0.74 | 0.35 | 1.38 |
| A person slides across the floor. | 0.93 | 0.82 | 0.23 | 0.22 |

Walking bilateral alternation is 0.315, versus 0.313 after independent right-foot time shuffling. Left-leg and right-leg prompts yield left/right contact fractions 0.925/0.925 and 0.945/0.905. The prior samples feet independently conditional on text and geometry, limiting explicit joint phase control. These prompt tests have no independent action labels.

### J3 matched physical trace

Standardized mean / SD on the same trace sources. The reverse column is a clean estimate with committed tokens retained. This screen is descriptive of virtual observation targets.

| Residual | Recorded | AE | Teacher t25 | Reverse clean | Final |
|---|---:|---:|---:|---:|---:|
| air_height | 0.26 / 1.59 | 0.23 / 1.59 | -1.47 / 0.36 | -1.61 / 0.50 | -1.64 / 0.45 |
| contact_height | 0.12 / 0.79 | 0.07 / 0.78 | 0.26 / 0.44 | -0.22 / 0.57 | -0.27 / 0.59 |
| flat_pitch | -0.05 / 0.65 | -0.06 / 0.65 | 0.23 / 0.50 | -0.15 / 1.07 | -0.13 / 1.13 |
| other_pitch | -0.49 / 1.68 | -0.48 / 1.67 | 0.40 / 0.09 | 0.08 / 0.46 | 0.07 / 0.49 |
| stick_vx | 0.02 / 0.54 | 0.02 / 0.77 | -0.02 / 0.43 | 0.54 / 5.21 | 0.59 / 5.52 |
| stick_vz | -0.00 / 0.58 | -0.00 / 1.08 | -0.47 / 0.54 | -0.08 / 3.55 | 0.05 / 3.57 |
| slide_vx | 0.08 / 0.91 | 0.11 / 0.93 | -0.07 / 0.16 | 0.51 / 2.85 | 0.54 / 3.14 |
| slide_vz | 0.15 / 0.95 | 0.19 / 0.99 | -0.06 / 0.17 | 0.04 / 1.43 | 0.11 / 1.52 |
| free_vx | -0.10 / 2.47 | -0.10 / 2.47 | -0.02 / 0.06 | 0.13 / 0.83 | 0.16 / 0.94 |
| free_vz | 0.19 / 4.04 | 0.19 / 4.04 | -0.01 / 0.08 | 0.09 / 0.77 | 0.10 / 0.78 |
| stick_speed | -1.22 / 0.99 | -0.90 / 1.75 | -0.85 / 0.70 | 0.59 / 9.34 | 0.69 / 9.74 |
| slide_speed | -0.13 / 0.96 | -0.06 / 1.00 | -1.61 / 0.23 | -0.39 / 4.69 | -0.20 / 5.11 |
| free_speed | 3.76 / 4.48 | 3.78 / 4.48 | -1.78 / 0.08 | -1.24 / 1.61 | -1.18 / 1.75 |

Synthetic contact controls isolate frame/edge/prior effects in contact_identifiability.json. Prior coherence tests compare 32 draws per prompt and geometry perturbation; pooled occupancy alone cannot establish timing or laterality. See prior_coherence.json for event and bilateral statistics.
