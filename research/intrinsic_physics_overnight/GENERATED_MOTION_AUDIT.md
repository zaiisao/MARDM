# Generated-motion audit: sustained motion, high-frequency velocity and articulation

## Scope

This is a new offline audit of the **actual diffusion-generated world-coordinate arrays** preserved on the research server. It compares the intrinsic update-1,000 `c_PIDM=0.001` arm to its reconstruction-only control, and the historical Native update-1,000 `c_PIDM=0.01` arm to its control. It does not use AE reconstruction clips or rerun a model.

The requested file named `audit.py` was not present in the checkout or available attachments, so the new reproducible implementation is [`generated_motion_audit.py`](generated_motion_audit.py). It uses the same physical world arrays saved by the generation evaluators. `render_generated_pairs.py` makes the matched videos. Inputs, hashes, metrics and source definitions are under [`results/generated_motion_audit/`](results/generated_motion_audit/).

Both A/B pairs have identical prompts, lengths, contact states and geometry. Eight paired prompts are the resampling unit; the intervals below use 10,000 paired prompt bootstrap resamples (seed 3407) and do not account for training-seed variability.

## Definitions and ground-truth comparison

Positions are in metres and sampled at 20 Hz. Root speed is horizontal pelvis speed. Velocity is split with a five-frame (0.25 s) moving average: the low-pass velocity provides the sustained component and the residual provides the high-frequency component. The reported component RMS values are computed over velocity vectors. Root-relative articulation speed is the mean 3D speed of the 21 non-root joints after subtracting pelvis translation. Root-relative joint range of motion (ROM) is the mean across joints of the 3D norm of the per-axis 95th-minus-5th percentile range.

Ground-truth distributions use HumanML3D validation motions from the same 67-channel unnormalized native RIC slice used by these generators. Captions assign each motion to broad semantic cohorts (walk, run, turn/circle, stand/upper-body, jump, dance, backward walk, lateral slide); cohorts can overlap and the lateral-slide cohort is small. The comparison is distributional, not a claim that a validation clip is the exact motion described by a generated prompt. Full clip rows, counts and p10/median/p90 values are provided in `ground_truth_validation.csv` and `ground_truth_cohort_summary.csv`. Prompt-level generated rows carry their cohort reference quantiles.

## Absolute matched results

| Comparison / metric | Control | Physics | Paired difference (95% prompt bootstrap CI) | Relative change |
|---|---:|---:|---:|---:|
| Intrinsic: mean root speed (m/s) | 0.292 | 0.213 | −0.079 [−0.112, −0.042] | −27.1% |
| Intrinsic: sustained root RMS (m/s) | 0.285 | 0.222 | −0.063 [−0.091, −0.036] | −22.2% |
| Intrinsic: high-frequency root RMS (m/s) | 0.082 | 0.042 | −0.040 [−0.059, −0.024] | −48.5% |
| Intrinsic: root high-frequency energy fraction | 0.107 | 0.057 | −0.051 [−0.085, −0.029] | −47.0% |
| Intrinsic: path travel (m) | 1.628 | 1.162 | −0.466 [−0.654, −0.254] | −28.6% |
| Intrinsic: endpoint displacement (m) | 0.397 | 0.593 | +0.196 [−0.024, +0.431] | +49.3% |
| Intrinsic: root-relative articulation speed (m/s) | 0.467 | 0.317 | −0.150 [−0.170, −0.135] | −32.1% |
| Intrinsic: sustained articulation RMS (m/s) | 0.467 | 0.322 | −0.145 [−0.161, −0.131] | −31.1% |
| Intrinsic: high-frequency articulation RMS (m/s) | 0.188 | 0.117 | −0.071 [−0.082, −0.060] | −37.5% |
| Intrinsic: mean root-relative joint ROM (m) | 0.435 | 0.382 | −0.053 [−0.087, −0.024] | −12.2% |
| Native: mean root speed (m/s) | 0.276 | 0.155 | −0.121 [−0.153, −0.091] | −44.0% |
| Native: sustained root RMS (m/s) | 0.291 | 0.158 | −0.133 [−0.171, −0.098] | −45.6% |
| Native: high-frequency root RMS (m/s) | 0.058 | 0.043 | −0.015 [−0.018, −0.012] | −26.0% |
| Native: root high-frequency energy fraction | 0.068 | 0.115 | +0.047 [+0.026, +0.068] | +69.9% |
| Native: path travel (m) | 1.524 | 0.866 | −0.658 [−0.823, −0.498] | −43.2% |
| Native: endpoint displacement (m) | 0.849 | 0.255 | −0.594 [−0.768, −0.462] | −70.0% |
| Native: root-relative articulation speed (m/s) | 0.391 | 0.288 | −0.103 [−0.127, −0.079] | −26.3% |
| Native: sustained articulation RMS (m/s) | 0.358 | 0.281 | −0.076 [−0.101, −0.051] | −21.3% |
| Native: high-frequency articulation RMS (m/s) | 0.160 | 0.110 | −0.050 [−0.062, −0.037] | −31.0% |
| Native: mean root-relative joint ROM (m) | 0.243 | 0.197 | −0.046 [−0.063, −0.029] | −18.9% |

Per-joint ROM values and all prompt-level metrics are in `per_joint_rom.csv` and `per_prompt.csv`; the full absolute paired intervals are in `paired_differences.csv`. `generated_vs_ground_truth_distributions.png` compares prompt-level values with their validation caption-cohort distributions.

## Ground-truth distribution context

For the run cohort (74 validation clips), horizontal root-speed median is 0.762 m/s (p10–p90 0.135–3.229), sustained-root RMS median 1.031 m/s (0.118–3.238), high-frequency root RMS median 0.052 m/s (0.026–0.114), articulation-speed median 0.502 m/s (0.291–1.100), and mean root-relative ROM median 0.379 m (0.214–0.579). For the walk cohort (392 clips), corresponding medians are 0.549 m/s (0.242–0.854), 0.670 m/s (0.333–0.990), 0.024 m/s (0.013–0.042), 0.300 m/s (0.187–0.466), and 0.390 m (0.221–0.511).

These distributions expose two different interpretations. For the intrinsic run prompt, horizontal high-frequency root RMS is 0.130 m/s in control and 0.081 m/s with physics; the latter moves inside the run cohort p10–p90 range and closer to its median. For the intrinsic walk prompt, high-frequency RMS falls from 0.053 to 0.024 m/s, moving from above the walk cohort p90 to its median. But walk root-speed means are 0.216 and 0.148 m/s, both below the walk cohort p10 of 0.242 m/s, so the physics arm moves sustained locomotion farther below the cohort. The same change therefore removes excess high-frequency movement and also reduces already-low walking speed. Cohort comparisons remain descriptive and broad; they cannot identify intended motion for a specific seed.

## Interpretation

The intrinsic arm removes high-frequency root velocity more strongly in relative terms than sustained root velocity (−48% versus −22%), and the proportion of horizontal root-velocity energy in the high-frequency residual roughly halves. That supports a meaningful jitter/rapid-correction cleanup component. It also reduces sustained articulation speed by 31% and mean joint ROM by 12%, so this is not solely high-frequency cleanup. Path travel falls 29%, while endpoint displacement rises by 49% on average; its paired interval includes zero. Less looping or backtracking is plausible, but not established. Prompt-level distributions show both improvements toward and departures from broad GT ranges.

The Native `c=0.01` arm behaves differently: root speed and sustained root RMS fall about 44–46%, while absolute high-frequency RMS falls 26% and its share of horizontal velocity energy increases 70%. Endpoint displacement falls 70%, and root-relative ROM falls 19%. This is stronger evidence of locomotion and articulation suppression than selective jitter removal, although articulation high-frequency RMS also declines 31%. The earlier Native jerk reduction is compatible with smoothing, but this new decomposition shows that smoothing does not explain most of the root travel loss.

Both arms reduce articulation speed; intrinsic Motion67 does not eliminate the movement trade-off at this checkpoint. However, these are only eight generated prompts from one training seed. Broad validation caption cohorts do not represent exact prompt-conditioned intent. The appropriate conclusion is mixed: intrinsic `c=0.001` removes a substantial high-frequency component and may reduce circuitous path, while also reducing sustained articulation and some semantic movement; Native `c=0.01` loses substantially more sustained locomotion and endpoint travel. Individual animations and prompt rows should be reviewed before labeling a change desirable or undesirable.

## Synchronized generated-motion A/B videos

Each video uses the preserved diffusion outputs, synchronized frame-by-frame, common camera limits within the pair, and a ground plane. World height is mapped to the upright plot axis. In each foot close-up, a segment connects ankle to toe; circles mark ankles, triangles mark toes, blue is left, and orange is right.

### Intrinsic Motion67: control vs `c_PIDM=0.001`

- [Run](results/generated_motion_audit/animations/intrinsic_c001_prompt01_run_forward.mp4)
- [Stand and wave](results/generated_motion_audit/animations/intrinsic_c001_prompt03_stand_and_wave_arms.mp4)
- [Jump in place](results/generated_motion_audit/animations/intrinsic_c001_prompt04_jump_in_place.mp4)
- [Dance and side steps](results/generated_motion_audit/animations/intrinsic_c001_prompt05_dance_and_step_side_to_side.mp4)

### Native MARDM: control vs `c_PIDM=0.01`

- [Run](results/generated_motion_audit/animations/native_c01_prompt01_run_forward.mp4)
- [Stand and wave](results/generated_motion_audit/animations/native_c01_prompt03_stand_and_wave_arms.mp4)
- [Jump in place](results/generated_motion_audit/animations/native_c01_prompt04_jump_in_place.mp4)
- [Dance and side steps](results/generated_motion_audit/animations/native_c01_prompt05_dance_and_step_side_to_side.mp4)

## Limits

No exact ground-truth counterpart exists for a generated sample, so the GT comparison is a broad caption-cohort distribution. Caption grouping can be imperfect and cohort sizes are uneven. Bootstrap intervals resample eight prompts, not training seeds. Velocity filtering uses a fixed 0.25 s moving average; other cutoffs may divide sustained and high-frequency movement differently. These outputs cannot alone determine semantic correctness or user preference.
