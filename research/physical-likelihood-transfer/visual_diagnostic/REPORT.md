# CFG 1 visual and absolute physical compliance diagnostic

## Main result

J3 at CFG 1 is substantially better than P0 at CFG 1 under the shared J3 physical likelihood, yet absolute sticking remains poor. Across the 64-motion panel, **54.9% of prescribed persistent-sticking observations exceed 5 cm/s**, **29.8% exceed 10 cm/s**, and **15.7% exceed 20 cm/s** under teacher-conditioned generation. In text-prior deployment the corresponding fractions are **55.0%, 28.5%, and 14.5%**. The 5 cm/s cutoff is illustrative, not a formal acceptance criterion. J3’s text-prior sticking speed is 19.2 cm/s mean, 36.4 cm/s RMS, 85.5 cm/s p95.

J3 CFG 1 also moves substantially less than the recorded references on average. In the teacher-conditioned comparison, root speed is 0.161 versus 0.308 m/s and root-relative joint velocity RMS is 0.141 versus 0.306 m/s. The mean sticking speed remains about 5.4 times the recorded value. Root–foot velocity cancellation is 0.476 versus 0.836 for recorded motion, so the results do not show improved root-foot coordination. Reduced velocities coincide with lower physical NLL, but slipping is not resolved.

## Experimental procedure

We reused the saved 64-motion transfer results for all absolute tables, distributions, paired calibration comparisons and category summaries. Twelve examples were selected from the text-prior CFG 1 results using panel-level scores, then only those examples were reproduced for visualization. Each nonstationary category contributes the motion with the largest two-seed mean P0−J3 total physical NLL gain and, among the remaining motions, the motion with the largest J3 quadratic residual energy per valid observation. Panel indices 39 and 167 were included as required stationary cases. Selection metrics and reasons are in `selected_examples.json`.

All videos use text-prior geometry/contact samples from the verified J3 prior. For each case, one fixed geometry and contact sequence is supplied to P0/J3 at CFG 1 and 4.5, with identical initial MAR priorities and paired generation seed. Videos use seed slot 0. The actual reference E comes from the separately stored `validation_reference_panel_256.npz` (SHA-256 recorded in the selected manifest), never the archived generated-motion array. Recorded E shows only J3-inferred states, since its conditioning plan is unknown.

Generated motion states are prescribed-plan samples. MAP state, confidence, grounded probability, support speed and height are computed by the fitted J3 posterior/geometry. Support speed and height are shown for both the prescribed support point and the inferred MAP support point. Prescribed persistent sticking above 5 cm/s is flagged in red. The threshold is a visual guide. Every portrait video uses synchronized 20 fps playback, shared camera projection and scale, ground plane, paired full-body/foot close-ups, state-color timelines and a moving cursor.

## Absolute compliance tables

Tables show mean per-motion metrics after averaging seed slots within motion. Bracketed intervals are 95% bootstrap intervals resampling source motions. NLL includes the Gaussian normalization constants. Quadratic energy excludes them. The CSV/JSON files contain the complete tables and all intervals. Ground-truth and AE rows are scored using the same teacher-conditioned geometry/contact samples, allowing direct likelihood comparison. In the text-prior table they are repeated only as explicitly labeled teacher-plan reference anchors because no recorded motion has the generated sample’s text-prior contact plan.

### Teacher-conditioned sources

| Metric | Recorded ground truth | AE reconstruction | P0 CFG 1 | J3 CFG 1 | P0 CFG 4.5 | J3 CFG 4.5 |
|---|---:|---:|---:|---:|---:|---:|
| Sequence-summed total NLL, nats/sequence | -524.8 [-966.5, -70.1] | -513.9 [-932.9, -36.9] | 12233.2 [8361.7, 16575.8] | 4591.4 [2442.3, 7064.5] | 32515.5 [21345.4, 45707.5] | 30311.6 [21062.4, 41020.3] |
| Height NLL, nats/valid observation | -1.53 [-2.06, -0.88] | -1.53 [-2.07, -0.89] | -0.65 [-1.45, 0.28] | -1.46 [-1.98, -0.70] | 3.81 [0.83, 7.41] | 5.77 [1.76, 10.60] |
| Pitch NLL, nats/valid observation | -0.31 [-0.52, -0.08] | -0.31 [-0.52, -0.09] | 0.51 [0.19, 0.85] | -0.20 [-0.42, 0.04] | 1.38 [0.91, 1.83] | 1.26 [0.74, 1.81] |
| Velocity NLL, nats/valid observation | -0.19 [-1.01, 0.70] | -0.14 [-0.97, 0.71] | 45.93 [29.80, 64.76] | 25.13 [12.78, 39.82] | 114.81 [69.03, 179.77] | 97.83 [67.60, 131.68] |
| Total NLL, nats/valid observation | -1.01 [-1.67, -0.34] | -1.00 [-1.67, -0.27] | 22.79 [14.43, 32.74] | 11.67 [5.30, 19.05] | 59.76 [35.66, 90.93] | 52.25 [35.62, 71.15] |
| Height quadratic energy / observation | 2.13 [1.10, 3.42] | 2.11 [1.08, 3.35] | 3.87 [2.35, 5.61] | 2.27 [1.25, 3.73] | 12.80 [6.87, 19.98] | 16.72 [8.52, 26.76] |
| Pitch quadratic energy / observation | 1.21 [0.93, 1.53] | 1.20 [0.92, 1.52] | 2.85 [2.26, 3.49] | 1.43 [1.05, 1.84] | 4.58 [3.73, 5.44] | 4.35 [3.44, 5.40] |
| Velocity quadratic energy / observation | 4.68 [3.35, 6.19] | 4.77 [3.45, 6.25] | 96.91 [64.45, 133.69] | 55.31 [31.23, 86.21] | 234.67 [141.78, 357.03] | 200.71 [141.27, 269.85] |
| Sticking speed mean, cm/s | 3.7 [3.2, 4.3] | 4.3 [3.7, 4.9] | 34.4 [27.5, 41.7] | 20.2 [15.6, 25.4] | 61.2 [49.1, 73.9] | 59.3 [49.1, 70.1] |
| Sticking speed RMS, cm/s | 4.9 [4.3, 5.5] | 5.5 [4.8, 6.1] | 58.2 [47.0, 70.3] | 37.5 [28.6, 47.7] | 91.3 [74.2, 110.1] | 89.2 [74.3, 105.7] |
| Sticking speed median, cm/s | 2.9 [2.4, 3.4] | 3.4 [2.9, 3.9] | 15.4 [12.0, 20.3] | 7.6 [6.5, 8.9] | 35.1 [27.8, 44.0] | 32.9 [26.9, 39.0] |
| Sticking speed p90, cm/s | 7.8 [6.8, 8.8] | 8.6 [7.5, 9.7] | 97.5 [76.0, 121.3] | 59.2 [42.2, 78.6] | 154.2 [123.0, 188.3] | 151.4 [123.1, 180.1] |
| Sticking speed p95, cm/s | 9.7 [8.5, 10.8] | 10.6 [9.3, 11.8] | 134.4 [106.0, 164.0] | 87.5 [64.4, 113.1] | 200.4 [161.5, 241.3] | 199.4 [163.2, 236.5] |
| Sticking observations >2 cm/s, % | 53.6 [46.2, 60.8] | 60.8 [53.0, 67.9] | 92.8 [90.6, 94.8] | 86.5 [83.7, 89.1] | 97.5 [96.4, 98.4] | 97.7 [96.7, 98.5] |
| Sticking observations >5 cm/s, % | 27.7 [22.4, 33.2] | 31.3 [25.5, 37.1] | 73.0 [67.3, 78.5] | 54.9 [48.8, 60.8] | 87.8 [83.5, 91.6] | 89.0 [85.2, 92.4] |
| Sticking observations >10 cm/s, % | 9.1 [7.0, 11.4] | 10.7 [8.2, 13.5] | 51.1 [44.7, 57.1] | 29.8 [24.5, 35.2] | 72.4 [65.6, 78.4] | 73.6 [67.3, 79.4] |
| Sticking observations >20 cm/s, % | 0.2 [0.1, 0.3] | 0.8 [0.4, 1.2] | 29.9 [25.2, 34.7] | 15.7 [12.2, 19.3] | 52.7 [45.8, 59.8] | 54.1 [46.9, 61.0] |
| Sticking episode net displacement mean, cm | 1.07 [0.95, 1.20] | 1.61 [1.33, 1.95] | 18.14 [14.74, 21.64] | 10.50 [8.12, 13.40] | 28.14 [20.89, 37.62] | 27.91 [22.04, 34.73] |
| Cumulative sticking path per motion, cm | 32.0 [26.9, 37.1] | 37.0 [31.9, 42.3] | 283.5 [232.7, 334.7] | 150.1 [124.9, 177.3] | 515.9 [413.2, 620.7] | 511.3 [418.7, 615.6] |
| Support-point height during sticking, mm | -1.3 [-3.8, 1.3] | -2.4 [-4.9, 0.0] | 8.4 [3.8, 13.0] | -4.4 [-9.0, -0.3] | 25.7 [18.6, 33.2] | 31.1 [21.3, 42.4] |
| Support-point height RMS during sticking, mm | 15.8 [13.6, 18.2] | 16.0 [13.9, 18.4] | 36.1 [28.7, 44.4] | 25.9 [20.5, 32.7] | 63.9 [49.0, 81.2] | 72.2 [54.5, 92.6] |


### Teacher-conditioned movement diagnostics

| Metric | Recorded ground truth | AE reconstruction | P0 CFG 1 | J3 CFG 1 | P0 CFG 4.5 | J3 CFG 4.5 |
|---|---:|---:|---:|---:|---:|---:|
| Root mean speed, m/s | 0.308 [0.241, 0.380] | 0.308 [0.243, 0.380] | 0.296 [0.233, 0.367] | 0.161 [0.122, 0.206] | 0.432 [0.332, 0.544] | 0.377 [0.303, 0.459] |
| Root trajectory length, m | 2.33 [1.82, 2.88] | 2.33 [1.81, 2.89] | 2.18 [1.73, 2.66] | 1.08 [0.86, 1.30] | 3.15 [2.45, 3.92] | 2.84 [2.29, 3.44] |
| Root-relative joint velocity RMS, m/s | 0.306 [0.260, 0.358] | 0.305 [0.259, 0.357] | 0.228 [0.200, 0.256] | 0.141 [0.119, 0.164] | 0.371 [0.324, 0.420] | 0.377 [0.327, 0.433] |
| Low-frequency support drift, cm/s | 16.5 [12.9, 20.7] | 16.6 [13.1, 20.6] | 43.8 [34.5, 54.3] | 28.4 [21.8, 35.9] | 67.6 [52.8, 84.6] | 64.0 [52.0, 77.4] |
| High-frequency support jitter, cm | 4.4 [3.0, 6.0] | 4.4 [3.0, 6.0] | 5.5 [4.1, 7.0] | 3.8 [2.8, 5.1] | 7.3 [5.3, 9.7] | 7.0 [5.2, 9.2] |
| Root–foot velocity cancellation, higher means stronger cancellation | 0.836 [0.809, 0.860] | 0.759 [0.720, 0.795] | 0.556 [0.511, 0.599] | 0.476 [0.447, 0.504] | 0.516 [0.474, 0.558] | 0.485 [0.452, 0.521] |


### Text-prior deployment and teacher-plan reference anchors

| Metric | Recorded ground truth (teacher-plan reference anchor) | AE reconstruction (teacher-plan reference anchor) | P0 CFG 1 | J3 CFG 1 | P0 CFG 4.5 | J3 CFG 4.5 |
|---|---:|---:|---:|---:|---:|---:|
| Sequence-summed total NLL, nats/sequence | -524.8 [-957.4, -66.8] | -513.9 [-943.3, -65.0] | 13729.8 [9416.2, 18353.0] | 4402.9 [2374.0, 6780.6] | 37623.7 [25801.2, 50879.7] | 32477.4 [21967.3, 43850.4] |
| Height NLL, nats/valid observation | -1.53 [-2.06, -0.88] | -1.53 [-2.08, -0.91] | -0.25 [-1.44, 1.37] | -1.46 [-1.87, -0.84] | 7.38 [2.58, 13.34] | 6.92 [2.38, 12.38] |
| Pitch NLL, nats/valid observation | -0.31 [-0.52, -0.08] | -0.31 [-0.52, -0.09] | 1.26 [0.70, 1.90] | 0.17 [-0.20, 0.60] | 2.58 [1.92, 3.32] | 2.65 [1.77, 3.62] |
| Velocity NLL, nats/valid observation | -0.19 [-0.98, 0.71] | -0.14 [-0.95, 0.74] | 50.55 [32.24, 71.29] | 22.80 [12.09, 36.04] | 129.29 [80.21, 192.02] | 100.93 [68.89, 137.72] |
| Total NLL, nats/valid observation | -1.01 [-1.64, -0.34] | -1.00 [-1.64, -0.28] | 25.67 [16.68, 36.37] | 10.69 [5.31, 17.33] | 69.36 [43.30, 102.20] | 55.07 [38.43, 75.98] |
| Height quadratic energy / observation | 2.13 [1.09, 3.39] | 2.11 [1.07, 3.35] | 4.68 [2.33, 7.87] | 2.26 [1.47, 3.49] | 19.93 [10.05, 31.36] | 19.02 [10.22, 29.51] |
| Pitch quadratic energy / observation | 1.21 [0.93, 1.53] | 1.20 [0.92, 1.53] | 4.44 [3.33, 5.69] | 2.26 [1.55, 3.16] | 7.08 [5.66, 8.58] | 7.22 [5.45, 9.16] |
| Velocity quadratic energy / observation | 4.68 [3.39, 6.16] | 4.77 [3.40, 6.18] | 106.15 [70.50, 147.61] | 50.66 [29.61, 76.43] | 263.63 [164.05, 398.78] | 206.92 [142.96, 281.77] |
| Sticking speed mean, cm/s | 3.7 [3.2, 4.3] | 4.3 [3.7, 4.9] | 35.1 [28.5, 42.6] | 19.2 [15.0, 23.8] | 63.7 [52.1, 76.6] | 57.5 [47.6, 68.0] |
| Sticking speed RMS, cm/s | 4.9 [4.3, 5.5] | 5.5 [4.8, 6.1] | 61.5 [50.1, 74.2] | 36.4 [28.2, 45.8] | 96.7 [79.1, 115.6] | 87.2 [73.0, 102.7] |
| Sticking speed median, cm/s | 2.9 [2.4, 3.4] | 3.4 [2.9, 3.9] | 13.3 [11.5, 15.5] | 7.3 [6.3, 8.2] | 34.2 [27.5, 41.5] | 32.3 [26.4, 38.7] |
| Sticking speed p90, cm/s | 7.8 [6.8, 8.8] | 8.6 [7.5, 9.7] | 101.3 [78.0, 126.0] | 54.5 [39.9, 71.2] | 162.4 [129.0, 199.0] | 148.4 [122.2, 177.1] |
| Sticking speed p95, cm/s | 9.7 [8.5, 10.8] | 10.6 [9.3, 11.9] | 144.9 [116.2, 177.9] | 85.5 [63.5, 109.7] | 213.7 [174.1, 256.1] | 197.0 [161.7, 235.2] |
| Sticking observations >2 cm/s, % | 53.6 [46.3, 61.2] | 60.8 [53.4, 67.9] | 93.9 [92.1, 95.4] | 87.1 [84.6, 89.6] | 97.9 [97.0, 98.6] | 97.9 [96.9, 98.6] |
| Sticking observations >5 cm/s, % | 27.7 [22.5, 33.0] | 31.3 [25.6, 37.3] | 75.0 [69.8, 79.7] | 55.0 [48.9, 60.7] | 89.6 [86.0, 92.8] | 89.6 [86.1, 92.6] |
| Sticking observations >10 cm/s, % | 9.1 [6.9, 11.4] | 10.7 [8.2, 13.4] | 51.5 [45.4, 57.3] | 28.5 [23.4, 33.8] | 75.4 [69.1, 81.1] | 74.6 [68.5, 80.1] |
| Sticking observations >20 cm/s, % | 0.2 [0.1, 0.3] | 0.8 [0.4, 1.2] | 29.6 [25.0, 34.0] | 14.5 [11.5, 17.7] | 55.4 [48.3, 62.4] | 54.0 [47.2, 60.9] |
| Sticking episode net displacement mean, cm | 1.07 [0.95, 1.20] | 1.61 [1.32, 1.96] | 19.07 [15.21, 23.64] | 10.61 [7.56, 14.34] | 29.12 [21.96, 38.46] | 25.66 [19.58, 33.37] |
| Cumulative sticking path per motion, cm | 32.0 [27.0, 37.2] | 37.0 [32.1, 42.3] | 300.6 [251.8, 352.9] | 152.6 [126.4, 180.3] | 569.2 [466.9, 681.2] | 536.7 [434.1, 646.6] |
| Support-point height during sticking, mm | -1.3 [-3.8, 1.3] | -2.4 [-5.0, 0.2] | 11.8 [5.3, 19.3] | -4.0 [-8.1, 0.4] | 37.3 [25.7, 50.4] | 39.6 [24.3, 58.8] |
| Support-point height RMS during sticking, mm | 15.8 [13.5, 18.3] | 16.0 [13.8, 18.5] | 43.1 [34.3, 55.2] | 28.4 [24.0, 33.7] | 80.8 [61.6, 102.9] | 83.5 [62.1, 109.1] |


### Text-prior movement diagnostics

| Metric | Recorded ground truth (teacher-plan reference anchor) | AE reconstruction (teacher-plan reference anchor) | P0 CFG 1 | J3 CFG 1 | P0 CFG 4.5 | J3 CFG 4.5 |
|---|---:|---:|---:|---:|---:|---:|
| Root mean speed, m/s | 0.308 [0.241, 0.379] | 0.308 [0.242, 0.377] | 0.304 [0.236, 0.378] | 0.157 [0.119, 0.202] | 0.438 [0.336, 0.559] | 0.373 [0.301, 0.451] |
| Root trajectory length, m | 2.33 [1.81, 2.88] | 2.33 [1.83, 2.90] | 2.22 [1.76, 2.75] | 1.04 [0.83, 1.27] | 3.18 [2.49, 3.93] | 2.78 [2.24, 3.37] |
| Root-relative joint velocity RMS, m/s | 0.306 [0.258, 0.356] | 0.305 [0.258, 0.355] | 0.228 [0.201, 0.257] | 0.138 [0.116, 0.160] | 0.387 [0.338, 0.437] | 0.377 [0.328, 0.430] |
| Low-frequency support drift, cm/s | 16.5 [12.9, 20.4] | 16.6 [13.2, 20.7] | 44.0 [34.3, 54.7] | 25.7 [19.7, 32.2] | 67.4 [52.7, 84.1] | 58.5 [48.2, 69.9] |
| High-frequency support jitter, cm | 4.4 [3.0, 6.0] | 4.4 [3.0, 6.0] | 5.4 [3.9, 7.1] | 3.2 [2.4, 4.3] | 6.8 [4.9, 9.3] | 5.7 [4.3, 7.4] |
| Root–foot velocity cancellation, higher means stronger cancellation | 0.836 [0.810, 0.860] | 0.759 [0.719, 0.795] | 0.559 [0.523, 0.593] | 0.474 [0.448, 0.500] | 0.527 [0.483, 0.570] | 0.497 [0.460, 0.536] |


## Category-level results

At J3 CFG 1, the largest absolute residual energies are concentrated in running, walking, jumping, and deliberate-foot-lift motions. Stationary motions have much lower average root speed and residual energy, though their mean sticking speed still exceeds the illustrative 5 cm/s guide. The table below reports text-prior J3 CFG 1. Teacher-conditioned category results for every source are in `category_compliance.csv` and `.json`.

| Category | Total NLL / observation | Quadratic energy / observation | Mean sticking speed, cm/s | >5 cm/s, % | Root speed, m/s |
|---|---:|---:|---:|---:|---:|
| dancing | 1.8 | 19.1 | 13.9 | 60.9 | 0.11 |
| deliberate_foot_lift | 9.6 | 51.0 | 18.0 | 66.6 | 0.13 |
| jumping | 18.4 | 86.7 | 23.3 | 64.2 | 0.17 |
| other | -2.3 | 4.1 | 5.6 | 36.6 | 0.03 |
| running | 34.8 | 150.1 | 41.9 | 76.6 | 0.39 |
| stationary | -2.0 | 6.6 | 5.6 | 24.7 | 0.04 |
| walking | 15.9 | 74.1 | 27.9 | 58.5 | 0.24 |

Empirical distributions are plotted in `sticking_speed_ecdf.png` and `category_absolute_residuals.png`. `sticking_vs_root_speed.png` compares per-motion absolute sticking speed and root movement. The full panel per-motion values are in the parent `per_motion_results.jsonl`; the current archive also contains paired residual and quadratic summaries.

## Answers to the requested questions

1. **How much slipping remains at J3 CFG 1?** For text-prior generation, mean/p95 sticking speed is 19.2/85.5 cm/s. 55.0% of prescribed sticking observations exceed 5 cm/s, 28.5% exceed 10 cm/s and 14.5% exceed 20 cm/s. The teacher-conditioned results are similar at 54.9%, 29.8% and 15.7%. Mean sticking episode net displacement is 10.6 cm and cumulative prescribed-sticking path is 152.6 cm per motion in text-prior generation.

2. **How far from recorded and AE motion?** Under shared teacher plans, recorded motion has mean/p95 sticking speed 3.7/9.7 cm/s, with 27.7% above 5 cm/s. AE reconstruction has 4.3/10.6 cm/s and 31.3% above 5. J3 CFG 1 has 20.2/87.5 cm/s and 54.9% above 5. Its mean total physical NLL is 11.67 nats per valid observation versus −1.01 for recorded motion and −1.00 for AE reconstruction. These Gaussian NLL values are scale-dependent. The quadratic residuals, speed distributions and same-plan comparisons clarify the absolute difference.

3. **Is J3 just correcting excessive P0 movement?** P0 CFG 1 root speed (0.296 m/s) is close to the recorded mean (0.308 m/s). J3 CFG 1 reduces it to 0.161 m/s. Root trajectory length falls from 2.33 m in recorded motion and 2.18 m for P0 to 1.08 m for J3. Root-relative joint velocity RMS is 0.306 m/s recorded, 0.228 P0, and 0.141 J3. Thus J3’s improvement is associated with movement below the recorded-panel level, while P0 root speed is not globally excessive relative to this reference. This is a descriptive comparison, not a judgment about whether reduced motion is undesirable for each caption.

4. **Which categories retain violations?** Running is worst in text-prior J3 CFG 1 by mean quadratic energy (150.1 per observation), mean sticking speed (41.9 cm/s), and 76.6% of sticking observations above 5 cm/s. Walking and jumping also retain high mean sticking speeds (27.9 and 23.3 cm/s) and 58.5% and 64.2% above 5. Stationary mean sticking speed is 5.6 cm/s and 24.7% are above 5.

5. **Does J3 improve root-foot cancellation?** No. The cancellation measure averages 0.476 for teacher-conditioned J3 CFG 1 compared with 0.836 for recorded motion and 0.556 for P0. Under text-prior generation it is 0.474. Root and local foot/joint velocity magnitudes decrease, but this measure does not show improved cancellation coordination.

6. **Does CFG amplification worsen compliance?** Yes, in both checkpoints. For text-prior J3, CFG 1→4.5 raises total NLL per observation from 10.70 to 55.07, mean sticking speed from 19.2 to 57.5 cm/s, >5 cm/s observations from 55.0% to 89.6%, root speed from 0.157 to 0.373 m/s, and local joint velocity RMS from 0.138 to 0.377 m/s. P0 also worsens: total NLL 25.67→69.36, mean sticking speed 35.1→63.7 cm/s, >5 fraction 75.0%→89.6%.

7. **Any clearly satisfactory motion preserving movement?** Using 5 cm/s only as the illustrative guide, 15/64 J3 CFG 1 text-prior motions have mean sticking speed at or below 5 cm/s, but none has both mean speed at or below 5 and at least 95% of prescribed sticking observations at or below 5. Several low-speed examples also have very low movement relative to their reference. There is no formal acceptance threshold here, so this is not a claim that no motion could be satisfactory under a task-specific definition. The selected dancing, running, walking, and stationary videos show individual counterexamples and residual slip.

## Artifacts and limitations

- `panel_###_<motion>_comparison.mp4` contains A–E portrait comparisons. No separate per-condition clips were needed because each condition occupies a full-width row.
- `selected_examples.json` records selection values, all conditions, seeds, checkpoints, geometry/contact sample, actual reference provenance, and hashes.
- `selected_comparison_arrays.npz` contains the 12 five-condition motion arrays, posterior probabilities, conditioning states, support points and world joints. `selected_generation_cache.npz` preserves the four generated samples plus shared geometry/contact conditions.
- `absolute_compliance.json/.csv` and `category_compliance.json/.csv` contain the requested numeric tables.
- Distribution plots are `sticking_speed_ecdf.png`, `category_absolute_residuals.png`, and `sticking_vs_root_speed.png`.
- `run_transfer_diagnostic.py` and `analyze_absolute.py` provide the numerical source and absolute-summary workflow. `render_selected.py --render-existing` rerenders videos using saved arrays without model inference.

Limits: only the prescribed text-prior sample and one of its two paired seeds is visualized per selected case. Panel-level tables use both seeds. Contact labels are fitted posterior estimates, not independent ground-truth annotations. The 5 cm/s flag is illustrative. Text semantic quality was not measured, so no text-adherence conclusion is made. No model, objective, or inference procedure was changed.
