# Motion67 AE: detailed offline analysis

## Scope and method

This analysis uses the saved Native, CAWD and Motion67 AE checkpoints at 1k, 2k, 5k and 10k updates. It evaluates the fixed primary panel (128 clips) and recorded secondary panel (45 clips): 2,076 arm/checkpoint/panel evaluations. No AE was retrained and all weights were frozen during the separate latent audit. Units are stated in each table. Per-motion source IDs are paired across representations; reported 95% intervals are 10,000 paired source bootstrap resamples (seed 3407). Checkpoints, panel sources, scripts, definitions and full per-motion/per-bone tables are included alongside this report.

Velocity is computed from decoded world root positions at 20 Hz. Direction error is mean absolute horizontal angular error on GT edges faster than 0.05 m/s. “Jitter error” is the RMS difference in the high-frequency component after subtracting a five-edge moving mean. Root displacement error is the norm of the endpoint displacement-vector difference. Bone length is measured between the fixed 21 parent/child pairs; per-motion bone RMSE is across frames and bones. Contact scores use the identical GT support-pad plant windows (11 frames) for all representations. Ground-plane penetration is negative support-pad height relative to y=0. A second airborne measure uses GT support-pad height above 8 cm at both edge endpoints, excluding GT plant edges. The panel’s separate swing mask is also retained. Motion-type groups are caption keyword heuristics, not a validated taxonomy.

## Root velocity and displacement

Primary-panel absolute means at 10k (n=128):

| Metric | Native | CAWD | Motion67 |
|---|---:|---:|---:|
| 3D root velocity RMSE (cm/s) | 4.663 | 1.718 | 2.698 |
| Horizontal RMSE (cm/s) | 4.891 | 1.853 | 3.108 |
| Vertical RMSE (cm/s) | 3.640 | 1.371 | 1.456 |
| GT mean horizontal speed (m/s) | 0.308 | 0.308 | 0.308 |
| Reconstructed mean horizontal speed (m/s) | 0.306 | 0.308 | 0.308 |
| Signed speed bias (cm/s) | -0.205 | -0.001 | +0.031 |
| Mean reconstructed/GT speed ratio | 1.117 | 1.026 | 1.036 |
| Direction error (degrees) | 10.153 | 4.807 | 6.668 |
| High-frequency velocity residual RMS (cm/s) | 2.111 | 1.337 | 1.512 |
| Endpoint displacement-vector error (cm) | 16.365 | 7.419 | 12.669 |
| Predicted/GT horizontal path length (m) | 2.368 / 2.381 | 2.378 / 2.381 | 2.382 / 2.381 |

Motion67 does not show a meaningful panel-average speed bias: its signed bias is +0.031 cm/s and ratio 1.036, while the mean path-length bias is about +0.001 m. The regression is chiefly directional/temporal and accumulates into endpoint displacement. Paired Motion67−CAWD horizontal RMSE is +1.255 cm/s (95% CI [0.894, 1.746]); direction error +1.861° [1.234, 2.484]; displacement error +5.249 cm [3.002, 7.729]. Vertical RMSE difference is +0.086 cm/s [0.028, 0.136]. Jitter-residual difference is +0.175 cm/s [−0.049, 0.607], so there is no clear paired evidence of a jitter increase over CAWD at this sample size. Motion67 has lower jitter error than Native by 0.599 cm/s [−1.332, −0.213].

Speed-stratified means and caption-motion groups are in `results/offline/stratified_summary.csv`; plots are `root_by_speed.png` and `root_by_motion_type.png`. Across speed strata, absolute RMSE rises with GT speed, while the Motion67−CAWD horizontal RMSE gap is generally positive; small/near-stationary clips have unstable speed ratios and direction angles. The report does not treat caption groups as inferential categories because they are heuristic and unevenly populated. Exact strata and counts are in the CSV.

## Skeletal reconstruction

At 10k, mean per-motion/per-bone length RMSE is 3.87 mm Native, 6.04 mm CAWD and 7.61 mm Motion67. The signed length biases averaged across bones are −0.08, −0.06 and −0.20 mm, respectively; this small global offset contrasts with larger, localized errors. Mean residual temporal variation in bone-length error is 3.28, 4.74 and 5.82 mm. Paired Motion67−CAWD bone RMSE is +1.91 mm [1.35, 2.52] (the aggregate table reports the equivalent +0.191 cm [0.135, 0.252]).

| Position metric (cm RMSE) | Native | CAWD | Motion67 |
|---|---:|---:|---:|
| Global world joints | 6.540 | 2.689 | 5.895 |
| Root-relative joints | 1.368 | 0.896 | 2.046 |
| Foot joints, world | 6.545 | 2.897 | 5.671 |
| Non-foot joints, world | 6.538 | 2.644 | 5.944 |

The paired global world-joint contrast Motion67−CAWD is +3.207 cm [2.230, 4.264]; root-relative contrast +1.150 cm [0.911, 1.411]. Motion67 improves world foot-position RMSE over CAWD by 2.774 cm [1.921, 3.725] (positive difference means CAWD error minus Motion67 error), while worsening non-foot RMSE by about 3.30 cm. Global world error includes root placement; root-relative results confirm a body-shape/motion reconstruction regression as well.

Per-bone contrasts identify concentration rather than a uniform scale change. Motion67−CAWD length RMSE is +4.39 mm [3.38, 5.49] at LHip, +4.34 [3.27, 5.49] at RHip, +7.19 [5.38, 9.22] at LKnee and +8.94 [7.05, 11.12] at RKnee; it is +2.77 [1.90, 3.62] at LElbow and +6.38 [5.27, 7.52] at RElbow. LFoot and RFoot improve by 5.29 [4.48, 6.24] and 7.13 [6.48, 7.80] mm, respectively. Hip/knee temporal SD changes are also higher by 3.60–7.93 mm; foot temporal SD changes are lower by 3.71–4.60 mm. Some arm bones have systematic signed offsets (e.g. elbow signs differ by side), but the dominant hip/knee pattern combines local bias and greater time-varying stretch/compression. See `per_bone_paired.csv` for all intervals and `per_bone_errors.png` for absolute per-bone plots.

## Foot stability and airborne motion

All arms use the same GT plant windows. Primary-panel 10k absolute values:

| Metric | Native | CAWD | Motion67 |
|---|---:|---:|---:|
| GT planted support horizontal speed (cm/s) | 0.022 | 0.022 | 0.022 |
| Predicted planted support speed, mean (cm/s) | 0.049 | 0.033 | 0.025 |
| Predicted planted support speed, RMS (cm/s) | 0.059 | 0.041 | 0.033 |
| Predicted support displacement per contact window (cm) | 1.391 | 1.011 | 0.776 |
| Predicted planted-foot jitter (mm) | 1.594 | 1.119 | 0.927 |
| Shared GT swing-mask support speed (m/s) | 1.445 | 1.461 | 1.463 |
| GT-height airborne support speed (m/s) | 1.999 | 2.015 | 2.016 |
| GT-height airborne lift (cm) | 21.20 | 21.05 | 21.92 |
| Mean / peak penetration (mm) | 5.21 / 18.85 | 4.63 / 19.06 | 4.58 / 19.56 |
| Penetrating frame-foot fraction | 0.515 | 0.475 | 0.419 |

Motion67 improves planted RMS speed over CAWD by 0.008 cm/s [0.007, 0.010], displacement by 0.234 cm [0.184, 0.285], and jitter by 0.193 mm [0.157, 0.230]. It does not materially reduce airborne support speed (paired difference +0.001 m/s [−0.009, 0.011]); average lift is +0.87 cm [0.59, 1.18] over CAWD. Thus there is no evidence of broad airborne suppression in these decoded panel averages. Root mean speed is also essentially preserved, though horizontal velocity direction and endpoint displacement are worse. Penetration frequency improves versus CAWD while peak penetration is slightly higher, so the result depends on whether frequency/mean or worst depth is the target.

## Convergence

The chart `convergence.png` plots physical and reconstruction metrics against saved update count. Horizontal root velocity RMSE (cm/s), 1k→2k→5k→10k:

- Native: 23.87 → 9.51 → 5.61 → 4.89.
- CAWD: 5.91 → 4.01 → 2.87 → 1.85.
- Motion67: 9.14 → 6.98 → 4.34 → 3.11.

Bone-length RMSE (mm): Native 15.60 → 11.08 → 6.18 → 4.26; CAWD 25.82 → 17.95 → 11.27 → 7.21; Motion67 33.87 → 23.84 → 11.89 → 9.12. Position errors also generally fall with training. Motion67’s gap to CAWD narrows substantially through 5k, then widens at 10k for these two metrics. The regression is therefore not eliminated by the available AE training and is not a simple monotonically shrinking training deficit. Four checkpoints cannot establish whether longer training would close it or whether the 10k change is optimization variability.

## Extended frozen-decoder optimization

The audit optimizes existing 10k latent variables on the same four primary clips (`013022`, `008859`, `005095`, `012044`) for each arm. The 60-step pure sticking run comes first, followed by 40-step reconstruction-preservation runs at λ={0.03, 0.1, 0.3, 1, 3, 10}. Adam LR is 0.03. Each run is repeated on all latent tokens and on the same deterministic matched MAR mask across arms. Objective: normalized sticking RMS + λ × normalized world reconstruction RMSE. Full iteration curves and every logged metric are in `optimization_trajectories.csv`; masks, budgets and objective are in `optimization_config.json`.

Across the three clips with nonempty GT-height airborne edges, baseline sticking RMS averages 7.63 cm/s Native, 4.43 CAWD and 2.84 Motion67; the remaining selected clip has no qualifying airborne edges (shown as NA rather than imputed). Pure sticking reaches approximately 1.32 / 0.68 / 0.34 cm/s under all-token updates and 1.06 / 0.67 / 0.31 under MAR-mask updates. Motion67 reaches the lowest residual, but still not zero. Pure sticking distorts world reconstruction (final mean RMSE roughly 7.17 / 3.78 / 6.15 cm) and bone RMSE (48 / 92 / 106 mm across these short, difficult audit clips), so those endpoints do not demonstrate a usable contact solution.

For reconstruction-preserving examples, all-token λ=1 final sticking is about 1.49 / 0.61 / 0.27 cm/s (Native/CAWD/Motion67), with reconstruction RMSE 3.20 / 0.70 / 0.94 cm. MAR-mask λ=1 is about 1.91 / 1.02 / 0.60 cm/s with RMSE 1.52 / 0.71 / 0.86 cm. Root travel remains around 3.67 m across arms/settings (baseline approximately the same), and airborne speed stays around 2.0–2.1 m/s where defined. This gives no indication that the sticking gain requires suppressing root travel or airborne speed in these samples. But skeleton distortion remains a trade-off: at MAR λ=1, bone RMSE is about 44 / 67 / 76 mm for Native/CAWD/Motion67, against original values in `optimization_trajectories.csv`; pure sticking is markedly worse. Ground penetration means generally improve during some preservation sweeps but are not monotonic in λ. See both `optimization_sticking_curves.png` and `optimization_reconstruction_curves.png`.

This is a local latent-space feasibility audit, not a trained decoder comparison: masks have limited tokens; only four clips were selected; optimization budgets are finite; the normalized objective and λ are choices. The attainable residuals show that Motion67 can represent lower sticking velocity locally, but the corresponding trade-off with decoded skeleton and reconstruction remains. They do not prove that this capacity generalizes to unseen clips or that latent optimization is representative of MAR inference.

## Matched visual inspection

Four 20 fps MP4s contain GT, Native, CAWD and Motion67 in matched columns, with a common ground plane, camera elevation/azimuth and per-clip limits, plus a foot close-up below each full-body view:

- Largest planted-speed gain: [001401](results/offline/animations/largest_planted_speed_gain_001401.mp4)
- Largest horizontal root-velocity regression: [010288](results/offline/animations/largest_root_velocity_regression_010288.mp4)
- Largest skeletal regression: [010711](results/offline/animations/largest_bone_regression_010711.mp4)
- Median paired case: [000139](results/offline/animations/median_paired_case_000139.mp4)

The MP4 manifest records selection values, frame count, camera and ground plane; `null` indicates that the selected root-regression clip has no finite contact-window foot-gain score. The maximum root-velocity example has a 24.42 cm/s horizontal-RMSE regression over CAWD; the maximum bone example has +1.95 cm bone RMSE. The largest foot-stability example’s reduction is much smaller in absolute scale (0.036 cm/s RMS planted speed).

## Interpretation and limitations

The offline evidence points to a mixed reconstruction trade-off. Motion67 has better planted-foot support stability, lower penetration frequency and lower foot-bone error, while retaining average root speed and airborne foot movement. It does not globally slow locomotion. Compared with CAWD it has larger horizontal root velocity/direction and endpoint errors, and worse root-relative body pose and bone-length errors concentrated in hips, knees and elbows. Greater temporal bone variation indicates dynamic stretching/compression, alongside some bone-specific signed offsets. This pattern is consistent with representation/reconstruction trade-offs, but cannot establish that the representation itself is the primary cause: architecture, normalization, objective, data sampling and optimization trajectories are not independently controlled here. Since the gap narrows by 5k but remains or grows at 10k, insufficient AE training is plausible but not demonstrated; no matched longer-run or repeated-seed study exists. The frozen audit shows contact improvement can be achieved without obvious root/airborne suppression on four clips, but does not avoid skeleton/reconstruction costs at the tested budgets. Statistical intervals quantify source variation, not run-to-run training uncertainty. Practical significance should be judged against downstream motion quality; the numerical differences are often several cm/s or mm while the aggregate speed bias is tiny.

## Reproduction

Run from the project environment with the research worktree on `PYTHONPATH`:

```sh
PYTHONPATH="$PWD" python research/motion67_ae/offline_analysis.py
PYTHONPATH="$PWD" python research/motion67_ae/offline_report.py
PYTHONPATH="$PWD" python research/motion67_ae/extended_optimization.py
PYTHONPATH="$PWD" python research/motion67_ae/render_examples.py
```

The analysis is offline and uses saved checkpoints and existing prediction panels. Device used for this run is recorded in `results/offline/config.json`; optimization device can be confirmed from the existing gradient audit and host run logs.
