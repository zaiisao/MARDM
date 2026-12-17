# Matched fixed-panel evaluation report

**Panel:** 256 fixed HumanML3D validation entries, SHA-256 `0b4c4b012b6f9f606f65a8eb0b976e877fe5b118235e6dfd266fe08903fe12d0`. All arms use the same captions, lengths, panel order, MAR 18, CFG 4.5 and temperature 1. The generation protocol is the pinned panel manifest protocol (batch size 8, paired-generation seed reset per batch). The new P0/J3 arms use ordinary text-conditioned generation with the trained text-conditioned geometry/contact prior. No recorded-motion posterior or scripted teacher condition is used for those primary arms. The frozen AE and valid-length decoder are common across generated arms.

**Arms:** recorded reference (ground truth), AE reconstruction, released MARDM, direct-x0 48k EMA initializer, previous corrected P0/J3, and new verified P0/J3. All eight were scored by the same historical B6 physical evaluator, independent geometric evaluator, and HumanML3D text-motion evaluator. B6 is an inferred metric proxy, not an independent contact ground truth. B6-derived contact metrics and fixed-plane geometry metrics are reported in separate groups.

## Aggregate panel results

| Arm | B6 contact coverage | B6 contact-support speed cm/s | B6 MAP persistent stick speed cm/s | B6 stick share of sticky/sliding self-transitions | B6 episode duration s | B6 episode displacement cm | Low-frequency contact drift cm/s | High-frequency jitter cm | Root speed m/s | Root travel m | Local motion amplitude m | Root-foot cancellation | Geometric near-ground speed m/s | Near-ground penetration fraction | FID | R@1 | Match | Diversity | CLIP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recorded_validation_reference | 0.812 | 11.15 | 2.21 | 0.752 | 1.64 | 4.73 | 13.87 | 0.389 | 0.415 | 1.05 | 0.079 | 0.831 | 0.058 | 0.0000 | -0.000 | 0.172 | 2.914 | 10.272 | 0.659 |
| AE_reconstruction | 0.813 | 11.85 | 2.61 | 0.725 | 1.64 | 5.06 | 14.30 | 0.411 | 0.416 | 1.06 | 0.078 | 0.771 | 0.067 | 0.0000 | 0.605 | 0.180 | 2.939 | 10.206 | 0.658 |
| Original_released | 0.708 | 31.49 | 3.43 | 0.190 | 1.16 | 9.75 | 28.71 | 0.671 | 0.523 | 1.70 | 0.085 | 0.570 | 0.289 | 0.0002 | 1.243 | 0.156 | 3.071 | 9.595 | 0.651 |
| xstart_48k_ema | 0.713 | 30.21 | 3.41 | 0.133 | 1.01 | 9.81 | 28.33 | 0.750 | 0.544 | 1.83 | 0.087 | 0.561 | 0.252 | 0.0011 | 1.054 | 0.160 | 2.990 | 9.478 | 0.656 |
| Corrected_P0_EMA | 0.770 | 29.61 | 3.40 | 0.133 | 1.08 | 10.63 | 27.90 | 0.710 | 0.472 | 1.59 | 0.087 | 0.553 | 0.245 | 0.0006 | 1.242 | 0.141 | 3.162 | 9.317 | 0.649 |
| Corrected_J3_EMA | 0.761 | 29.71 | 3.42 | 0.124 | 1.11 | 10.72 | 28.52 | 0.734 | 0.431 | 1.48 | 0.083 | 0.532 | 0.262 | 0.0026 | 1.156 | 0.121 | 3.114 | 9.657 | 0.644 |
| Verified_P0_EMA | 0.762 | 30.33 | 3.40 | 0.128 | 1.05 | 10.28 | 28.70 | 0.709 | 0.475 | 1.55 | 0.088 | 0.560 | 0.247 | 0.0015 | 1.204 | 0.121 | 3.143 | 9.363 | 0.657 |
| Verified_J3_EMA | 0.753 | 29.28 | 3.41 | 0.122 | 1.13 | 10.54 | 28.30 | 0.719 | 0.434 | 1.46 | 0.083 | 0.539 | 0.259 | 0.0039 | 1.214 | 0.133 | 3.131 | 9.623 | 0.636 |


The B6 persistent-sticking metrics are computed by MAP-decoding the frozen B6 seven-state posterior and measuring support-point horizontal speeds only on same-state transitions 1→1, 3→3 and 5→5; sliding uses 2→2, 4→4 and 6→6. The corresponding sticking share is the number of these MAP sticking transitions divided by the number of sticking plus sliding same-state transitions. The historical `phase8d.contact_motion_speed_cm_s` remains the soft-probability weighted all-contact support speed. The extra persistent-state metric is explicitly MAP-derived, not a ground-truth label. Its synthetic state/landmark/units check passed.

Generated motions differ markedly from the recorded reference on contact metrics: new J3 has mean all-contact support speed `29.28 cm/s` versus reference `11.15`, low-frequency drift `28.30` versus `13.87 cm/s`, and high-frequency jitter `0.719` versus `0.389 cm`. Its predicted persistent sticking speed is `3.41 cm/s` versus `2.21`, but only `12.2%` of MAP sticking/sliding self-transitions are sticking (reference `75.2%`); B6 assigns substantially more sliding than sticking probability. Contact episodes average `10.54 cm` displacement versus `4.73 cm` on the recorded reference. The generated outputs therefore remain physically poor on several contact-coordination measures. Ground-plane penetration is secondary and evaluator-dependent: new J3 has `0.0039` near-ground penetration fraction and `0.277` penetration-over-5-mm fraction among points within 20 mm of the plane. The 20 mm conditional metric is not a training target.

## Paired motion-cluster comparisons

The table gives left-minus-right means and percentile 95% CIs from 2,000 paired bootstrap replicates resampled by source `motion_id` (seed 8128). Values close to zero with intervals spanning zero indicate that this panel does not resolve a difference. For the last three columns, a lower or higher value should be interpreted by the metric definition, not assumed to be an improvement.

| Paired contrast | B6 support speed cm/s | B6 MAP stick speed cm/s | Contact drift cm/s | Jitter cm | Root speed m/s | Local amplitude m | Near-ground speed m/s | Penetration fraction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New P0 − previous corrected P0 | +0.73 [-0.16, +1.89] | +0.02 [-0.07, +0.11] | +0.79 [-0.14, +1.89] | -0.002 [-0.023, +0.016] | +0.003 [-0.005, +0.011] | +0.001 [-0.000, +0.002] | +0.001 [-0.009, +0.012] | +0.0008 [+0.0001, +0.0019] |
| New J3 − previous corrected J3 | -0.43 [-1.67, +0.51] | -0.02 [-0.12, +0.07] | -0.22 [-1.51, +0.91] | -0.014 [-0.041, +0.014] | +0.003 [-0.010, +0.017] | +0.000 [-0.001, +0.001] | +0.007 [-0.014, +0.025] | +0.0013 [-0.0007, +0.0037] |
| New J3 − new P0 | -1.06 [-2.99, +0.47] | -0.02 [-0.12, +0.07] | -0.39 [-1.90, +1.06] | +0.011 [-0.020, +0.043] | -0.041 [-0.072, -0.010] | -0.005 [-0.007, -0.002] | +0.009 [-0.021, +0.035] | +0.0027 [+0.0000, +0.0062] |
| New J3 − released MARDM | -2.21 [-6.85, +1.14] | +0.00 [-0.10, +0.11] | -0.40 [-2.91, +1.83] | +0.048 [+0.017, +0.081] | -0.089 [-0.129, -0.050] | -0.002 [-0.005, +0.001] | -0.035 [-0.103, +0.022] | +0.0028 [+0.0007, +0.0054] |


New J3 versus its new P0 initializer reduces root speed by `0.041 m/s` (95% CI `[-0.072, -0.010]`) and local motion amplitude by `0.00475 m` (CI `[-0.00743, -0.00206]`). Contact-support speed and low-frequency drift changes have intervals spanning zero; near-ground geometric speed is also inconclusive, while the near-ground penetration fraction increases by `0.00272` (CI `[0.00003, 0.00625]`). This is not evidence of a general coordination improvement; some reduced-motion contribution is plausible, while penetration moves in the opposite direction.

New J3 versus previous corrected J3 shows no resolved changes in support speed, sticking speed, drift, jitter, root speed or local amplitude on this panel. FID is `1.214` versus `1.156`, matching distance `3.131` versus `3.114`, R-precision@1 `0.133` versus `0.121`, diversity `9.623` versus `9.657`, and CLIP alignment `0.636` versus `0.644`. These aggregate metrics are mixed and do not establish preserved or improved text-motion quality.

## Caption strata and physical metric coverage

Caption/category-stratified means for every arm are in [`aggregate_summary.json`](results/evaluation/aggregate_summary.json); the full per-motion B6, geometric, semantic, episode and paired-difference records are in the compressed archives listed below. New J3's category support speed ranges from `walking`/`stationary` to substantially higher `running`, `jumping` and `dancing` values; categories have unequal sample counts, so those are descriptive strata, not a category-balanced test.

The evaluator retains episode displacement/duration, short/long episode counts, low-frequency drift, high-frequency jitter, airborne duration/fraction, support-region contact coverage, root-foot cancellation, root speed/travel, local joint-motion amplitude, geometric near-ground speed, multiple near-plane penetration/clearance thresholds, and semantic FID/matching/R-precision/diversity/CLIP metrics. B6 outputs (including sticking/sliding probability and transition summaries) remain separated from geometric measurements. Per-caption results and the full metric definitions are available in the archives rather than collapsed into a single score.

## Decoder and array provenance

All primary arms were re-evaluated under valid-length AE decoding. The prior archived AE/released/contact-conditioned arrays used shared batch-extent decoding and were regenerated where necessary. Re-decoding effects on same-sample generated arms were small in mean but can be sizeable at the last valid frames; AE reconstruction also re-encodes valid prefixes. The archived 48k array disagreed substantially with its new output (mean absolute feature difference `0.713`, p99 `4.847`, max `78.085`) and lacks per-array paired seed provenance. It is excluded as an exact paired sample; the primary 48k arm was regenerated from the identified EMA checkpoint with the fixed panel generation protocol. See [`decoder_convention_sensitivity.json`](results/evaluation/decoder_convention_sensitivity.json).

## Visual comparison package

Twelve cases were fixed in `research/historical-physical-evaluation/results/video_selection_preregistered.json` before inspecting these outcomes. The package contains synchronized 20 fps A/B clips with the same fixed orthographic x-z camera, full-body view and close-up feet view, and a fixed `y=0` ground plane. The zip contains anonymous A/B labels and clip metadata only; the answer key is a separate file. The archive and component hashes are recorded in [`visual_package_manifest.json`](results/visuals/visual_package_manifest.json).

## Machine-readable results

- [`aggregate_summary.json`](results/evaluation/aggregate_summary.json): all arm means, caption strata, and paired means/CIs.
- [`full_evaluation_summary.json.gz`](results/evaluation/full_evaluation_summary.json.gz): full evaluator JSON, including per-motion paired differences.
- [`per_motion_metrics.tar.gz`](results/evaluation/per_motion_metrics.tar.gz): arm-level per-motion records.
- [`generation_manifests/`](results/evaluation/generation_manifests/): per-arm panel and checkpoint identities; generated arrays remain external at `/disk4/jaehoon/physmard_verified_20261217/generated/`.
- [`panel_artifact_manifest.json`](results/evaluation/panel_artifact_manifest.json): array paths/hashes and panel identity.
- [`verified_visual_comparisons.zip`](results/visuals/verified_visual_comparisons.zip): video package; answer key stored separately.
