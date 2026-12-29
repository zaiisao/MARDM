# Frozen checkpoint diagnostic: velocity counterbalance likelihoods

## Result

**Recommendation: neither candidate is sufficiently supported for a subsequent training run.** C2 has the more reliable local movement-restoring sign under the recorded alignment, but it loses that reliability under alternating jitter and is direction-blind. C1 penalizes reversals but is highly sensitive to timing offsets that are close to the measured one-frame SLIDE lag. After gradient clipping and historical AdamW moments, both candidate displacements are almost aligned with the B control under the native mixed-timestep draw, and their same-draw mixed-step physical-motion increments are very small. This frozen diagnostic does not establish sustained-training outcomes.

## Provenance and protocol

- Raw update-2,000 physics checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`; SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`.
- 3 disjoint 64-source batches from the existing training stream (192 unique sources), plus one separate 64-source validation batch. Source-level bootstrap intervals preserve within-source/foot dependence. There is one checkpoint and no independent training-seed replication.
- Native paired diffusion path, sampled states, masks, clean reference, text, geometry and shared draws; RAW model; frozen AE/contact modules; 20 Hz world-coordinate feet. Per-condition analyses use t=0,1,12,24,40,49 plus native mixed timestep. No training or persistent optimizer update occurred.
- Four workers ran on four NVIDIA RTX A6000 GPUs. All report unchanged raw model digests and optimizer state after disposable replays.
- Loaded `stick_speed_sd=0.0326435044 m/s`; `c_PIDM=0.0003890523122530724`. C1 primary rho=.25, independent signed rho=1 control; C2 amplitude features. SD ratios 1/2/4/8 are sensitivity diagnostics only.

Schedule mapping (index, alpha-bar, sqrt(1-alpha-bar), clipped posterior variance):

| t | alpha-bar | noise level | posterior variance |
|---:|---:|---:|---:|
| 0 | 0.998253 | 0.04180 | 0.001187 |
| 1 | 0.994570 | 0.07369 | 0.001187 |
| 12 | 0.835621 | 0.40544 | 0.022587 |
| 24 | 0.493844 | 0.71145 | 0.055700 |
| 40 | 0.076650 | 0.96091 | 0.181487 |
| 49 | 0.000000971 | 1.00000 | 0.998031 |

## Numerical preflight and correction

Original physical likelihood control reproduced value and gradient exactly on the fixed comparison (`abs error=0`, max gradient error `0`). `B - no-AIR` equaled the calibrated AIR factor. C1 closed form agreed with the explicit Gaussian to `8.9e-16`; analytical gradient max error `7.1e-15`, finite difference max error `4.5e-10`. C2 finite-difference max error away from nondifferentiable points was `1.4e-9`. Matched velocities minimized both residuals; stationary references supplied no arbitrary movement gradient; C2 at zero prediction with nonzero reference had zero gradient, as anticipated. Left/right swap and transition/padding exclusions passed.

The first rho=1 run had an implementation error: it changed normalization without changing the quadratic from rho=.25. Those rows were discarded. The corrected independent-Gaussian replay was run for all 3 training batches and validation; its explicit Gaussian NLL error was `3.6e-15` and max gradient error `0`. Corrected rows replace all prior rho=1 values below.

## Table 1 — Paired velocity alignment

Recorded clean reference versus predicted-clean motion; source-bootstrap 95% CIs. Speeds and magnitude errors are cm/s. State-specific blocks are per foot; “SLIDE” pools states 2, 4, and 6 after source-level aggregation.

| t | state | sources | edges | reference speed | predicted speed | direction cosine | magnitude error | best lag (frames) |
|---|---|---|---|---|---|---|---|---|
| t00 | AIR | 134 | 8243 | 186.2 [169.7, 204.1] | 187.2 [170.7, 204.9] | 0.94 [0.92, 0.96] | 5.8 [5.0, 6.8] | -0.01 [-0.06, 0.02] |
| t00 | SLIDE | 122 | 1499 | 25.7 [24.1, 27.3] | 27.3 [25.4, 29.3] | 0.85 [0.81, 0.89] | 6.4 [5.3, 8.0] | -0.01 [-0.38, 0.36] |
| t01 | AIR | 134 | 8243 | 186.2 [169.7, 204.1] | 186.9 [170.4, 204.7] | 0.93 [0.91, 0.95] | 7.0 [6.2, 8.0] | -0.02 [-0.06, 0.01] |
| t01 | SLIDE | 122 | 1499 | 25.7 [24.1, 27.3] | 27.3 [25.5, 29.3] | 0.82 [0.77, 0.85] | 7.5 [6.3, 9.1] | 0.12 [-0.43, 0.66] |
| t12 | AIR | 134 | 8243 | 186.2 [169.7, 204.1] | 181.8 [165.3, 199.6] | 0.89 [0.86, 0.92] | 15.0 [13.1, 17.0] | -0.11 [-0.26, 0.03] |
| t12 | SLIDE | 122 | 1499 | 25.7 [24.1, 27.3] | 28.6 [26.6, 30.6] | 0.69 [0.63, 0.74] | 11.7 [10.3, 13.4] | 0.12 [-0.55, 0.82] |
| t24 | AIR | 134 | 8243 | 186.2 [169.7, 204.1] | 176.3 [160.0, 193.5] | 0.87 [0.84, 0.90] | 20.9 [17.9, 24.2] | -0.17 [-0.35, -0.01] |
| t24 | SLIDE | 122 | 1499 | 25.7 [24.1, 27.3] | 30.2 [27.9, 32.5] | 0.65 [0.59, 0.70] | 13.4 [11.7, 15.3] | 0.10 [-0.59, 0.80] |
| t40 | AIR | 134 | 8243 | 186.2 [169.7, 204.1] | 165.2 [149.4, 181.9] | 0.85 [0.81, 0.88] | 31.4 [25.7, 38.1] | -0.30 [-0.53, -0.10] |
| t40 | SLIDE | 122 | 1499 | 25.7 [24.1, 27.3] | 30.6 [28.2, 33.3] | 0.62 [0.56, 0.67] | 15.2 [13.1, 17.4] | 0.14 [-0.46, 0.77] |
| t49 | AIR | 134 | 8243 | 186.2 [169.7, 204.1] | 159.4 [143.6, 175.9] | 0.83 [0.79, 0.87] | 37.1 [29.3, 47.0] | -0.30 [-0.53, -0.08] |
| t49 | SLIDE | 122 | 1499 | 25.7 [24.1, 27.3] | 30.0 [27.4, 33.0] | 0.63 [0.57, 0.68] | 15.5 [13.3, 17.9] | -0.34 [-1.07, 0.43] |
| mixed | AIR | 134 | 8243 | 186.2 [169.6, 203.4] | 175.5 [159.4, 192.0] | 0.87 [0.84, 0.90] | 20.9 [16.6, 26.6] | -0.21 [-0.41, -0.03] |
| mixed | SLIDE | 122 | 1499 | 25.7 [24.1, 27.5] | 29.2 [27.1, 31.3] | 0.65 [0.60, 0.71] | 12.6 [10.9, 14.5] | -0.04 [-0.71, 0.61] |

## Table 2 — Directional correctness of scale preference

“Accel when slow” is the fraction of source-level eligible blocks whose derivative recommends increasing the predicted velocity scale; “wrong slowing” is its complement among under-speed blocks. Values show source-bootstrap 95% CIs. SLIDE state variants remain separate; state 4 is sparse and is available in `directional_summary.csv`.

| t | state | sources | under-speed fraction | C1 rho=.25 accel | C1 rho=.25 wrong | C1 rho=1 accel | C2 accel | C2 wrong |
|---|---|---|---|---|---|---|---|---|
| t00 | AIR | 134 | 0.39 [0.35, 0.42] | 0.83 [0.80, 0.86] | 0.17 [0.14, 0.20] | 0.77 [0.73, 0.81] | 0.87 [0.84, 0.90] | 0.13 [0.10, 0.16] |
| t00 | SLIDE2 | 87 | 0.59 [0.53, 0.65] | 0.82 [0.77, 0.87] | 0.18 [0.13, 0.23] | 0.81 [0.75, 0.86] | 0.96 [0.93, 0.99] | 0.04 [0.01, 0.07] |
| t00 | SLIDE6 | 102 | 0.38 [0.32, 0.43] | 0.73 [0.67, 0.78] | 0.27 [0.22, 0.33] | 0.67 [0.60, 0.73] | 0.92 [0.88, 0.95] | 0.08 [0.05, 0.12] |
| t01 | AIR | 134 | 0.43 [0.40, 0.47] | 0.85 [0.82, 0.87] | 0.15 [0.13, 0.18] | 0.80 [0.76, 0.83] | 0.90 [0.87, 0.92] | 0.10 [0.08, 0.13] |
| t01 | SLIDE2 | 87 | 0.60 [0.54, 0.66] | 0.83 [0.77, 0.88] | 0.17 [0.12, 0.23] | 0.83 [0.78, 0.87] | 0.98 [0.96, 1.00] | 0.02 [0.00, 0.04] |
| t01 | SLIDE6 | 102 | 0.37 [0.32, 0.42] | 0.71 [0.65, 0.77] | 0.29 [0.23, 0.35] | 0.68 [0.61, 0.74] | 0.90 [0.85, 0.94] | 0.10 [0.06, 0.15] |
| t12 | AIR | 134 | 0.59 [0.55, 0.63] | 0.87 [0.84, 0.89] | 0.13 [0.11, 0.16] | 0.85 [0.82, 0.88] | 0.95 [0.94, 0.96] | 0.05 [0.04, 0.06] |
| t12 | SLIDE2 | 87 | 0.59 [0.53, 0.65] | 0.71 [0.63, 0.78] | 0.29 [0.22, 0.37] | 0.70 [0.62, 0.77] | 0.96 [0.93, 0.98] | 0.04 [0.02, 0.07] |
| t12 | SLIDE6 | 102 | 0.33 [0.28, 0.39] | 0.59 [0.51, 0.67] | 0.41 [0.33, 0.49] | 0.58 [0.50, 0.65] | 0.92 [0.88, 0.95] | 0.08 [0.05, 0.12] |
| t24 | AIR | 134 | 0.63 [0.58, 0.67] | 0.88 [0.85, 0.91] | 0.12 [0.09, 0.15] | 0.86 [0.83, 0.89] | 0.96 [0.95, 0.97] | 0.04 [0.03, 0.05] |
| t24 | SLIDE2 | 87 | 0.60 [0.53, 0.67] | 0.72 [0.64, 0.79] | 0.28 [0.21, 0.36] | 0.72 [0.64, 0.79] | 0.98 [0.97, 0.99] | 0.02 [0.01, 0.03] |
| t24 | SLIDE6 | 102 | 0.33 [0.27, 0.38] | 0.55 [0.47, 0.63] | 0.45 [0.37, 0.53] | 0.55 [0.47, 0.63] | 0.92 [0.88, 0.96] | 0.08 [0.04, 0.12] |
| t40 | AIR | 134 | 0.68 [0.63, 0.72] | 0.89 [0.86, 0.91] | 0.11 [0.09, 0.14] | 0.86 [0.83, 0.88] | 0.97 [0.96, 0.98] | 0.03 [0.02, 0.04] |
| t40 | SLIDE2 | 87 | 0.64 [0.56, 0.70] | 0.71 [0.62, 0.79] | 0.29 [0.21, 0.38] | 0.71 [0.62, 0.79] | 0.99 [0.98, 1.00] | 0.01 [0.00, 0.02] |
| t40 | SLIDE6 | 102 | 0.34 [0.28, 0.40] | 0.53 [0.45, 0.62] | 0.47 [0.38, 0.55] | 0.53 [0.44, 0.61] | 0.94 [0.91, 0.96] | 0.06 [0.04, 0.09] |
| t49 | AIR | 134 | 0.69 [0.64, 0.73] | 0.87 [0.83, 0.90] | 0.13 [0.10, 0.17] | 0.85 [0.81, 0.88] | 0.96 [0.94, 0.98] | 0.04 [0.02, 0.06] |
| t49 | SLIDE2 | 87 | 0.64 [0.56, 0.71] | 0.65 [0.56, 0.73] | 0.35 [0.27, 0.44] | 0.66 [0.57, 0.75] | 0.98 [0.95, 1.00] | 0.02 [0.00, 0.05] |
| t49 | SLIDE6 | 102 | 0.36 [0.30, 0.42] | 0.58 [0.49, 0.66] | 0.42 [0.34, 0.51] | 0.55 [0.46, 0.63] | 0.92 [0.87, 0.96] | 0.08 [0.04, 0.13] |
| mixed | AIR | 134 | 0.61 [0.56, 0.65] | 0.88 [0.85, 0.90] | 0.12 [0.10, 0.15] | 0.85 [0.83, 0.88] | 0.96 [0.94, 0.97] | 0.04 [0.03, 0.06] |
| mixed | SLIDE2 | 87 | 0.61 [0.55, 0.68] | 0.72 [0.64, 0.79] | 0.28 [0.21, 0.36] | 0.72 [0.64, 0.79] | 0.98 [0.97, 0.99] | 0.02 [0.01, 0.03] |
| mixed | SLIDE6 | 102 | 0.33 [0.28, 0.38] | 0.59 [0.51, 0.66] | 0.41 [0.34, 0.49] | 0.58 [0.51, 0.65] | 0.92 [0.88, 0.96] | 0.08 [0.04, 0.12] |

For the native mixed condition, AIR C1 rho=.25 accelerated 87.7% [85.3, 90.0] of under-speed blocks versus C2 95.5% [94.3, 96.6]; wrong-slowing was 12.3% [10.0, 14.7] vs 4.5% [3.4, 5.7]. For SLIDE states 2 and 6, C1 acceleration was 71.7% and 58.9%, versus C2 98.2% and 92.5%; wrong-slowing was 28.3% and 41.1% vs 1.8% and 7.5%. These are direction-of-derivative diagnostics, not measured trained-model effects.

## Table 3 — Native generator gradient interaction

Ratios/cosines are computed across the generator parameters using the native decoded predicted-clean path. `S` (zero-centered STICK velocity) has norm only 0.47% of B in mixed-timestep replay; its cosine with reconstruction is 0.111. Candidate rows show the full combined objective. CIs are batch-level (n=3).

| t | objective | norm / B | cosine with B | cosine with reconstruction | cosine with STICK |
|---|---|---|---|---|---|
| t00 | C1 | 1.000 | 1.000 | 1.000 | 0.197 |
| t00 | C2 | 1.000 | 1.000 | 1.000 | 0.197 |
| t00 | C1 rho=1 | 1.000 | 1.000 | 1.000 | 0.197 |
| t01 | C1 | 1.002 | 0.999 | 0.999 | 0.184 |
| t01 | C2 | 1.000 | 1.000 | 1.000 | 0.185 |
| t01 | C1 rho=1 | 1.002 | 0.999 | 0.999 | 0.185 |
| t12 | C1 | 1.620 | 0.697 | 0.694 | 0.117 |
| t12 | C2 | 1.019 | 0.989 | 0.984 | 0.180 |
| t12 | C1 rho=1 | 1.958 | 0.635 | 0.632 | 0.109 |
| t24 | C1 | 3.377 | 0.423 | 0.421 | 0.092 |
| t24 | C2 | 1.124 | 0.936 | 0.929 | 0.208 |
| t24 | C1 rho=1 | 4.419 | 0.386 | 0.383 | 0.082 |
| t40 | C1 | 4.402 | 0.370 | 0.372 | 0.077 |
| t40 | C2 | 1.446 | 0.828 | 0.853 | 0.098 |
| t40 | C1 rho=1 | 5.282 | 0.349 | 0.352 | 0.070 |
| t49 | C1 | 9.416 | 0.243 | 0.252 | 0.098 |
| t49 | C2 | 2.425 | 0.592 | 0.708 | 0.113 |
| t49 | C1 rho=1 | 10.799 | 0.265 | 0.296 | 0.083 |
| mixed | C1 | 1.001 | 0.999 | 0.999 | 0.115 |
| mixed | C2 | 1.000 | 1.000 | 1.000 | 0.115 |
| mixed | C1 rho=1 | 1.001 | 0.999 | 0.999 | 0.115 |


Mixed-timestep per-group gradient summaries (means over three matched batches):

| Candidate | parameter group | norm / B | cosine with B |
|---|---|---:|---:|
| C1 | contact embedding | 1.0092 | 0.99354 |
| C1 | diffusion MLP | 1.0007 | 0.99944 |
| C1 | MAR transformer | 1.0087 | 0.99027 |
| C1 | output layers | 1.0006 | 0.99951 |
| C1 | other shared | 1.0061 | 0.99490 |
| C1_rho1 | contact embedding | 1.0141 | 0.98937 |
| C1_rho1 | diffusion MLP | 1.0010 | 0.99912 |
| C1_rho1 | MAR transformer | 1.0133 | 0.98572 |
| C1_rho1 | output layers | 1.0010 | 0.99922 |
| C1_rho1 | other shared | 1.0086 | 0.99257 |
| C2 | contact embedding | 1.0000 | 0.99996 |
| C2 | diffusion MLP | 1.0000 | 0.99999 |
| C2 | MAR transformer | 0.9996 | 0.99992 |
| C2 | output layers | 1.0001 | 0.99999 |
| C2 | other shared | 0.9996 | 0.99995 |

At mixed timestep, C1 rho=.25 and rho=1 candidate gradients have cosines with B of 0.99938 and 0.99904, respectively; C2 is 0.99999. At high fixed-noise t=49, relative gradient norms rise to 9.42 (C1), 2.43 (C2), and 10.80 (rho=1), with cosines to B 0.243, 0.592, and 0.265. Thus timestep materially changes the optimizer direction; mixed sampling is dominated by the low-noise population in these batch summaries.

## Table 4 — Historical AdamW replay

`update vector diff` is candidate versus B after applying the saved AdamW moments and clipping the combined gradient once. Intervals are batch-level 95% t intervals (n=3). First-order loss changes use each candidate's hypothetical displacement; negative means decrease. They are local derivatives, not finite retraining outcomes. Rho=1 values are from the corrected replay; separate AIR/SLIDE component derivatives were not retained for that corrected control.

| t | candidate | update-vector difference (95% CI) | cosine vs B | reconstruction Δ | STICK Δ | AIR term Δ | SLIDE term Δ |
|---|---|---|---|---|---|---|---|
| t00 | C1 | 0.45 [0.21, 0.70]% | 1.0000 | -4.91e+03 | -1.21 | -3.51 | -0.156 |
| t00 | C2 | 0.12 [-0.06, 0.29]% | 1.0000 | -4.91e+03 | -1.21 | -2.9 | -0.155 |
| t00 | C1 rho=1 | 0.60 [0.02, 1.18]% | 1.0000 | -4.91e+03 | -1.21 | — | — |
| t01 | C1 | 1.89 [1.07, 2.70]% | 0.9998 | -1.93e+03 | -1.26 | -12.1 | -0.209 |
| t01 | C2 | 0.28 [-0.13, 0.69]% | 1.0000 | -1.93e+03 | -1.26 | -7.58 | -0.195 |
| t01 | C1 rho=1 | 2.31 [1.43, 3.19]% | 0.9997 | -1.93e+03 | -1.26 | — | — |
| t12 | C1 | 50.21 [9.71, 90.71]% | 0.8634 | -12.8 | -0.107 | -13.8 | -0.0395 |
| t12 | C2 | 9.80 [5.70, 13.90]% | 0.9953 | -18 | -0.171 | -1.17 | -0.0391 |
| t12 | C1 rho=1 | 54.79 [8.90, 100.68]% | 0.8337 | -11.6 | -0.0868 | — | — |
| t24 | C1 | 77.28 [31.59, 122.97]% | 0.6822 | -2.55 | -0.0731 | -13 | -0.0369 |
| t24 | C2 | 33.18 [29.16, 37.20]% | 0.9485 | -5.37 | -0.144 | -1.68 | -0.0402 |
| t24 | C1 rho=1 | 80.52 [35.56, 125.48]% | 0.6541 | -2.32 | -0.0574 | — | — |
| t40 | C1 | 85.40 [41.77, 129.03]% | 0.6254 | -1 | -0.0422 | -8.34 | -0.0309 |
| t40 | C2 | 55.97 [43.22, 68.72]% | 0.8537 | -2.21 | -0.0529 | -1.45 | -0.0288 |
| t40 | C1 rho=1 | 88.23 [48.44, 128.02]% | 0.6026 | -0.939 | -0.0354 | — | — |
| t49 | C1 | 97.29 [70.10, 124.48]% | 0.5323 | -0.0577 | -0.0135 | -2.18 | -0.00653 |
| t49 | C2 | 82.75 [75.40, 90.11]% | 0.6797 | -0.154 | -0.016 | -0.329 | -0.00306 |
| t49 | C1 rho=1 | 97.62 [72.83, 122.42]% | 0.5331 | -0.0665 | -0.0109 | — | — |
| mixed | C1 | 5.26 [-2.34, 12.87]% | 0.9984 | -194 | -0.0584 | -0.879 | -0.00954 |
| mixed | C2 | 1.00 [0.47, 1.52]% | 1.0000 | -194 | -0.0582 | -0.137 | -0.00816 |
| mixed | C1 rho=1 | 6.29 [-3.68, 16.25]% | 0.9976 | -194 | -0.0582 | — | — |

Mixed SD sensitivity (update-vector difference from B):

| candidate | SD ratio | relative update-vector difference |
|---|---|---|
| C1 | 1.0 | 5.265 [-2.345, 12.874]% |
| C1 | 2.0 | 1.387 [-0.728, 3.502]% |
| C1 | 4.0 | 0.352 [-0.193, 0.898]% |
| C1 | 8.0 | 0.092 [-0.040, 0.224]% |
| C2 | 1.0 | 0.997 [0.474, 1.520]% |
| C2 | 2.0 | 0.251 [0.119, 0.384]% |
| C2 | 4.0 | 0.066 [0.035, 0.098]% |
| C2 | 8.0 | 0.021 [0.014, 0.029]% |

At mixed timestep, C1's candidate update differs by 5.26% [batch-bootstrap interval in table] and C2 by 1.00%; both retain near-unit displacement cosine. At t=49 the differences are 97.3% and 82.8%, and the candidate direction is much less aligned with B. First-order reconstruction change remains negative in the reported cases, but this does not measure FID or sustained reconstruction quality.

## Table 5 — Same-draw predicted-clean motion increment

These values are candidate-minus-B changes after a disposable AdamW displacement, with paired batch 95% intervals (n=3). Speed changes are cm/s; jitter is m/s². This is not native autoregressive generation.

| condition | candidate | metric | change [95% CI] |
|---|---|---|---|
| mixed | C1 | STICK horiz speed | -0.0007446 [-0.002588, 0.001099] cm/s |
| mixed | C1 | AIR horiz speed | 0.065 [0.03486, 0.09514] cm/s |
| mixed | C1 | SLIDE horiz speed | 0.01828 [-0.02375, 0.06031] cm/s |
| mixed | C1 | Root speed | 0.01194 [0.009735, 0.01414] cm/s |
| mixed | C1 | Whole-body speed | 0.01256 [0.00556, 0.01956] cm/s |
| mixed | C1 | Jitter | 3.429e-05 [2.278e-05, 4.58e-05] m/s² |
| mixed | C2 | STICK horiz speed | -0.0002521 [-0.001874, 0.00137] cm/s |
| mixed | C2 | AIR horiz speed | 0.06891 [0.04416, 0.09366] cm/s |
| mixed | C2 | SLIDE horiz speed | 0.01951 [-0.01563, 0.05465] cm/s |
| mixed | C2 | Root speed | 0.01276 [0.01199, 0.01352] cm/s |
| mixed | C2 | Whole-body speed | 0.01351 [0.009282, 0.01773] cm/s |
| mixed | C2 | Jitter | 3.713e-05 [3.604e-05, 3.822e-05] m/s² |
| t49 | C1 | STICK horiz speed | -0.03514 [-0.155, 0.08476] cm/s |
| t49 | C1 | AIR horiz speed | 0.4846 [-0.7525, 1.722] cm/s |
| t49 | C1 | SLIDE horiz speed | -0.1099 [-0.5489, 0.329] cm/s |
| t49 | C1 | Root speed | 0.1051 [-0.1525, 0.3626] cm/s |
| t49 | C1 | Whole-body speed | 0.1088 [-0.2261, 0.4436] cm/s |
| t49 | C1 | Jitter | 0.0001033 [-0.0009304, 0.001137] m/s² |
| t49 | C2 | STICK horiz speed | -0.0245 [-0.07376, 0.02476] cm/s |
| t49 | C2 | AIR horiz speed | 2.009 [0.9735, 3.045] cm/s |
| t49 | C2 | SLIDE horiz speed | 0.1958 [-0.2256, 0.6171] cm/s |
| t49 | C2 | Root speed | 0.4035 [0.1373, 0.6698] cm/s |
| t49 | C2 | Whole-body speed | 0.4346 [0.144, 0.7251] cm/s |
| t49 | C2 | Jitter | 0.0006434 [-9.109e-05, 0.001378] m/s² |

At mixed timestep, C2 increases AIR speed by about 0.069 cm/s and whole-body speed by 0.0135 cm/s; C1 increases AIR speed by 0.065 cm/s. C2 also raises jitter by `3.7e-5 m/s²` (interval excludes zero). At t=49, C2's AIR increment is larger (+2.01 cm/s), with root and whole-body increases as well; fixed t=49 is not representative of the native mixed distribution. `motion_update_summary.csv` includes vertical speed, clearance, displacement, ROM, bone length and penetration components.

## Table 6 — Timing and direction stress

Fractions among blocks under-speed relative to the unshifted recorded reference; source-bootstrap CIs. Shifts/reversal/jitter are diagnostic perturbations, not measured timing errors.

| state | stress | C1 acceleration | C2 acceleration | C1 wrong slowing | C2 wrong slowing |
|---|---|---|---|---|---|
| AIR | aligned | 0.88 [0.85, 0.90] | 0.96 [0.94, 0.97] | 0.12 [0.10, 0.15] | 0.04 [0.03, 0.06] |
| AIR | reference_shift_1_no_wrap | 0.58 [0.51, 0.64] | 0.99 [0.98, 1.00] | 0.42 [0.36, 0.49] | 0.01 [0.00, 0.02] |
| AIR | reference_shift_2_no_wrap | 0.50 [0.40, 0.59] | 1.00 [0.99, 1.00] | 0.50 [0.41, 0.60] | 0.00 [0.00, 0.01] |
| AIR | reference_shift_4_no_wrap | 0.28 [0.17, 0.40] | 1.00 [1.00, 1.00] | 0.72 [0.60, 0.83] | 0.00 [0.00, 0.00] |
| AIR | reversed_direction | 0.00 [0.00, 0.01] | 0.96 [0.94, 0.97] | 1.00 [0.99, 1.00] | 0.04 [0.03, 0.06] |
| AIR | alternating_jitter_added_to_prediction | 0.66 [0.60, 0.72] | 0.59 [0.52, 0.66] | 0.34 [0.28, 0.40] | 0.41 [0.34, 0.48] |
| SLIDE state2 | aligned | 0.72 [0.64, 0.79] | 0.98 [0.97, 0.99] | 0.28 [0.21, 0.36] | 0.02 [0.01, 0.03] |
| SLIDE state2 | reference_shift_1_no_wrap | 0.46 [0.29, 0.64] | 1.00 [1.00, 1.00] | 0.54 [0.36, 0.71] | 0.00 [0.00, 0.00] |
| SLIDE state2 | reference_shift_2_no_wrap | 0.33 [0.11, 0.59] | 1.00 [1.00, 1.00] | 0.67 [0.41, 0.89] | 0.00 [0.00, 0.00] |
| SLIDE state2 | reference_shift_4_no_wrap | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| SLIDE state2 | reversed_direction | 0.05 [0.02, 0.09] | 0.98 [0.97, 0.99] | 0.95 [0.91, 0.98] | 0.02 [0.01, 0.03] |
| SLIDE state2 | alternating_jitter_added_to_prediction | 0.52 [0.43, 0.61] | 0.84 [0.77, 0.90] | 0.48 [0.39, 0.57] | 0.16 [0.10, 0.23] |
| SLIDE state6 | aligned | 0.59 [0.52, 0.66] | 0.92 [0.88, 0.96] | 0.41 [0.34, 0.48] | 0.08 [0.04, 0.12] |
| SLIDE state6 | reference_shift_1_no_wrap | 0.19 [0.07, 0.33] | 0.87 [0.73, 0.99] | 0.81 [0.67, 0.93] | 0.13 [0.01, 0.27] |
| SLIDE state6 | reference_shift_2_no_wrap | 0.35 [0.00, 0.75] | 1.00 [1.00, 1.00] | 0.65 [0.25, 1.00] | 0.00 [0.00, 0.00] |
| SLIDE state6 | reference_shift_4_no_wrap | — | — | — | — |
| SLIDE state6 | reversed_direction | 0.04 [0.02, 0.06] | 0.92 [0.88, 0.96] | 0.96 [0.94, 0.98] | 0.08 [0.04, 0.12] |
| SLIDE state6 | alternating_jitter_added_to_prediction | 0.47 [0.39, 0.56] | 0.86 [0.81, 0.91] | 0.53 [0.44, 0.61] | 0.14 [0.09, 0.19] |

Under the actual paired prediction, pooled AIR best lag is near 0 frames and SLIDE near 0 frames overall, although state-2 and state-6 SLIDE subgroup estimates differ. A one-frame artificial offset sharply raises C1 wrong-slowing for AIR and SLIDE; C2 is less timing-sensitive. Direction reversal has the opposite structural tradeoff: C1 penalizes it, while C2's amplitude score is invariant to full reversal. Alternating jitter erodes C2's movement-restoring tendency because centered variation can substitute for coherent motion; it is not safe to interpret C2 as a genuine movement target.

## Selectivity and interpretation

In the controlled score comparison, both candidates preferred selectively reducing STICK velocity by 20% over reducing all horizontal velocities by 20% in all 3 matched training batches at every timestep and mixed condition. This is a constructed score comparison, not evidence of optimizer-induced selectivity. The paired AIR/SLIDE likelihood itself is applied only to those state blocks; no unrelated arm can directly lower it with foot velocities held fixed.

### Decision questions

1. **Does zero-centered STICK pressure suppress broad movement in this native path?** S is a direct zero-centered slowing pressure, but the diagnostic does not establish broad finite-step suppression in this native replay. Its mixed gradient is small relative to B; high-noise timestep behavior is larger. Historical experiments are prior evidence from different replay formulations.
2. **Does C1 counterbalance under-speed non-STICK motion?** Often when aligned (AIR 87.7%; SLIDE state 2 71.7%, state 6 58.9%), but timing/direction mismatch can turn it into slowing pressure.
3. **Does C2?** More often under aligned reference (AIR 95.5%; SLIDE state 2 98.2%, state 6 92.5%), but not at exactly zero predicted movement, and jitter can occupy its variation feature.
4. **Is signed timing sensitivity material?** Artificial +1-frame shifts materially increase wrong-slowing. Observed alignment shows a small SLIDE lag, but a shift stress is not proof those errors occur as a causal phase mismatch.
5. **Does amplitude avoid timing trouble without serious weaknesses?** It is robust to small shifts in the stress test but cannot identify reversal and can reward alternating jitter as variation.
6. **Does either survive decoder, shared parameters, clipping and AdamW?** Gradients and hypothetical updates exist; mixed-timestep update vectors remain close to B and motion changes are tiny. High-noise effects are larger and broader.
7. **Does either preserve non-STICK motion while retaining STICK correction?** Not established. Mixed finite-displacement changes are small; C2 also moves STICK/root/jitter slightly. No sustained training was run.
8. **Unacceptable reconstruction trade-off?** No positive first-order reconstruction loss was observed in listed local updates. This is insufficient to rule out longer-horizon quality loss.
9. **Does rho=.25 beat rho=1?** No material advantage is apparent; directional rates and mixed update effects are close. Prefer the simpler rho=1 if signed form is revisited, but not as a training recommendation here.
10. **Support longer continuation?** No. Neither candidate is sufficiently supported. A future matched training experiment would first need an explicitly addressed timing/alignment and jitter/direction limitation. This conclusion is not evidence that either method cannot work at longer horizons.

## Limitations and artifacts

The main batch set has only three source batches and one held-out batch from a single frozen checkpoint. Source-bootstrap intervals quantify source variation, not training-seed variability. No full generation sweep, FID, motion-quality panel, or sustained optimizer continuation was performed. Frozen gradients, AdamW replay, predicted-clean motion effects, and generated-motion outcomes are distinct evidence levels; only the first three were measured.

Detailed per-source outputs and exact reproduction commands are adjacent in this directory. Large intermediate replay tensors and checkpoint remain on the research server at `/disk2/janine/mardm_frozen_velocity_counterbalance/replay`; this repository contains compact CSV summaries and source-level rows. The checkpoint itself was never altered.
