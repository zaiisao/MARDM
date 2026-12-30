# Stronger C2 frozen AdamW replay

## Result

**Recommendation: do not advance any stronger-than-1x C2 precision to training on this evidence.** Larger C2 precision changes the one-step AdamW direction, especially at high-noise timesteps, and reduces AIR speed error on underpredicted examples. The same term pushes overpredicted AIR and SLIDE farther from their reference, increases root/body movement and jitter, and gives a positive mean STICK objective change at 4x for t=24, 40, and 49 (and at 16x for t=12); these per-timestep STICK intervals include zero. At the native mixed condition, the increments are much smaller and the 64x update nearly removes the mean STICK loss decrease. The frozen results do not establish sustained training behavior.

## Protocol and provenance

- Raw update-2,000 physics checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`; SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`. `c_PIDM = 0.0003890523122530724`; loaded calibrated `stick_speed_sd = 0.0326435044 m/s`.
- Exactly the existing four matched 64-source batches were reused: three disjoint training batches and one separate validation split. Each replay reports `NVIDIA RTX A6000`; all four report unchanged raw weights and optimizer state after disposable updates. No training or persistent parameter update occurred.
- Same raw checkpoint, optimizer moments, parameter groups, training inputs, fixed model RNG and inference draw were reused. B and C2 1x were matched to the previous saved replay. At stronger precisions, only the C2 incremental gradient was scaled: `g = g_B + k(g_C2-g_B)`, `k ∈ {1,4,16,64}`. The historical AdamW settings were lr=2e-5, betas=(0.9,0.99), weight decay 0, and global gradient norm clip 1.0. Clipping was applied once after composition, followed by one disposable AdamW step from restored state.
- The same six training diffusion indices and the existing mixed-timestep condition were evaluated. The schedule maps t=0/1 to low noise, t=12/24 to intermediate noise, and t=40/49 to high noise. The primary per-timestep tables below are batch means over three training batches with 95% t intervals; source-level intervals bootstrap sources, not frames or training seeds.

| Training index | Original diffusion timestep | ᾱ_t | √(1−ᾱ_t) | Clipped posterior variance |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.998252486 | 0.0418033 | 0.00118720 |
| 1 | 1 | 0.994569978 | 0.0736887 | 0.00118720 |
| 12 | 12 | 0.835620577 | 0.405437 | 0.0225870 |
| 24 | 24 | 0.493843590 | 0.711447 | 0.0556996 |
| 40 | 40 | 0.076649812 | 0.960911 | 0.181487 |
| 49 | 49 | 9.71193e-07 | 0.9999995 | 0.998031 |

- Reproduction checks: all 56 B/C2-1x optimizer rows reproduce the original scalar optimizer measurements (max difference 0 for preclip norm, clipping, displacement, and core first-order terms, aside from roundoff below 2e-10); all 1,176 saved decoded-motion scalar measurements match exactly. Stronger-gradient identity error is 0 for every candidate; all forwards are finite; all four restores pass.

## Table 1 — Native mixed-timestep optimizer influence

Three training batches; intervals are 95% t intervals. Parameter displacement is the L2 norm of the hypothetical AdamW parameter change. `Actual Δ` is post-step objective minus pre-step objective; negative values are decreases.

| C2 precision | Preclip grad norm | Clip factor | AdamW displacement | Update difference vs B | Cosine vs B | Actual reconstruction Δ | Actual STICK Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 33170.9 | 3.05e-05 | 0.067712 | +0.997 [+0.474, +1.52]% | +0.99995 [+0.9999, +1] | -151.84 [-180.17, -123.51] | -0.038726 [-0.11703, +0.039578] |
| 4x | 33173.4 | 3.05e-05 | 0.067788 | +3.87 [+1.97, +5.78]% | +0.99928 [+0.99858, +0.99997] | -151.8 [-180.12, -123.49] | -0.038675 [-0.11538, +0.038029] |
| 16x | 33228.9 | 3.05e-05 | 0.06839 | +13.6 [+8.18, +19]% | +0.99123 [+0.98449, +0.99797] | -151.45 [-180.26, -122.63] | -0.029892 [-0.09968, +0.039896] |
| 64x | 34156.1 | 2.96e-05 | 0.072214 | +38.6 [+27.5, +49.8]% | +0.93456 [+0.90077, +0.96835] | -145.17 [-183.64, -106.7] | -0.002402 [-0.054878, +0.050074] |

At mixed timestep, the mean C2 AIR and SLIDE NLL changes are negative at every precision; intervals include zero for the lower-precision cases:

| Precision | AIR NLL Δ | SLIDE NLL Δ |
|---:|---:|---:|
| 1x | -0.05885 [-0.1311, +0.01336] | -0.004155 [-0.01234, +0.004031] |
| 4x | -0.3245 [-0.6686, +0.01953] | -0.01847 [-0.04832, +0.01137] |
| 16x | -2.67 [-5.196, -0.143] | -0.1849 [-0.2702, -0.09962] |
| 64x | -28.38 [-51.49, -5.263] | -2.02 [-4.211, +0.171] |

These are within-candidate post-minus-pre differences; absolute normalized NLL values across precision scales are not compared. In particular, a decreasing AIR NLL does not guarantee that the generated motion becomes more physically airborne.

## Table 2 — Mixed-timestep predicted-clean motion

Each cell gives the training-batch mean `checkpoint → B → C2` and paired C2-minus-B change with its 95% interval. Velocity units are cm/s; root path and minimum whole-foot clearance are cm; jitter is m/s². Whole-foot clearance is reported separately from the AIR pad likelihood coordinate.

| Precision | STICK speed | AIR speed | SLIDE speed | Root travel | Whole-body speed | Jitter | AIR whole-foot clearance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 7.085 → 7.084 → 7.085 (+0.000354 [+5.34e-05, +0.000654]) | 144.7 → 144.7 → 144.8 (+0.008 [+0.00495, +0.0111]) | 27 → 27.02 → 27.02 (+0.000325 [-0.00496, +0.00561]) | 220.6 → 220.6 → 220.7 (+0.0114 [+0.00523, +0.0176]) | 42.89 → 42.9 → 42.91 (+0.00171 [+0.00068, +0.00273]) | 0.1377 → 0.1378 → 0.1378 (+3.84e-06 [+1.52e-06, +6.17e-06]) | 18.5 → 18.49 → 18.49 (+0.000265 [-0.000108, +0.000637]) |
| 4x | 7.085 → 7.084 → 7.085 (+0.00103 [+0.000173, +0.00188]) | 144.7 → 144.7 → 144.8 (+0.0276 [+0.0134, +0.0417]) | 27 → 27.02 → 27.02 (+0.00213 [-0.00321, +0.00746]) | 220.6 → 220.6 → 220.7 (+0.0422 [+0.016, +0.0685]) | 42.89 → 42.9 → 42.91 (+0.0062 [+0.00243, +0.00997]) | 0.1377 → 0.1378 → 0.1378 (+1.37e-05 [+6.24e-06, +2.11e-05]) | 18.5 → 18.49 → 18.49 (+0.000894 [-0.000485, +0.00227]) |
| 16x | 7.085 → 7.084 → 7.089 (+0.00435 [-0.000185, +0.00888]) | 144.7 → 144.7 → 144.9 (+0.103 [+0.0482, +0.157]) | 27 → 27.02 → 27.03 (+0.0115 [-0.012, +0.0349]) | 220.6 → 220.6 → 220.8 (+0.16 [+0.0685, +0.251]) | 42.89 → 42.9 → 42.93 (+0.0237 [+0.0107, +0.0366]) | 0.1377 → 0.1378 → 0.1378 (+5.52e-05 [+3.24e-05, +7.8e-05]) | 18.5 → 18.49 → 18.5 (+0.00381 [-0.000354, +0.00797]) |
| 64x | 7.085 → 7.084 → 7.099 (+0.0147 [-0.000648, +0.03]) | 144.7 → 144.7 → 145.1 (+0.353 [+0.15, +0.557]) | 27 → 27.02 → 27.05 (+0.0382 [-0.0576, +0.134]) | 220.6 → 220.6 → 221.2 (+0.547 [+0.234, +0.861]) | 42.89 → 42.9 → 42.99 (+0.0811 [+0.0363, +0.126]) | 0.1377 → 0.1378 → 0.1379 (+0.000189 [+0.000116, +0.000262]) | 18.5 → 18.49 → 18.51 (+0.0131 [-0.00265, +0.0288]) |

Speed error and coherent movement improve for underpredicted AIR blocks, but the actual whole-foot-clearance change is small and its mixed-timestep interval includes zero at every precision. Mixed SLIDE speed changes also include zero. Root travel, whole-body speed, jitter, and a small STICK speed increase are measurable at stronger settings.

## Table 3 — Reference-relative movement strata, mixed timestep

Strata were fixed from the pre-update prediction and clean reference. Positive speed-error reduction means C2 reduces the error more than B; negative means it worsens it. Displacement-error reductions are in cm. Source-bootstrap intervals preserve source-level dependence. `Toward` and `overshoot` are fractions among the source-level block summaries.

| State / stratum | Sources | Precision | Speed-error reduction vs B (m/s) | Displacement-error reduction vs B (cm) | Moves toward reference | Overshoot after underprediction |
|---|---:|---:|---:|---:|---:|---:|
| AIR underpredicted | 127 | 1x | +0.000125 [+9.37e-05, +0.000162] | +0.00204 [+0.00113, +0.00313] | +71.1 [+67.2, +74.8]% | +0.505 [+0.225, +0.85]% |
| AIR underpredicted | 127 | 4x | +0.00044 [+0.000347, +0.000562] | +0.00718 [+0.0046, +0.0111] | +73.8 [+70, +77.4]% | +0.551 [+0.265, +0.909]% |
| AIR underpredicted | 127 | 16x | +0.00165 [+0.00129, +0.00209] | +0.0269 [+0.0173, +0.0417] | +82.5 [+79.4, +85.4]% | +0.584 [+0.304, +0.935]% |
| AIR underpredicted | 127 | 64x | +0.00557 [+0.00439, +0.00705] | +0.0903 [+0.0588, +0.138] | +87.6 [+84.9, +90.1]% | +1.36 [+0.896, +1.86]% |
| AIR overpredicted | 123 | 1x | -8.2e-05 [-0.000113, -5.28e-05] | +3.35e-05 [-0.000645, +0.000742] | +32.5 [+27.9, +37.1]% | — |
| AIR overpredicted | 123 | 4x | -0.000223 [-0.000281, -0.000171] | -0.00155 [-0.00249, -0.000625] | +31.9 [+27.4, +36.5]% | — |
| AIR overpredicted | 123 | 16x | -0.000728 [-0.000907, -0.000569] | -0.00507 [-0.00813, -0.00206] | +28.4 [+24.1, +33]% | — |
| AIR overpredicted | 123 | 64x | -0.00246 [-0.00305, -0.00192] | -0.0181 [-0.0287, -0.00829] | +23.7 [+19.6, +28]% | — |
| SLIDE underpredicted | 112 | 1x | +2.91e-05 [-1.99e-05, +7.92e-05] | +0.000142 [-0.000145, +0.000449] | +52.7 [+47.9, +57.4]% | +0.134 [+0, +0.298]% |
| SLIDE underpredicted | 112 | 4x | +1.84e-05 [-3.7e-05, +7.21e-05] | -0.000145 [-0.000478, +0.000209] | +50.6 [+45.7, +55.5]% | +0.231 [+0, +0.641]% |
| SLIDE underpredicted | 112 | 16x | +0.000213 [+0.000126, +0.000312] | +0.000541 [-3.28e-05, +0.00113] | +57 [+51.8, +62]% | +0.26 [+0, +0.698]% |
| SLIDE underpredicted | 112 | 64x | +0.000685 [+0.000472, +0.000932] | +0.00242 [+0.00115, +0.00385] | +63.7 [+58.4, +68.6]% | +0.341 [+0.0255, +0.805]% |
| SLIDE overpredicted | 112 | 1x | -9.3e-06 [-4.34e-05, +2.68e-05] | +7.67e-07 [-0.00033, +0.000351] | +45.5 [+41.2, +49.9]% | — |
| SLIDE overpredicted | 112 | 4x | -4.74e-05 [-9.33e-05, -1.35e-06] | -0.000172 [-0.000536, +0.000203] | +44.2 [+40, +48.4]% | — |
| SLIDE overpredicted | 112 | 16x | -0.00014 [-0.000235, -4.29e-05] | -0.00059 [-0.00138, +0.000167] | +41.4 [+37.4, +45.5]% | — |
| SLIDE overpredicted | 112 | 64x | -0.000459 [-0.000777, -0.000152] | -0.00152 [-0.00394, +0.00074] | +39.7 [+35.4, +44.2]% | — |
| AIR near_stationary | 13 | 1x | +1.59e-05 [-1.34e-05, +4.69e-05] | +0.000626 [-0.000562, +0.00179] | +46 [+33.6, +57.6]% | — |
| AIR near_stationary | 13 | 4x | +5.34e-05 [-4.7e-06, +0.000118] | +0.000511 [-0.00103, +0.00213] | +51.1 [+37.9, +63.1]% | — |
| AIR near_stationary | 13 | 16x | +0.000207 [+3.67e-05, +0.000419] | +0.00277 [-0.000645, +0.00654] | +49.9 [+35.5, +63]% | — |
| AIR near_stationary | 13 | 64x | +0.000687 [+0.000118, +0.00137] | +0.00871 [-0.00328, +0.0213] | +55.6 [+39.2, +70.1]% | — |

For mixed AIR, 64x reduces underpredicted speed error by 0.00557 m/s [0.00439, 0.00705] relative to B, but worsens overpredicted AIR error by 0.00246 m/s [0.00192, 0.00305]. For SLIDE, underpredicted error improves by 0.000685 m/s [0.000472, 0.000932], while overpredicted error worsens by 0.000459 m/s [0.000152, 0.000777]. Thus this is not a uniformly corrective speed target. The small near-stationary AIR stratum has 13 sources; its speed and displacement intervals are broad and should not drive a conclusion.


At the high-noise t=49 condition, source-level underpredicted AIR error reduction versus B rises from 0.03295 m/s at 1x to about 0.0391 m/s at 16x/64x, then plateaus; overpredicted AIR error worsens to 0.0251 m/s at 64x. SLIDE underprediction improvement similarly plateaus around 0.0075 m/s while overpredicted error worsens to 0.0162 m/s. More precision therefore magnifies the tradeoff after the useful underprediction correction has largely saturated.

## Table 4 — Fixed-timestep interaction

Training-batch means with 95% t intervals (n=3). `STICK Δ` and `reconstruction Δ` are actual post-step minus pre-step losses under that candidate. AIR/SLIDE columns are horizontal-speed changes versus the B post-step motion, in cm/s.

| t | Precision | Update difference vs B | AdamW cosine vs B | Actual STICK Δ | Actual reconstruction Δ | AIR speed Δ vs B (cm/s) | SLIDE speed Δ vs B (cm/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 1x | +0.1165 [-0.05607, +0.2892]% | +1 [+1, +1] | -0.7338 [-1.167, -0.3001] | -3213 [-3872, -2554] | -0.0008066 [-0.002363, +0.0007496] | -0.001039 [-0.00639, +0.004311] |
| 00 | 4x | +0.4508 [-0.2701, +1.172]% | +1 [+1, +1] | -0.7495 [-1.226, -0.2727] | -3213 [-3876, -2551] | -0.003453 [-0.004893, -0.002014] | -0.0009914 [-0.002171, +0.0001881] |
| 00 | 16x | +1.782 [-1.076, +4.64]% | +0.9998 [+0.9993, +1] | -0.8572 [-1.549, -0.1654] | -3206 [-3884, -2529] | -0.01258 [-0.01811, -0.00706] | -0.00504 [-0.01822, +0.008142] |
| 00 | 64x | +6.812 [-3.868, +17.49]% | +0.9971 [+0.9905, +1] | -1.108 [-2.54, +0.3235] | -3106 [-4026, -2187] | -0.03978 [-0.08022, +0.0006521] | -0.01699 [-0.07474, +0.04076] |
| 01 | 1x | +0.2815 [-0.1308, +0.6939]% | +1 [+1, +1] | -0.9667 [-1.187, -0.7466] | -1402 [-1587, -1217] | -0.001701 [-0.003617, +0.0002152] | +0.0003273 [-0.002959, +0.003614] |
| 01 | 4x | +1.114 [-0.5322, +2.759]% | +0.9999 [+0.9998, +1] | -1.009 [-1.327, -0.6906] | -1401 [-1590, -1213] | -0.00778 [-0.009561, -0.006] | -0.002394 [-0.00666, +0.001871] |
| 01 | 16x | +4.359 [-2.022, +10.74]% | +0.9988 [+0.9964, +1] | -1.164 [-1.888, -0.4407] | -1385 [-1618, -1151] | -0.02655 [-0.03292, -0.02018] | -0.008812 [-0.0397, +0.02207] |
| 01 | 64x | +15.3 [-5.312, +35.9]% | +0.9861 [+0.9585, +1] | -1.471 [-3.608, +0.6653] | -1194 [-1922, -465] | -0.06459 [-0.1922, +0.06301] | -0.02586 [-0.1361, +0.08435] |
| 12 | 1x | +9.801 [+5.7, +13.9]% | +0.9953 [+0.9913, +0.9994] | -0.1639 [-0.2532, -0.07461] | -17.16 [-19.94, -14.37] | +0.1379 [+0.01586, +0.26] | +0.009243 [-0.05918, +0.07767] |
| 12 | 4x | +32.86 [+24.8, +40.93]% | +0.9474 [+0.9164, +0.9783] | -0.1062 [-0.2837, +0.07128] | -15.52 [-21.1, -9.94] | +0.4796 [-0.01782, +0.977] | +0.03974 [-0.1963, +0.2758] |
| 12 | 16x | +70.79 [+66.38, +75.21]% | +0.7516 [+0.7289, +0.7743] | +0.03885 [-0.2978, +0.3755] | -8.92 [-15.81, -2.029] | +1.004 [-0.4283, +2.437] | +0.1167 [-0.4082, +0.6417] |
| 12 | 64x | +92.32 [+71.86, +112.8]% | +0.5712 [+0.4721, +0.6703] | +0.138 [-0.2878, +0.5639] | -2.845 [-4.454, -1.236] | +1.193 [-0.6659, +3.052] | +0.1607 [-0.466, +0.7874] |
| 24 | 1x | +33.18 [+29.16, +37.2]% | +0.9485 [+0.9369, +0.9602] | -0.1356 [-0.2793, +0.008179] | -5.096 [-6.518, -3.674] | +0.7858 [+0.236, +1.336] | +0.1133 [-0.1385, +0.3651] |
| 24 | 4x | +71.78 [+59.64, +83.92]% | +0.754 [+0.693, +0.815] | +0.05042 [-0.2186, +0.3195] | -3.549 [-4.78, -2.318] | +1.666 [+0.3739, +2.958] | +0.2717 [-0.2431, +0.7864] |
| 24 | 16x | +96 [+77.34, +114.7]% | +0.5506 [+0.4322, +0.669] | +0.1838 [-0.1433, +0.5109] | -1.699 [-1.917, -1.482] | +1.984 [+0.3771, +3.59] | +0.3597 [-0.2236, +0.943] |
| 24 | 64x | +103.5 [+82.48, +124.6]% | +0.4749 [+0.3338, +0.616] | +0.2239 [-0.1139, +0.5617] | -1.013 [-1.256, -0.7703] | +2.025 [+0.3839, +3.666] | +0.3799 [-0.2031, +0.9628] |
| 40 | 1x | +55.97 [+43.22, +68.72]% | +0.8537 [+0.7878, +0.9196] | -0.03752 [-0.1374, +0.06237] | -2.052 [-3.33, -0.7729] | +1.47 [+0.6007, +2.339] | +0.3081 [+0.0367, +0.5795] |
| 40 | 4x | +88.35 [+82.39, +94.31]% | +0.6299 [+0.5879, +0.6719] | +0.1094 [-0.09358, +0.3123] | -1.308 [-2.028, -0.5882] | +2.125 [+0.7907, +3.459] | +0.5045 [+0.09146, +0.9175] |
| 40 | 16x | +101.6 [+95.72, +107.5]% | +0.5057 [+0.4337, +0.5777] | +0.1702 [-0.06939, +0.4097] | -0.8479 [-1.35, -0.3459] | +2.248 [+0.8381, +3.659] | +0.5737 [+0.1388, +1.009] |
| 40 | 64x | +105.3 [+97.79, +112.9]% | +0.4682 [+0.3714, +0.565] | +0.1867 [-0.06181, +0.4353] | -0.7057 [-1.206, -0.2052] | +2.265 [+0.8492, +3.681] | +0.5903 [+0.148, +1.033] |
| 49 | 1x | +82.75 [+75.4, +90.11]% | +0.6797 [+0.6262, +0.7332] | -0.01296 [-0.02646, +0.0005366] | -0.1286 [-0.2332, -0.02395] | +2.5 [+1.009, +3.991] | +0.6916 [-0.005064, +1.388] |
| 49 | 4x | +103.5 [+85.98, +121.1]% | +0.4947 [+0.3179, +0.6715] | +0.02423 [-0.02112, +0.06958] | -0.08885 [-0.1756, -0.002062] | +2.997 [+1.065, +4.928] | +0.9053 [-0.01292, +1.824] |
| 49 | 16x | +109.4 [+87.78, +131]% | +0.435 [+0.2002, +0.6698] | +0.03548 [-0.01867, +0.08963] | -0.07333 [-0.1672, +0.02051] | +3.081 [+1.152, +5.011] | +0.957 [-0.02083, +1.935] |
| 49 | 64x | +110.9 [+88.25, +133.5]% | +0.4195 [+0.1694, +0.6695] | +0.03835 [-0.01777, +0.09447] | -0.06912 [-0.166, +0.02781] | +3.099 [+1.177, +5.02] | +0.9705 [-0.02131, +1.962] |

At low noise (t=0,1), stronger C2 can decrease its AIR NLL while horizontal AIR speed and minimum clearance move slightly downward. The mean STICK loss change first turns positive at 16x for t=12 and at 4x for t=24, 40, and 49; these positive-mean intervals include zero with only three training batches. Reconstruction loss still decreases in every fixed-timestep candidate, but the decrease is consistently attenuated as precision rises. High-noise AdamW directions are materially different from B: e.g. t=49 update difference is about 83% at 1x and exceeds 100% at 4x–64x. High-noise movement increases are broad, including STICK, root/body movement, and jitter.

## Table 5 — Independent validation-batch replay

One separate 64-source validation batch; the disposable gradient/update is computed from that batch itself. This is not an application of a training-batch update to held-out inputs. No interval is reported for n=1.

| Precision | Update diff vs B | AdamW cosine | Actual STICK Δ | Actual reconstruction Δ | AIR speed Δ vs B (cm/s) | SLIDE speed Δ vs B (cm/s) | Root travel Δ vs B (cm) | Jitter Δ (m/s²) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 0.441% | 0.99999 | 0.003563 | -263.5 | 0.003147 | 0.001007 | 0.004554 | 8.047e-07 |
| 4x | 1.75% | 0.99985 | 0.001213 | -263.5 | 0.01398 | 0.002283 | 0.01981 | 6.363e-06 |
| 16x | 6.65% | 0.99789 | 0.0008621 | -262.9 | 0.05711 | 0.002345 | 0.07768 | 2.614e-05 |
| 64x | 21.9% | 0.97757 | 0.0142 | -256.7 | 0.2065 | 0.01397 | 0.2825 | 9.295e-05 |

The validation replay follows the same direction but is smaller than the mixed training-batch mean for AIR speed and is still a local, same-batch optimizer diagnostic. Cross-batch transfer of a training-derived update was not run, so transfer is unestablished.

## Parameter-group effects after AdamW

The table reports mean parameter-group displacement difference relative to B and cosine to the B update. These are update-space diagnostics after clipping and AdamW, not raw gradient cosines.

| Parameter group | Mixed 64x difference / cosine | t=49 1x difference / cosine | t=49 64x difference / cosine |
|---|---:|---:|---:|
| diffusion mlp | 39% / 0.9328 | 83.1% / 0.6708 | 110% / 0.4237 |
| mar transformer | 29.8% / 0.9579 | 72.6% / 0.7278 | 105% / 0.3997 |
| other shared | 28.5% / 0.9610 | 74.8% / 0.7103 | 108% / 0.3620 |
| output layers | 35.7% / 0.9408 | 90.6% / 0.5665 | 117% / 0.3166 |
| physical contact embedding | 57.2% / 0.8754 | 79.3% / 0.6751 | 111% / 0.3430 |

At native mixed timestep and 1x, the per-group combined C2 gradient cosines with B are all at least 0.9999. At t=49 they are lower: about 0.54 for the diffusion MLP, 0.63 for the MAR transformer and other shared parameters, 0.59 for the physical embedding, and 0.24 for output layers. The full gradient and per-group AdamW rows are in the compact CSVs.

## Movement quality, block support, and interpretation

- C2 does not act only on coherent movement. In mixed AIR underprediction, 64x increases coherent block amplitude by 0.0114 m/s [0.00874, 0.0153] and centered variation by 0.00419 m/s [0.00306, 0.00551]; mixed SLIDE underprediction rises by 0.000846 m/s coherent amplitude and 0.000208 m/s variation. Jitter also rises, so the movement increment is partly high-frequency variation, not solely coherent travel.
- The mixed training replay contains 2,960 persistent-SLIDE block observations across 122 sources after the native repeated-diffusion layout. Of these, 372 blocks have at least four edges; 1,620 are singleton blocks. These are blocks, not independent episodes, and repeated diffusion replicas are not independent sources. The source-level summaries therefore remain the inferential unit.
- The frozen C2 amplitude score can reward increased speed even when the reference-relative stratum is already overpredicted. This is observed: overpredicted AIR and SLIDE speed-error changes are negative at every mixed precision, and the error worsens further as precision rises. Direction reversal remains structurally ambiguous for C2. The zero-norm feature convention also gives no movement-restoring gradient at exactly stationary prediction with a nonzero reference.
- No FID, full generation panel, or sustained training was run. A one-step reduction in reconstruction loss is not a generation-quality result. The 100-update or long-horizon effects cannot be inferred from this frozen update.

## Decisions

1. **Does stronger C2 change AdamW displacement?** Yes. In mixed timestep the update-vector difference rises from 1.0% at 1x to 38.6% at 64x. At fixed high noise the change is larger; t=49 is already 82.8% at 1x.
2. **Does it restore insufficient AIR movement?** For fixed underpredicted AIR sources, yes at the local one-step level: the AIR speed-error reduction versus B is positive and grows with precision. However, it also further increases speed error for overpredicted AIR sources and does not produce a resolved mixed whole-foot-clearance improvement.
3. **Does it restore insufficient SLIDE movement?** It improves the underpredicted SLIDE stratum at 16x and 64x in the mixed replay, but worsens overpredicted SLIDE. Absolute mixed SLIDE speed increments are not statistically resolved across batches.
4. **Does it preserve STICK correction?** Not reliably. Mixed mean STICK loss still decreases at all precisions, but the 64x decrease is near zero and its interval includes zero. The mean STICK loss change first turns positive at 16x for t=12 and at 4x for t=24, t=40, and t=49; these intervals include zero with three training batches. STICK speed also increases with high-noise updates.
5. **Does it improve reference-relative error?** Only selectively. Underpredicted AIR/SLIDE improve; overpredicted AIR/SLIDE worsen. Net displacement error improves for underpredicted AIR in mixed replay; mixed SLIDE displacement intervals are small and often include zero.
6. **Is movement coherent or jitter?** Both. Coherent amplitudes rise, but variation, acceleration/jitter, root travel, and whole-body speed rise too. The term does not isolate the intended non-STICK support motion after shared-parameter and AdamW transformations.
7. **Is high-noise STICK conflict material?** Yes at stronger precision. Candidate updates diverge sharply from B and actual STICK loss turns upward at moderate precision, beginning at 4x for t=24/40/49 and 16x for t=12.
8. **Does reconstruction worsen?** Actual reconstruction loss still decreases after every tested one-step candidate. The decrease is smaller than B as precision rises; this is a reduced improvement, not an observed one-step increase. No perceptual quality panel was evaluated.
9. **Does auxiliary likelihood decrease without motion improvement?** Yes. Mean AIR NLL decreases at every fixed timestep/precision, while low-noise t=0/1 AIR speed and clearance sometimes move slightly downward, and mixed whole-foot-clearance changes remain unresolved.
10. **Which precision should advance?** None above 1x is sufficiently supported. 4x is the smallest tested increase, but it already produces high-noise STICK conflict and worsens overpredicted movement. 16x/64x amplify those tradeoffs; 64x nearly removes the mixed STICK-loss decrease. This recommendation is limited to the frozen one-step evidence and does not prove that longer training could not behave differently.

## Artifacts

Compact summaries and per-source rows are under `results/stronger_c2/final/`; `results/stronger_c2/mixed/` preserves the staged mixed-only milestone. The uncompressed replay CSVs and large compressed per-block detail remain on the server at `/disk2/janine/mardm_frozen_velocity_counterbalance/stronger_c2/final_mixed` and `/disk2/janine/mardm_frozen_velocity_counterbalance/stronger_c2/final_fixed`. The very large `source_movement_blocks.csv.gz` is deliberately kept out of Git; per-source summaries are committed. No checkpoint is committed.

Reproduce a fixed-timestep replicate with:

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --replicate 0 --split train --device cuda:0 --batch-size 64 \
  --conditions 0,1,12,24,40,49 --stronger-c2-only \
  --out /disk2/janine/mardm_frozen_velocity_counterbalance/stronger_c2/final_fixed
```

The mixed condition uses `--conditions mixed` and `final_mixed`; the validation replay uses `--replicate 3 --split val --device cuda:3`. The exact SHA-256 values and sizes for all saved raw replay CSVs and provenance files are in `results/stronger_c2/final/server_artifact_manifest.json`.
