# Update 500 results

The fixed panel contains 256 length-stratified test motions, with matched prompt order, seed 58021, sampled deployment-prior plans, CFG 1, 18 MAR iterations and 50 DDPM steps. Contact metrics use the same per-motion contact plan across A and B. Contact geometry is assessed at both 1 SD and 2 SD of the trained posterior height scale; source-paired bootstrap intervals use 20,000 resamples. Full per-motion values are in the adjacent JSON/CSV files.

## Generation quality

| weights | FID | R-Precision@1 | matching distance | CLIP alignment | diversity |
|---|---:|---:|---:|---:|---:|
| Mature initialization | 1.2515 | 0.3086 | 4.4763 | 0.5166 | 8.5471 |
| A_raw | 1.4737 | 0.3359 | 4.3387 | 0.5389 | 9.0800 |
| B_raw | 1.9367 | 0.3203 | 4.3974 | 0.5405 | 8.9772 |
| A_ema | 1.0957 | 0.3125 | 4.3384 | 0.5264 | 8.5582 |
| B_ema | 1.1426 | 0.3125 | 4.3218 | 0.5284 | 8.5223 |

At update 500, raw FID is worse than the mature initialization in both arms (especially B). EMA FID is lower than initialization in both arms; B EMA is slightly worse than A EMA on FID. This single fixed panel is descriptive and does not by itself resolve generation-quality significance.

## Physical and movement results

| quantity | A raw | B raw | B−A raw (95% CI) | A EMA | B EMA | B−A EMA (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Prescribed sticking support speed (m/s) | 0.3643 | 0.3316 | -0.0327 [-0.0401, -0.0260] | 0.3405 | 0.3330 | -0.0075 [-0.0098, -0.0054] |
| Sticking interval net displacement (m) | 0.2162 | 0.1925 | -0.0236 [-0.0315, -0.0172] | 0.2286 | 0.2225 | -0.0061 [-0.0096, -0.0035] |
| Ground-contact coverage, 1 SD | 0.6892 | 0.6995 | +0.0103 [+0.0054, +0.0151] | 0.7386 | 0.7422 | +0.0036 [+0.0022, +0.0053] |
| Ground-contact coverage, 2 SD | 0.9323 | 0.9380 | +0.0057 [+0.0039, +0.0075] | 0.9527 | 0.9537 | +0.0009 [+0.0005, +0.0014] |
| Root speed (m/s) | 0.3300 | 0.3036 | -0.0264 [-0.0326, -0.0208] | 0.3040 | 0.2975 | -0.0065 [-0.0084, -0.0048] |
| Root travel (m) | 1.9836 | 1.7960 | -0.1876 [-0.2384, -0.1442] | 1.9001 | 1.8579 | -0.0422 [-0.0533, -0.0323] |
| Root-relative joint speed (m/s) | 0.2204 | 0.2097 | -0.0107 [-0.0129, -0.0087] | 0.2159 | 0.2132 | -0.0027 [-0.0034, -0.0020] |
| Root-relative joint ROM (m) | 0.2799 | 0.2709 | -0.0090 [-0.0117, -0.0063] | 0.2910 | 0.2889 | -0.0022 [-0.0027, -0.0016] |
| Airborne foot speed (m/s) | 0.9986 | 0.9675 | -0.0329 [-0.0555, -0.0120] | 0.9106 | 0.9147 | -0.0098 [-0.0173, -0.0026] |
| Airborne clearance (m) | 0.0755 | 0.0767 | -0.0013 [-0.0029, +0.0000] | 0.0630 | 0.0640 | +0.0000 [-0.0004, +0.0005] |
| Near-ground high-frequency support jitter (m/s) | 0.1540 | 0.1441 | -0.0099 [-0.0128, -0.0073] | 0.1470 | 0.1452 | -0.0022 [-0.0034, -0.0009] |
| Mean ground penetration (m) | 0.0063 | 0.0065 | +0.0002 [+0.0001, +0.0003] | 0.0055 | 0.0055 | +0.0000 [+0.0000, +0.0000] |

At 1 SD, prescribed sticking support speed falls by 0.0327 m/s (9.0%) in raw and 0.0075 m/s (2.2%) in EMA. However, raw B also reduces root travel by 9.5%, root-relative joint speed by 4.9%, and root-relative ROM by 3.2%; EMA differences are smaller (2.2%, 1.3%, and 0.7%). High-frequency support jitter also falls modestly. The planted-foot gain is therefore accompanied by some movement reduction at this early checkpoint, more visible in raw weights. Both arms remain below the recorded reference on root travel and root-relative ROM. The decrease in speed alone is not treated as failure; sustained movement and articulation are reported separately.

## Training behavior

Both arms completed 500 updates with matching per-update data, index and diffusion-timestep hashes: `True`. Clipping activated on 500/500 A updates and 500/500 B updates. Mean preclip norms were 35115 and 35123; the median norms were 31733 and 31743. Both arms' update-500 reconstruction values are nearly identical; B's physical objective remains diagnostic and is added only in arm B's backward pass.
