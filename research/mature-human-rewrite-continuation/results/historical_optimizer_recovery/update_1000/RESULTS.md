# Update 1000 results

Evaluation uses the same 256 length-stratified test motions, seed 58021, matched deployment-prior contact plans, CFG 1, 18 MAR iterations and 50 DDPM steps as update 500. Paired movement/contact intervals use 20,000 source resamples. Per-motion CSV/JSON values and the runner’s nine-prompt diagnostics are included.

## Generation quality

| weights | FID | R-Precision@1 | matching distance | CLIP alignment | diversity |
|---|---:|---:|---:|---:|---:|
| A_raw | 1.6703 | 0.3047 | 4.3001 | 0.5276 | 8.8778 |
| B_raw | 2.4308 | 0.3125 | 4.4987 | 0.5182 | 8.6315 |
| A_ema | 1.2188 | 0.3320 | 4.2639 | 0.5390 | 8.6794 |
| B_ema | 1.4091 | 0.3242 | 4.2931 | 0.5371 | 8.6054 |

Both raw models drift farther from initialization on FID, with B worse than A. EMA keeps A relatively near the mature baseline (FID 1.2188 versus 1.2515 at initialization), while B EMA is worse (1.4091). This is a fixed-panel estimate, not a significance test for FID.

## Absolute and paired physical/movement measures

| metric | A raw | B raw | Δ raw [95% CI] | A EMA | B EMA | Δ EMA [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Prescribed sticking support speed (m/s) | 0.3361 | 0.3008 | -0.0353 [-0.0457, -0.0262] | 0.3423 | 0.3214 | -0.0209 [-0.0301, -0.0141] |
| Sticking-interval net displacement (m) | 0.2010 | 0.1735 | -0.0274 [-0.0379, -0.0188] | 0.2195 | 0.2048 | -0.0147 [-0.0187, -0.0112] |
| Ground-contact coverage, 1 SD | 0.6935 | 0.6966 | +0.0030 [-0.0033, +0.0090] | 0.7224 | 0.7264 | +0.0040 [+0.0017, +0.0065] |
| Ground-contact coverage, 2 SD | 0.9435 | 0.9489 | +0.0054 [+0.0029, +0.0082] | 0.9482 | 0.9502 | +0.0020 [+0.0011, +0.0031] |
| Root speed (m/s) | 0.3155 | 0.2820 | -0.0335 [-0.0450, -0.0246] | 0.3091 | 0.2931 | -0.0160 [-0.0210, -0.0120] |
| Root travel (m) | 1.8788 | 1.6454 | -0.2334 [-0.3060, -0.1727] | 1.8994 | 1.7907 | -0.1087 [-0.1375, -0.0840] |
| Root-relative joint speed (m/s) | 0.2063 | 0.1929 | -0.0134 [-0.0170, -0.0103] | 0.2129 | 0.2066 | -0.0063 [-0.0082, -0.0048] |
| Root-relative joint ROM (m) | 0.2736 | 0.2619 | -0.0117 [-0.0147, -0.0090] | 0.2845 | 0.2800 | -0.0045 [-0.0066, -0.0028] |
| Airborne foot speed (m/s) | 0.9849 | 0.9851 | -0.0276 [-0.0481, -0.0074] | 0.9547 | 0.9389 | -0.0201 [-0.0318, -0.0091] |
| Near-ground high-frequency support jitter (m/s) | 0.1491 | 0.1398 | -0.0093 [-0.0124, -0.0063] | 0.1481 | 0.1429 | -0.0052 [-0.0071, -0.0033] |
| Mean ground penetration (m) | 0.0070 | 0.0073 | +0.0003 [+0.0002, +0.0004] | 0.0060 | 0.0061 | +0.0001 [+0.0000, +0.0001] |

At update 1000, B reduces prescribed sticking speed by 0.0353 m/s (10.5%) in raw weights and 0.0209 m/s (6.1%) in EMA. Raw B also reduces root travel 12.4%, root-relative joint speed 6.5%, ROM 4.3%, and near-ground high-frequency support jitter 6.2%. EMA reductions are smaller but persist: root travel 5.7%, root-relative joint speed 3.0%, ROM 1.6%, and support jitter 3.5%. Ground-contact coverage improves modestly in EMA but the raw paired interval includes zero. Mean penetration rises slightly in both B comparisons. The observed sticking gain is therefore accompanied by less locomotion/articulation; this is more pronounced in raw weights.

## Training behavior

The arms have matching data/index/timestep hashes through update 1000: `True`. Clipping activated on 1000/1000 A and 1000/1000 B updates. Mean preclip norms are 34980 and 34988. The reconstruction losses remain matched closely; the physical arm’s separate physical objective is active only in B.
