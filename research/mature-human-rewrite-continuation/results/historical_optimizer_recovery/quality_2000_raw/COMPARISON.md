# Historical optimizer recovery: update 2,000 raw quality

Existing evaluation results from the matched 256-motion panel (`seed=58021`, CFG 1, 18 MAR iterations, 50 DDPM steps). No evaluation was regenerated.

| Metric | A: reconstruction-only | B: reconstruction + physics |
|---|---:|---:|
| FID (lower is better) | 0.9811 | 1.3579 |
| R-Precision top-1 | 0.3008 | 0.3047 |
| R-Precision top-2 | 0.4766 | 0.4492 |
| R-Precision top-3 | 0.5938 | 0.5586 |
| Matching distance (lower is better) | 4.3029 | 4.3824 |
| CLIP alignment score | 0.5277 | 0.5243 |
| Diversity | 8.9132 | 8.9004 |

Raw source JSONs are preserved adjacent to this table. A is `quality_A_raw_2000.json`; B is `quality_B_raw_2000.json`.
