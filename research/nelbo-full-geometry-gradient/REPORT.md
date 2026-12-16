# Full geometry-gradient J3 experiment report

## Result

Removing `geometry.detach()` restored a large direct B gradient to the geometry posterior. At common initialization, mean geometry-posterior B norm was `537.6` in G1 versus `0.85` in G0; at the detached NELBO J3 step-1000 checkpoint it was `594.4` versus `0.12`. After the new G1 training run, post-training G1 B was `530.0` (direct-only `530.0`) versus `0.15` indirect-only, while geometry-posterior −C averaged `1107.4`; B/−C was `0.479`. The direct term remained meaningful after training, although −C remained about 2.1 times larger in gradient norm.
The generator-side B gradient remains small relative to A after training: mean norms were `2,245` versus `142,751` (B/A `0.0157`), with cosine `0.016`; the restored direct path acts on the geometry posterior. Geometry B versus −C had mean cosine `−0.199`, indicating some opposing directions.

The offline audit used identical batches, captions, valid lengths, sampled geometry, FFBS paths, fixed diffusion timesteps and RNG resets across G0/G1/G2. Maximum relative forward-term difference was below `4.2e-7`; maximum relative G1−(G0+G2) gradient error was below `1.5e-7`. The direct/indirect cosine was mildly negative on average (−0.265 at initialization; −0.179 at the detached J3 checkpoint; −0.122 after G1 training), with the indirect component much smaller.

## Controlled training

One J3 run used the same common P0/P3 initialization, HumanML3D train split, seed `2026121601`, batch size 4, 1,000 updates, AdamW settings, learning rates, 75-step warmup, and EMA decay `0.99` as the detached-geometry NELBO run. It ran on an NVIDIA RTX A6000 (`cuda:0`). Audits and raw/EMA panel generation were parallelized across GPUs 0 and 2. Checkpoints at steps 0, 100, 300, and 1,000 are outside Git.

Logged objective terms are summarized below; full per-update terms are in `results/training.jsonl`.

| Term (nats) | Mean | Final update |
|---|---:|---:|
| A | -18562.29 | -24715.77 |
| B | -1194.28 | -1555.05 |
| C | 551.34 | 1227.55 |
| D | 9.24 | 6.90 |
| total | -20298.68 | -27491.48 |

All 1,000 log rows were finite; gradient clipping was never applied. Mean/max unclipped gradient norm was `45693.2 / 301709.4`. Mean native reconstruction MSE diagnostic was `0.00587`; final was `0.00279`. The maximum absolute float-rounding residual for `A+B−C+D` was `0.00498`.

Geometry posterior raw KL averaged `4.72` (range `0.94`–`25.64`); recorded-motion log-partition diagnostic averaged `275.7` (range `-5922.3`–`1322.3`). The six encoded geometry-coordinate means, averaged over the first versus last 20 updates, were: `-0.100, -0.518, 0.853, -0.188, 1.417, 0.035` → `-0.148, -0.492, 0.719, -0.217, 1.422, 0.017`. Per-update logs contain squared Cholesky diagonal entries (a variance component, not the full marginal variance): `0.000135, 0.000060, 0.000366, 0.000041, 0.000159, 0.000068` → `0.000163, 0.000070, 0.000533, 0.000035, 0.000187, 0.000063`. Full marginal covariance diagonals were separately evaluated on a fixed seeded four-motion batch at saved checkpoints.

| Checkpoint | Mean q coordinate vector | Mean marginal variance | Min–max marginal variance |
|---:|---|---:|---:|
| 0 | `-0.085, -0.527, 0.854, -0.180, 1.410, 0.030` | 0.000192 | 0.000037–0.000923 |
| 100 | `-0.088, -0.525, 0.848, -0.180, 1.412, 0.031` | 0.000189 | 0.000034–0.000918 |
| 300 | `-0.101, -0.515, 0.827, -0.183, 1.417, 0.035` | 0.000176 | 0.000030–0.000871 |
| 1000 | `-0.128, -0.504, 0.725, -0.204, 1.411, 0.012` | 0.000228 | 0.000037–0.001370 |

Marginal variances remain positive and similar in scale; their mean rises from `0.000192` at step 0 to `0.000228` at step 1,000. This fixed-batch check indicates no covariance collapse, but is not a standalone anatomical validity test.

## Fixed-panel evaluation

Raw and EMA step-1000 outputs use the existing 80-case panel (8 motions × 5 plans × 2 seeds; MAR 18, CFG 4.5, temperature 1). The reference is the already completed detached-geometry NELBO J3 run; it was not retrained. FID compares 80 generated motions with 256 real dev motions.

| Metric | Detached raw | Full-gradient raw | Detached EMA | Full-gradient EMA |
|---|---:|---:|---:|---:|
| Motion encoder FID ↓ | 9.9292 | 10.5875 | 9.3535 | 9.6478 |
| CLIP text-motion alignment ↑ | 0.6585 | 0.6685 | 0.6566 | 0.6562 |
| Matching distance ↓ | 3.3818 | 3.2588 | 3.3125 | 3.2591 |
| Sticking support speed (m/s) ↓ | 0.6121 | 0.6254 | 0.6188 | 0.6180 |
| Sliding support speed (m/s) ↓ | 0.7990 | 0.7978 | 0.8008 | 0.7958 |
| Mean penetration (mm) ↓ | 0.2401 | 0.2555 | 0.1564 | 0.1518 |
| Maximum penetration (mm) ↓ | 13.1213 | 13.8071 | 12.0842 | 12.2912 |
| Penetration >1mm (%) ↓ | 3.8139 | 4.0371 | 2.0315 | 1.9508 |
| Joint acceleration RMS (m/s²) ↓ | 4.2127 | 4.2824 | 4.2530 | 4.2672 |
| Root horizontal path (m) | 2.2978 | 2.3484 | 2.2848 | 2.2565 |
| Local joint path (m/joint) | 2.4612 | 2.4971 | 2.4304 | 2.4261 |

Raw FID rose from `9.929` to `10.588`; EMA FID rose from `9.354` to `9.648`. Alignment and matching-distance results were mixed. The panel does not show a broad quality improvement from restoring the direct gradient.

### Paired sticking-speed changes

| Variant / subset | Cases | Mean Δ sticking speed (m/s) | Median Δ (m/s) |
|---|---:|---:|---:|
| raw / all | 80 | 0.0133 | 0.0028 |
| raw / root_movement_decreased | 30 | -0.0046 | -0.0048 |
| raw / root_movement_within_10_percent | 67 | 0.0019 | 0.0022 |
| ema / all | 80 | -0.0008 | -0.0020 |
| ema / root_movement_decreased | 45 | -0.0073 | -0.0062 |
| ema / root_movement_within_10_percent | 76 | -0.0009 | -0.0027 |

Root movement was within ±10% of the detached run for 67/80 raw and 76/80 EMA cases. On those subsets, mean sticking-speed change was `0.0019` m/s raw and `-0.0009` m/s EMA. Paired results are in the per-case CSVs.

Ground-truth mean root path/local joint path were `2.107` m / `1.968` m per joint. Full-gradient raw was `2.348` / `2.497`; EMA was `2.256` / `2.426`. Raw movement increased slightly versus the detached baseline; EMA root/local movement changed by about −1.2%/−0.2%, so the panel does not indicate additional substantial movement suppression. Generated local movement remained above the ground-truth panel mean in both arms.

## Checkpoints and artifacts

- G1 implementation: commit `b7b5825`; evaluation tooling: `0dc8e49`.
- Step-1000 full-gradient checkpoint SHA-256: `d5d43f7f32764ac6fba04a4987a7ba2933c05292f45dff2f41a2c5b99b084065`.
- Detached NELBO J3 baseline checkpoint SHA-256: `d255fb4bf91f14fa7d6472d16d14444e0e3a301dde8e2b59a61c5153fca69763`.
- Training log/summary, evaluation summary, raw/EMA per-motion metrics, paired-change CSVs, and post-training gradient audit are tracked under this directory.
- All checkpoint binaries and generated arrays remain in `/disk4/jaehoon/physmard_full_geometry_gradient_20261217/J3`; none are tracked.
