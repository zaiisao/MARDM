# B_SIT update-191,500 full-test evaluation (incremental)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/B_SIT/latest.tar`  
SHA-256: `aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`  
Weights: EMA (`ema_mardm`); update 191,500; MARDM-SiT-XL, trained from scratch with seed 3407 and batch size 64. This is a mature reference, not a stage-matched comparison to update 24,895.

Protocol: deterministic HumanML3D test caption entries, 4,648 dataset items, seed 3407, MAR=18, CFG=4.5, temperature=1, native SiT transport sampler, retrieval groups of 32. The test text file contains 4,384 motion IDs; caption expansion yields the 4,648 evaluation entries. Motion chunks are generated on GPUs 1–3. Training on GPU 0 was not touched. Physical scoring uses saved motions on CPU.

As of 2027-01-01 07:04 KST, **2,944 unique dataset indices** have completed CPU scoring (63.34% of 4,648). FID, retrieval, matching distance, diversity and CLIP aggregation remain pending until all chunks finish. The archived tensors and per-motion rows are merged by dataset index, so rescoring is idempotent and rejects duplicate indices within a chunk.

## Generated and ground-truth physical metrics

Means across the same 2,688 caption-expanded test entries:

| Metric | Generated | Ground truth | Generated − GT |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3750 | 0.3287 | +0.0463 |
| Root path length (m) | 2.4667 | 2.1805 | +0.2862 |
| Mean joint velocity (m/s) | 0.5355 | 0.4437 | +0.0917 |
| Mean joint acceleration (m/s²) | 3.9549 | 2.8007 | +1.1541 |
| Joint jerk RMS (m/s³) | 123.2064 | 83.9829 | +39.2234 |
| Foot sliding proxy speed (m/s) | 0.2542 | 0.1247 | +0.1294 |
| Geometric contact proxy fraction | 0.6526 | 0.7381 | −0.0855 |
| Geometric contact proxy episode duration (s) | 1.0520 | 2.1046 | −1.0526 |
| Joint-center penetration fraction | 0.0296 | 0.0000 | +0.0296 |

Foot sliding and contact coverage/duration are **geometric proxies** (distal joint height and vertical speed), not actual HumanML3D contact labels.

## Paired subset versus corrected geometric-loss update 24,895

These are the **2,688 matching dataset indices**, clustered by source motion for bootstrap intervals. Differences are geometric-loss update 24,895 minus B_SIT update 191,500. This is not stage matched and cannot attribute differences to the geometric losses.

| Metric | B_SIT 191,500 | Geometric 24,895 | Difference (95% source CI) | Relative |
|---|---:|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3750 | 0.2572 | −0.1178 (−0.1279, −0.1075) | −31.4% |
| Root path length (m) | 2.4667 | 1.6856 | −0.7811 (−0.8440, −0.7152) | −31.7% |
| Joint velocity mean (m/s) | 0.5355 | 0.4397 | −0.0958 (−0.1068, −0.0842) | −17.9% |
| Joint acceleration mean (m/s²) | 3.9549 | 5.9798 | +2.0249 (+1.9249, +2.1220) | +51.2% |
| Joint jerk RMS (m/s³) | 123.2064 | 215.6374 | +92.4310 (+88.4776, +96.1776) | +75.0% |
| Foot sliding proxy speed (m/s) | 0.2542 | 0.4388 | +0.1846 (+0.1755, +0.1935) | +72.6% |
| Geometric contact proxy fraction | 0.6526 | 0.4535 | −0.1992 (−0.2061, −0.1921) | −30.5% |
| Geometric contact proxy duration (s) | 1.0520 | 0.1011 | −0.9510 (−1.0151, −0.8885) | −90.4% |
| Joint-center penetration fraction | 0.0296 | 0.0629 | +0.0333 (+0.0314, +0.0352) | +112.7% |

Per-motion physical measurements are in `B_SIT_u191500_ema/per_motion.csv`; paired results are in `B_SIT_u191500_ema/paired_to_geom_update24895_partial.csv`. Saved generated-motion chunks are on the research server at `/disk2/janine/mardm_geometric_losses/historical_comparison/B_SIT_u191500_ema/run/`.
