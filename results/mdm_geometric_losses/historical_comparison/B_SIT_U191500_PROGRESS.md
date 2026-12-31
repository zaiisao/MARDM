# Vanilla MARDM-SiT B_SIT full-test evaluation

## Checkpoint and protocol

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/B_SIT/latest.tar`  
SHA-256: `aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`  
Raw/EMA: EMA (`ema_mardm`), update 191,500; MARDM-SiT-XL from scratch, seed 3407, batch size 64. It is a mature reference, **not stage matched** to the corrected geometric-loss checkpoint at update 24,895.

Evaluation: 4,648 caption-expanded HumanML3D test entries (4,384 motion IDs), seed 3407, MAR=18, CFG=4.5, temperature=1, native SiT transport sampler, retrieval groups of 32, deterministic sample-indexed draws. The distributed evaluator completed across GPUs 1–3; GPU 0 training was not touched. It reported 2,336.6 s total wall time (38 min 57 s), maximum inference batch 128, and 0.162 s for global FID calculation. Physical scoring was performed on CPU from saved motion archives.

Checkpoint-stage comparability: the exact B_SIT update-24,000 checkpoint was not found. This update-191,500 checkpoint is the nearest available vanilla MARDM-SiT baseline, but the training exposure differs substantially.

## Motion quality metrics

| Metric | B_SIT EMA |
|---|---:|
| FID (one full-panel calculation) | 0.56409 |
| R-Precision top-1 / top-2 / top-3 | 0.48989 / 0.68309 / 0.78808 |
| Matching distance | 3.30647 |
| Diversity | 10.31152 |
| CLIP alignment | 0.63481 |

Real reference values from the same panel: R-Precision 0.50538 / 0.69923 / 0.79346; matching distance 3.25480; diversity 9.96027; CLIP alignment 0.64278. The evaluator produced one full-test FID, not a 20-repeat benchmark.

## Physical metrics and same-panel ground truth

The table reports means over all 4,648 entries. Foot sliding and contact duration/coverage are **geometric proxies**, defined by distal joint height and vertical speed; they are not actual HumanML3D contact labels.

| Metric | Generated | Ground truth | Generated − GT |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3713 | 0.3250 | +0.0463 |
| Root path length (m) | 2.4569 | 2.1591 | +0.2978 |
| Mean joint velocity (m/s) | 0.5302 | 0.4397 | +0.0904 |
| Mean joint acceleration (m/s²) | 3.8992 | 2.7637 | +1.1356 |
| Joint jerk RMS (m/s³) | 121.2535 | 82.2640 | +38.9895 |
| Foot sliding proxy speed (m/s) | 0.2507 | 0.1250 | +0.1257 |
| Geometric contact proxy fraction | 0.6550 | 0.7401 | −0.0851 |
| Geometric contact proxy episode duration (s) | 1.1081 | 2.1549 | −1.0468 |
| Joint-center penetration fraction | 0.0300 | 0.0000 | +0.0300 |

## Full-panel paired comparison with geometric-loss update 24,895

The comparison uses the same 4,648 dataset indices and source-clustered bootstrap intervals. Differences are geometric-loss update 24,895 minus B_SIT update 191,500. Because these checkpoints are at very different stages, this is **descriptive, not a stage-matched or causal comparison**.

| Metric | B_SIT 191,500 | Geometric 24,895 | Difference (95% source CI) | Relative |
|---|---:|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3713 | 0.2592 | −0.1121 (−0.1200, −0.1042) | −30.2% |
| Root path length (m) | 2.4569 | 1.7024 | −0.7546 (−0.8078, −0.7026) | −30.7% |
| Joint velocity mean (m/s) | 0.5302 | 0.4407 | −0.0895 (−0.0984, −0.0811) | −16.9% |
| Joint acceleration mean (m/s²) | 3.8992 | 5.9669 | +2.0677 (+1.9885, +2.1404) | +53.0% |
| Joint jerk RMS (m/s³) | 121.2535 | 215.4325 | +94.1790 (+91.1520, +97.0676) | +77.7% |
| Foot sliding proxy speed (m/s) | 0.2507 | 0.4408 | +0.1902 (+0.1833, +0.1969) | +75.9% |
| Geometric contact proxy fraction | 0.6550 | 0.4527 | −0.2023 (−0.2076, −0.1966) | −30.9% |
| Geometric contact proxy duration (s) | 1.1081 | 0.1008 | −1.0072 (−1.0608, −0.9532) | −90.9% |
| Joint-center penetration fraction | 0.0300 | 0.0626 | +0.0327 (+0.0311, +0.0342) | +108.9% |

Artifacts: `B_SIT_u191500_ema/per_motion.csv`, `B_SIT_u191500_ema/summary.json`, and `B_SIT_u191500_ema/paired_to_geom_update24895_partial.csv` (filename retained from the incremental phase; it now contains all 4,648 entries). Generated tensors and evaluator embeddings are retained on the research server at `/disk2/janine/mardm_geometric_losses/historical_comparison/B_SIT_u191500_ema/run/`.
