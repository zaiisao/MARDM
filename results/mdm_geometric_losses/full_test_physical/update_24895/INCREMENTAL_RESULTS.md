# Full-test physical metrics — incremental shard 0

**Status timestamp:** 2027-01-01 06:17:55 KST  
**Checkpoint:** corrected-run EMA, update 24,895  
**Checkpoint snapshot SHA-256:** `3fc7cd913dbaeaa61212220ef5fd2d2f9675ec38d0efd04edd5b6e10a41a6cd2`  
**Coverage:** 1,568 / 4,648 HumanML3D test-set entries (33.73%). These are the first completed distributed shard, not the earlier 256-prompt panel. The 256-prompt panel and this full-test evaluation have different samples; no matched comparison is implied.

Metrics were calculated offline on CPU from the completed shard motion tensor using the existing `evaluate_physical_panel.summarize_motion` definitions. The matching recorded test motion was reconstructed from the same dataset index, deterministic per-index crop/caption seed, and evaluator normalization. Rows are one per evaluator test entry; this is not source-ID-balanced.

| Metric | Generated | Recorded test motion | Difference |
|---|---:|---:|---:|
| Root horizontal speed (cm/s) | 25.59 | 32.69 | -7.10 |
| Root horizontal path (m) | 1.668 | 2.158 | -0.490 |
| Mean joint velocity (m/s) | 0.441 | 0.441 | -0.00003 |
| Mean joint acceleration (m/s²) | 5.987 | 2.783 | +3.204 |
| Foot sliding proxy speed (cm/s) | 43.88 | 12.11 | +31.78 |
| Geometric contact proxy fraction | 45.17% | 74.01% | -28.84 pp |
| Geometric contact proxy episode duration (s) | 0.101 | 2.139 | -2.038 |
| Joint-center penetration fraction | 6.30% | 0.00% | +6.30 pp |
| Jitter, joint jerk RMS (m/s³) | 216.45 | 84.62 | +131.83 |

The contact fraction/duration and sliding values are geometric low-and-slow proxies: decoded distal foot joints 10/11 are considered in proxy contact when height is below 8 cm and absolute vertical speed is below 10 cm/s. They are **not** HumanML3D contact labels. Penetration is the fraction of ankle/distal-foot joint centers (7, 8, 10, 11) below ground height zero.

This is a partial shard aggregate. `per_motion.csv` and `summary.json` contain its exact rows and machine-readable values. The next shard can be added idempotently by dataset index; overlap is rejected by the scorer.
