# Full-test physical metrics — incremental shards 0–1

**Status timestamp:** 2027-01-01 06:18:39 KST  
**Checkpoint:** corrected-run EMA, update 24,895  
**Checkpoint snapshot SHA-256:** `3fc7cd913dbaeaa61212220ef5fd2d2f9675ec38d0efd04edd5b6e10a41a6cd2`  
**Coverage:** 3,112 / 4,648 HumanML3D test-set entries (66.95%). These are completed portions of the full-test FID run, not the earlier 256-prompt panel. The samples differ, so this is not a matched comparison.

Metrics were calculated offline on CPU using the existing `evaluate_physical_panel.summarize_motion` definitions. Ground truth was reconstructed from the same test entry and deterministic per-index crop/caption seed as inference. Means below weight each evaluator test entry equally; they are not source-ID-balanced.

| Metric | Generated | Recorded test motion | Difference |
|---|---:|---:|---:|
| Root horizontal speed (cm/s) | 25.87 | 32.36 | -6.49 |
| Root horizontal path (m) | 1.710 | 2.159 | -0.449 |
| Mean joint velocity (m/s) | 0.439 | 0.436 | +0.003 |
| Mean joint acceleration (m/s²) | 5.949 | 2.750 | +3.199 |
| Foot sliding proxy speed (cm/s) | 44.18 | 12.55 | +31.63 |
| Geometric contact proxy fraction | 45.38% | 73.97% | -28.59 pp |
| Geometric contact proxy episode duration (s) | 0.101 | 2.136 | -2.035 |
| Joint-center penetration fraction | 6.29% | 0.00% | +6.29 pp |
| Jitter, joint jerk RMS (m/s³) | 215.06 | 82.46 | +132.60 |

The contact fraction/duration and sliding speed are geometric low-and-slow proxies: decoded distal foot joints 10/11 are considered in proxy contact when height is below 8 cm and absolute vertical speed is below 10 cm/s. These are **not** HumanML3D contact labels. Penetration is the fraction of ankle/distal-foot joint centers (7, 8, 10, 11) below ground height zero.

Per-motion values are in `per_motion.csv`; machine-readable aggregate, FID values, and artifact identity are in `summary.json`. Additional finished shards are merged idempotently by dataset index, with duplicate indices rejected.
