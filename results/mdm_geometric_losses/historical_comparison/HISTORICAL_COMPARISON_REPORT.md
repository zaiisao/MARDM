# Historical checkpoint comparison: MARDM geometric losses and PhysMARD

All listed full-panel results use the same 4,648 caption-expanded HumanML3D test entries, seed 3407, EMA weights, MAR18, CFG4.5, temperature1, retrieval groups32, and native sampler for the checkpoint family. FID is computed once from pooled full-panel embeddings, not averaged across shards. Physical measures are the current geometric proxies; they are not contact-label readouts.

## Full-panel results

| Model | Checkpoint / updates | Cumulative exposure | FID | R@1 / R@2 / R@3 | Match dist. | Diversity | CLIP | Root speed (m/s) | Path (m) | Joint vel. (m/s) | Accel (m/s²) | Jerk RMS (m/s³) | Foot slide proxy (m/s) | Geom contact fraction | Proxy duration (s) | Penetration fraction |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Corrected MARDM-SiT-XL, geometric losses | 24895 | 24895 | 4.2322 | 0.3406/0.5142/0.6291 | 4.2921 | 8.5874 | 0.4904 | 0.2592 | 1.7024 | 0.4407 | 5.9669 | 215.43 | 0.4408 | 0.4527 | 0.1008 | 0.0626 |
| Vanilla MARDM-SiT-XL B_SIT | 191500 | 191500 | 0.5641 | 0.4899/0.6831/0.7881 | 3.3065 | 10.3115 | 0.6348 | 0.3713 | 2.4569 | 0.5302 | 3.8992 | 121.25 | 0.2507 | 0.6550 | 1.1081 | 0.0300 |
| Vanilla MARDM-DDPM-XL C_DDPM_Z0 | 191500 | 191500 | 0.5575 | 0.4731/0.6611/0.7608 | 3.4320 | 10.3998 | 0.6173 | 0.3602 | 2.3804 | 0.5182 | 3.8884 | 123.73 | 0.2500 | 0.6607 | 1.0713 | 0.0329 |
| Historical PhysMARD B_physics | 2000 | 14000 | 0.6387 | 0.4804/0.6760/0.7754 | 3.3592 | 10.2286 | 0.6315 | 0.3834 | 2.5173 | 0.5458 | 4.1272 | 134.22 | 0.2806 | 0.6499 | 0.8263 | 0.0348 |
| Human-rewrite PhysMARD | 2000 | 14000 | 0.7457 | 0.4587/0.6607/0.7648 | 3.4313 | 10.0601 | 0.6282 | 0.3600 | 2.3640 | 0.5171 | 3.7702 | 117.18 | 0.2854 | 0.6761 | 0.7415 | 0.0296 |
| Five-objective continuation A | 2100 | 14100 | 0.6318 | 0.4796/0.6771/0.7775 | 3.3548 | 10.2355 | 0.6316 | 0.3850 | 2.5270 | 0.5470 | 4.1271 | 133.98 | 0.2807 | 0.6499 | 0.8339 | 0.0346 |
| Five-objective continuation C | 2100 | 14100 | 0.6321 | 0.4809/0.6779/0.7782 | 3.3542 | 10.2360 | 0.6315 | 0.3850 | 2.5276 | 0.5471 | 4.1279 | 133.96 | 0.2808 | 0.6498 | 0.8328 | 0.0346 |
| Five-objective continuation D | 2100 | 14100 | 0.6328 | 0.4804/0.6773/0.7771 | 3.3550 | 10.2366 | 0.6316 | 0.3851 | 2.5280 | 0.5471 | 4.1277 | 133.94 | 0.2806 | 0.6499 | 0.8322 | 0.0346 |

## Interpretation and comparability

- The strongest direct question is not resolved by an exact vanilla stage match: the B_SIT update-24,000 checkpoint bytes are unavailable. Its saved update-24k manifest does not contain enough state to reevaluate this panel. The available B_SIT u191,500 row is a mature reference, 166,605 updates beyond the corrected geometric-loss checkpoint at u24,895.
- The corrected geometric-loss run is from scratch at u24,895. The historical PhysMARD B_physics and human-rewrite checkpoints each add 2,000 updates to a pretrained z0u_A update-12,000 model (~14k cumulative), and are separate continuation trajectories. They are not 2k-from-scratch comparators.
- Five-objective A/C/D are 100-update continuations from the same historical PhysMARD B_physics update-2,000 checkpoint (~14,100 cumulative from the 12k base). Their shared inference panel shows very small differences in FID and aggregate physical metrics; these are not vanilla MARDM training-stage comparisons.
- On this panel the corrected geometric-loss model has higher FID and lower retrieval/alignment than the mature from-scratch vanilla references. Its physical proxy values are also materially different. Because exposure and in one case architecture differ, this is not a causal estimate of the geometric losses.
- For physical definitions and per-motion details, use each model folder’s `summary.json` and `per_motion.csv`. `comparison_summary.csv` retains checkpoint hashes and protocol notes. D’s new source-clustered paired comparisons cover A, C and the existing references.
