# B_SIT update-191,500 full-test evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/B_SIT/latest.tar`  
SHA-256: `aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`  
Weights: EMA (`ema_mardm`); update 191,500; MARDM-SiT-XL, trained from scratch with seed 3407 and batch size 64. This is a mature reference, not a stage-matched comparison to update 24,895.

Protocol: deterministic HumanML3D test caption entries, 4,648 dataset items, seed 3407, MAR=18, CFG=4.5, temperature=1, native SiT transport sampler, retrieval groups of 32. The test text file has 4,384 motion IDs; caption expansion yields the 4,648 evaluation entries. Current motion shards are being produced on GPUs 1–3; training on GPU 0 was not touched. Physical metrics are computed from saved motion shards on CPU.

Fifteen completed shard chunks currently expose 1,920 unique evaluation entries (41.31%); 1,152 have been physically scored and published so far (24.78% of the full caption-entry panel). Additional generated chunks are processed idempotently by dataset index. FID and embedding metrics remain pending until all shards finish and embeddings can be aggregated globally.

| Physical metric (mean) | Generated, first 128 | Ground truth, same 128 | Difference |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3679 | 0.3317 | +0.0362 |
| Root path length (m) | 2.4049 | 2.2085 | +0.1964 |
| Joint velocity (m/s) | 0.5331 | 0.4484 | +0.0847 |
| Joint acceleration (m/s²) | 3.9697 | 2.8388 | +1.1309 |
| Joint jerk RMS (m/s³) | 123.87 | 85.04 | +38.83 |
| Foot sliding proxy speed (m/s) | 0.2488 | 0.1229 | +0.1258 |
| Geometric contact proxy fraction | 0.6487 | 0.7350 | -0.0863 |
| Joint-center penetration fraction | 0.0299 | 0.0000 | +0.0299 |

Contact coverage/duration and foot sliding here are geometric proxies based on distal-joint height and vertical speed, not actual HumanML3D contact labels. These are preliminary estimates from the first 128 caption entries only, not full-test aggregates.

Per-motion rows are in `B_SIT_u191500_ema/per_motion.csv`; the run output retains the original generated motion shards on the research server under `/disk2/janine/mardm_geometric_losses/historical_comparison/B_SIT_u191500_ema/run/`. The scored denominator is 1,152 of 4,648 entries (24.78%); more chunks are still being produced.
