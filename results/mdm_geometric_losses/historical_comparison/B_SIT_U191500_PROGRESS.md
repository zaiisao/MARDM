# B_SIT update-191,500 full-test evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/B_SIT/latest.tar`  
SHA-256: `aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`  
Weights: EMA (`ema_mardm`); update 191,500; MARDM-SiT-XL, trained from scratch with seed 3407 and batch size 64. This is a mature reference, not a stage-matched comparison to update 24,895.

Protocol: deterministic HumanML3D test caption entries, 4,648 dataset items, seed 3407, MAR=18, CFG=4.5, temperature=1, native SiT transport sampler, retrieval groups of 32. The test text file has 4,384 motion IDs; caption expansion yields the 4,648 evaluation entries. Current motion shards are being produced on GPUs 1–3; training on GPU 0 was not touched. Physical metrics are computed from saved motion shards on CPU.

The first six completed shard chunks cover 768 unique evaluation entries (16.52%); 384 have been physically scored and published so far. Additional generated chunks are processed idempotently by dataset index. FID and embedding metrics remain pending until all shards finish and embeddings can be aggregated globally.

| Physical metric (mean) | Generated, first 128 | Ground truth, same 128 | Difference |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3586 | 0.3264 | +0.0322 |
| Root path length (m) | 2.4247 | 2.2807 | +0.1440 |
| Joint velocity (m/s) | 0.5224 | 0.4433 | +0.0791 |
| Joint acceleration (m/s²) | 3.9252 | 2.7315 | +1.1937 |
| Joint jerk RMS (m/s³) | 121.99 | 80.64 | +41.35 |
| Foot sliding proxy speed (m/s) | 0.2570 | 0.1208 | +0.1362 |
| Geometric contact proxy fraction | 0.6587 | 0.7452 | -0.0864 |
| Joint-center penetration fraction | 0.0304 | 0.0000 | +0.0304 |

Contact coverage/duration and foot sliding here are geometric proxies based on distal-joint height and vertical speed, not actual HumanML3D contact labels. These are preliminary estimates from the first 128 caption entries only, not full-test aggregates.

Per-motion rows are in `B_SIT_u191500_ema/per_motion.csv`; the run output retains the original generated motion shards on the research server under `/disk2/janine/mardm_geometric_losses/historical_comparison/B_SIT_u191500_ema/run/`. The scored denominator is 384 of 4,648 entries (8.26%); more chunks are still being produced.
