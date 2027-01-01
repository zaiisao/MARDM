# Historical checkpoint comparison: PhysMARD B_physics update 2,000

**Status:** complete, 4,648/4,648 HumanML3D test caption entries. **Generated checkpoint:** `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`; SHA-256 `0158048de51d95c9a592909a78b07dfd97ab3cfdffcdbe8778584d75df0cc0c1`. Raw/EMA: EMA. Global update 2,000, epoch 6, offset 5,440. It continues from z0u_A update 12,000, so about 14,000 cumulative updates.

Protocol: seed 3407; test caption-expanded set 4,648; MAR18, CFG4.5, temperature 1; native DDPM ancestral 50 token steps; deployment contact prior (not oracle state labels); elapsed wall 990.3s. FID is one global full-test calculation from pooled embeddings, not an average of shard FIDs. GPU ranks used 1–3; training GPU0 was left untouched.

| Metric | PhysMARD generated | Ground truth, same 4,648 |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3834 | 0.3250 |
| Root path length (m) | 2.5173 | 2.1591 |
| Mean joint velocity (m/s) | 0.5458 | 0.4397 |
| Mean joint acceleration (m/s²) | 4.1272 | 2.7637 |
| Joint jerk RMS / jitter (m/s³) | 134.2219 | 82.2640 |
| Foot sliding proxy (m/s) | 0.2806 | 0.1250 |
| Geometric contact proxy fraction | 0.6499 | 0.7401 |
| Geometric contact proxy episode duration (s) | 0.8263 | 2.1549 |
| Joint-center penetration fraction | 0.0348 | 0.0000 |

| Quality metric | PhysMARD | Mature B_SIT, update 191,500 | Corrected geometric-loss checkpoint, update 24,895 |
|---|---:|---:|---:|
| FID | 0.6387 | 0.5641 | 4.2322 |
| R-Precision top 1/2/3 | 0.4804 / 0.6760 / 0.7754 | 0.4899 / 0.6831 / 0.7881 | 0.3406 / 0.5142 / 0.6291 |
| Matching distance | 3.3592 | 3.3065 | 4.2921 |
| Diversity | 10.2286 | 10.3115 | 8.5874 |
| CLIP alignment | 0.6315 | 0.6348 | 0.4904 |

The full point-value and source-paired physical tables are in `comparison_summary.csv`, `paired_to_B_SIT_partial.csv`, and `paired_to_geom_update24895_partial.csv`. Paired tables match the same 4,648 dataset indices and cluster caption/crop variants by underlying HumanML3D motion ID (4,198 source clusters). They report entry-weighted and source-balanced differences with source-cluster bootstrap intervals. The checkpoint comparisons are not stage-matched: B_SIT is a from-scratch update-191,500 model while PhysMARD has about 14,000 cumulative exposures; the update-24,895 geometric model is a different architecture/training objective. These are descriptive comparisons only.

**Metric semantics:** contact fraction/duration and foot sliding are geometric proxies, not ground-truth contact labels. Penetration tests joint-center y below ground; it is not mesh penetration.

Physical per-motion CSV SHA-256: `fce316d1fd52538d736c78c6828210bf57c7ec14643ba3fec68fd0d393ada520`. Saved motion tensors: `/disk2/janine/mardm_geometric_losses/historical_comparison/physB_update2000_u14k_ema/run/generated_motion_tensors.npz`; embeddings: `/disk2/janine/mardm_geometric_losses/historical_comparison/physB_update2000_u14k_ema/run/embeddings.npz`. Evaluation profile: generation 2860.1s total across ranks, latent sampling 2652.1s, AE decode 0.56s, embedding extraction 5.98s; peak GPU memory per rank about 2.68 GiB.
