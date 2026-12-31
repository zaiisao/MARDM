# Vanilla MARDM-DDPM-XL C_DDPM_Z0 full-test evaluation

## Checkpoint and protocol

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`  
SHA-256: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`  
EMA (`ema_mardm`) at update 191,500; trained from scratch with seed 3407 and the same initial-state identity as B_SIT. Direct clean-latent prediction was enabled to match its checkpoint configuration. This is a mature different-architecture reference, not stage matched to the update-24,895 MARDM-SiT checkpoint.

Evaluation used the same 4,648 caption-expanded HumanML3D test entries, deterministic seed 3407, MAR=18, CFG=4.5, temperature=1, retrieval groups of 32, and native DDPM 50-token-step sampler. Generation ran on GPUs 1–3; GPU 0 training was untouched. Physical scoring used saved motion tensors on CPU. Evaluator wall time was 922.2 s (15 min 22 s); FID calculation was aggregated globally from all embeddings.

## Motion quality

| Metric | C_DDPM EMA |
|---|---:|
| FID (one full-panel calculation) | 0.55750 |
| R-Precision top-1 / top-2 / top-3 | 0.47311 / 0.66114 / 0.76076 |
| Matching distance | 3.43197 |
| Diversity | 10.39984 |
| CLIP alignment | 0.61731 |

## Physical metrics and same-panel ground truth

Means across all 4,648 caption entries. Foot sliding and contact coverage/duration are **geometric proxies**, not actual HumanML3D contact labels.

| Metric | Generated | Ground truth | Generated − GT |
|---|---:|---:|---:|
| Root horizontal speed (m/s) | 0.3602 | 0.3250 | +0.0352 |
| Root path length (m) | 2.3804 | 2.1591 | +0.2213 |
| Mean joint velocity (m/s) | 0.5182 | 0.4397 | +0.0785 |
| Mean joint acceleration (m/s²) | 3.8884 | 2.7637 | +1.1247 |
| Joint jerk RMS (m/s³) | 123.7335 | 82.2640 | +41.4695 |
| Foot sliding proxy speed (m/s) | 0.2500 | 0.1250 | +0.1250 |
| Geometric contact proxy fraction | 0.6607 | 0.7401 | −0.0794 |
| Geometric contact proxy episode duration (s) | 1.0714 | 2.1549 | −1.0835 |
| Joint-center penetration fraction | 0.0329 | 0.0000 | +0.0329 |

## Matched-panel comparisons

All paired intervals below use the same dataset indices and source-clustered bootstrap. C_DDPM and B_SIT are both at update 191,500 with the same seed and shared initialization, but use different diffusion architecture/sampler. Differences remain descriptive rather than an isolated objective effect.

| Metric | C_DDPM − B_SIT | 95% source CI |
|---|---:|---:|
| Root horizontal speed (m/s) | −0.0111 | [−0.0171, −0.0051] |
| Root path length (m) | −0.0765 | [−0.1164, −0.0365] |
| Joint velocity mean (m/s) | −0.0120 | [−0.0183, −0.0057] |
| Joint acceleration mean (m/s²) | −0.0109 | [−0.0743, +0.0545] |
| Joint jerk RMS (m/s³) | +2.48 | [−0.24, +5.32] |
| Foot sliding proxy speed (m/s) | −0.0007 | [−0.0072, +0.0059] |
| Geometric contact proxy fraction | +0.0057 | [+0.0011, +0.0103] |
| Proxy episode duration (s) | −0.0367 | [−0.0794, +0.0043] |
| Joint-center penetration fraction | +0.0029 | [+0.0012, +0.0046] |

Compared with the corrected geometric-loss SiT checkpoint at update 24,895, C_DDPM had higher root speed (+0.1009 m/s, 95% CI [+0.0939, +0.1081]), root path (+0.6781 m [+0.6302, +0.7282]), and joint velocity (+0.0775 m/s [+0.0696, +0.0856]); lower acceleration (−2.0786 m/s² [−2.1618, −1.9892]), jerk (−91.70 m/s³ [−95.21, −87.91]), sliding proxy (−0.1908 m/s [−0.1966, −0.1851]), and penetration (−0.0298 [−0.0314, −0.0281]); and higher geometric contact proxy fraction (+0.2080 [+0.2023, +0.2137]) and duration (+0.9705 s [+0.9214, +1.0222]). This is not stage matched and is not causal.

Files: `C_DDPM_Z0_u191500_ema/per_motion.csv`, `summary.json`, `paired_to_B_SIT_partial.csv`, and `paired_to_geom_update24895_partial.csv`. Generated motion tensors and embeddings are retained on the research server under `/disk2/janine/mardm_geometric_losses/historical_comparison/C_DDPM_Z0_u191500_ema/run/`.
