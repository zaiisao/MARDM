# C_DDPM_Z0 update-191,500 evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`  
SHA-256: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`  
Update 191,500; raw and EMA states present; EMA evaluated. Trained from scratch with seed 3407 and the same initial-state identity as B_SIT. This is a mature MARDM-DDPM-XL reference, not stage matched to the update-24,895 SiT checkpoint. Direct clean-latent prediction is enabled as required by the checkpoint configuration.

Protocol: same 4,648 caption-expanded HumanML3D test entries, deterministic seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. Evaluation runs on GPUs 1–3; GPU 0 training is untouched. Generated motions are CPU-scored from saved chunks.

As of 2027-01-01 08:42 KST, **384/4,648 entries (8.26%)** have been physically scored. FID and embedding metrics are pending.

| Metric | Generated | Ground truth, same 384 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3501 | 0.3264 |
| Root path length (m) | 2.3853 | 2.2807 |
| Mean joint velocity (m/s) | 0.5062 | 0.4433 |
| Mean joint acceleration (m/s²) | 3.8026 | 2.7315 |
| Joint jerk RMS (m/s³) | 122.9745 | 80.6388 |
| Foot sliding proxy speed (m/s) | 0.2436 | 0.1208 |
| Geometric contact proxy fraction | 0.6783 | 0.7452 |
| Geometric contact proxy episode duration (s) | 1.0952 | 2.2354 |
| Joint-center penetration fraction | 0.0351 | 0.0000 |

Foot sliding and contact are geometric proxies from the existing metric implementation, not contact-label agreement. Per-motion rows and the machine-readable incremental summary are in `C_DDPM_Z0_u191500_ema/`.
