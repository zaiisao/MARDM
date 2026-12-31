# C_DDPM_Z0 update-191,500 evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`  
SHA-256: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`  
Update 191,500; raw and EMA states present; EMA evaluated. Trained from scratch with seed 3407 and the same initial-state identity as B_SIT. This is a mature MARDM-DDPM-XL reference, not stage matched to the update-24,895 SiT checkpoint. Direct clean-latent prediction is enabled as required by the checkpoint configuration.

Protocol: same 4,648 caption-expanded HumanML3D test entries, deterministic seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. Evaluation runs on GPUs 1–3; GPU 0 training is untouched. Generated motions are CPU-scored from saved chunks.

As of 2027-01-01 08:47 KST, **1,664/4,648 entries (35.80%)** have been physically scored. FID and embedding metrics are pending.

| Metric | Generated | Ground truth, same 384 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3606 | 0.3354 |
| Root path length (m) | 2.3605 | 2.2284 |
| Mean joint velocity (m/s) | 0.5233 | 0.4523 |
| Mean joint acceleration (m/s²) | 4.0107 | 2.8397 |
| Joint jerk RMS (m/s³) | 129.6770 | 84.7200 |
| Foot sliding proxy speed (m/s) | 0.2529 | 0.1263 |
| Geometric contact proxy fraction | 0.6543 | 0.7339 |
| Geometric contact proxy episode duration (s) | 1.0161 | 2.0153 |
| Joint-center penetration fraction | 0.0329 | 0.0000 |

On the 1,664 matching indices, C_DDPM minus the corrected geometric-loss checkpoint was +0.1048 m/s root speed (95% source-clustered CI +0.0930 to +0.1165), +0.7052 m root path (+0.6251 to +0.7856), +0.0785 m/s joint velocity (+0.0655 to +0.0916), −2.0502 m/s² joint acceleration (−2.1928 to −1.9074), −88.11 m/s³ jerk RMS (−94.37 to −81.46), −0.1852 m/s foot sliding proxy (−0.1945 to −0.1760), +0.2054 geometric contact proxy fraction (+0.1958 to +0.2150), +0.9157 s proxy episode duration (+0.8373 to +0.9980), and −0.0303 penetration fraction (−0.0331 to −0.0276). These are interim, non-stage-matched checkpoint differences, not causal estimates.

On those same entries, C_DDPM minus B_SIT (both update 191,500, same from-scratch seed and common initialization; different diffusion architecture/sampler) was −0.0152 m/s root speed (95% CI −0.0255 to −0.0053), −0.0870 m root path (−0.1542 to −0.0235), −0.0164 m/s joint velocity (−0.0271 to −0.0056), −0.0129 m/s² joint acceleration (−0.1199 to +0.0961), +3.50 m/s³ jerk RMS (−1.07 to +8.43), −0.0019 m/s sliding proxy (−0.0133 to +0.0092), +0.0086 geometric contact proxy fraction (+0.0008 to +0.0162), −0.0257 s proxy episode duration (−0.0859 to +0.0341), and +0.0040 penetration fraction (+0.0013 to +0.0066). Descriptive matched-panel comparison only; objective and architecture differ.

Foot sliding and contact are geometric proxies from the existing metric implementation, not contact-label agreement. Per-motion rows and the machine-readable incremental summary are in `C_DDPM_Z0_u191500_ema/`.
