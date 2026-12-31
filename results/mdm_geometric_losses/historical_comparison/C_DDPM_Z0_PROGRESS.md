# C_DDPM_Z0 update-191,500 evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`  
SHA-256: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`  
Update 191,500; raw and EMA states present; EMA evaluated. Trained from scratch with seed 3407 and the same initial-state identity as B_SIT. This is a mature MARDM-DDPM-XL reference, not stage matched to the update-24,895 SiT checkpoint. Direct clean-latent prediction is enabled as required by the checkpoint configuration.

Protocol: same 4,648 caption-expanded HumanML3D test entries, deterministic seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. Evaluation runs on GPUs 1–3; GPU 0 training is untouched. Generated motions are CPU-scored from saved chunks.

As of 2027-01-01 08:53 KST, **3,584/4,648 entries (77.11%)** have been physically scored. FID and embedding metrics are pending.

| Metric | Generated | Ground truth, same 3,584 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3604 | 0.3282 |
| Root path length (m) | 2.3781 | 2.1810 |
| Mean joint velocity (m/s) | 0.5195 | 0.4425 |
| Mean joint acceleration (m/s²) | 3.9043 | 2.7683 |
| Joint jerk RMS (m/s³) | 124.6961 | 82.5417 |
| Foot sliding proxy speed (m/s) | 0.2503 | 0.1234 |
| Geometric contact proxy fraction | 0.6581 | 0.7381 |
| Geometric contact proxy episode duration (s) | 1.0369 | 2.1099 |
| Joint-center penetration fraction | 0.0328 | 0.0000 |

On the 3,584 matching indices, C_DDPM minus the corrected geometric-loss checkpoint was +0.1009 m/s root speed (95% source-clustered CI +0.0927 to +0.1094), +0.6777 m root path (+0.6219 to +0.7332), +0.0772 m/s joint velocity (+0.0682 to +0.0867), −2.0820 m/s² joint acceleration (−2.1765 to −1.9825), −91.40 m/s³ jerk RMS (−95.51 to −86.94), −0.1904 m/s foot sliding proxy (−0.1967 to −0.1841), +0.2072 geometric contact proxy fraction (+0.2007 to +0.2136), +0.9364 s proxy episode duration (+0.8824 to +0.9919), and −0.0296 penetration fraction (−0.0315 to −0.0277). These are interim, non-stage-matched checkpoint differences, not causal estimates.

On those same entries, C_DDPM minus B_SIT (both update 191,500, same from-scratch seed and common initialization; different diffusion architecture/sampler) was −0.0151 m/s root speed (95% CI −0.0218 to −0.0083), −0.0983 m root path (−0.1430 to −0.0525), −0.0151 m/s joint velocity (−0.0222 to −0.0080), −0.0144 m/s² joint acceleration (−0.0883 to +0.0632), +2.52 m/s³ jerk RMS (−0.75 to +5.93), −0.0002 m/s sliding proxy (−0.0080 to +0.0069), +0.0068 geometric contact proxy fraction (+0.0016 to +0.0121), −0.0364 s proxy episode duration (−0.0843 to +0.0094), and +0.0034 penetration fraction (+0.0016 to +0.0053). Descriptive matched-panel comparison only; objective and architecture differ.

Foot sliding and contact are geometric proxies from the existing metric implementation, not contact-label agreement. Per-motion rows and the machine-readable incremental summary are in `C_DDPM_Z0_u191500_ema/`.
