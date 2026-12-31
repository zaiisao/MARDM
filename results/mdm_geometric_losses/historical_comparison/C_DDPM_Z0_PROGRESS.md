# C_DDPM_Z0 update-191,500 evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`  
SHA-256: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`  
Update 191,500; raw and EMA states present; EMA evaluated. Trained from scratch with seed 3407 and the same initial-state identity as B_SIT. This is a mature MARDM-DDPM-XL reference, not stage matched to the update-24,895 SiT checkpoint. Direct clean-latent prediction is enabled as required by the checkpoint configuration.

Protocol: same 4,648 caption-expanded HumanML3D test entries, deterministic seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. Evaluation runs on GPUs 1–3; GPU 0 training is untouched. Generated motions are CPU-scored from saved chunks.

As of 2027-01-01 08:50 KST, **2,816/4,648 entries (60.59%)** have been physically scored. FID and embedding metrics are pending.

| Metric | Generated | Ground truth, same 384 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3585 | 0.3281 |
| Root path length (m) | 2.3550 | 2.1737 |
| Mean joint velocity (m/s) | 0.5179 | 0.4430 |
| Mean joint acceleration (m/s²) | 3.9170 | 2.7979 |
| Joint jerk RMS (m/s³) | 125.2668 | 84.1663 |
| Foot sliding proxy speed (m/s) | 0.2503 | 0.1241 |
| Geometric contact proxy fraction | 0.6620 | 0.7405 |
| Geometric contact proxy episode duration (s) | 1.0234 | 2.1114 |
| Joint-center penetration fraction | 0.0326 | 0.0000 |

On the 2,816 matching indices, C_DDPM minus the corrected geometric-loss checkpoint was +0.1029 m/s root speed (95% source-clustered CI +0.0934 to +0.1125), +0.6850 m root path (+0.6214 to +0.7486), +0.0790 m/s joint velocity (+0.0683 to +0.0896), −2.0683 m/s² joint acceleration (−2.1810 to −1.9497), −90.65 m/s³ jerk RMS (−95.42 to −85.51), −0.1865 m/s foot sliding proxy (−0.1936 to −0.1794), +0.2082 geometric contact proxy fraction (+0.2010 to +0.2156), +0.9223 s proxy episode duration (+0.8634 to +0.9849), and −0.0307 penetration fraction (−0.0328 to −0.0285). These are interim, non-stage-matched checkpoint differences, not causal estimates.

On those same entries, C_DDPM minus B_SIT (both update 191,500, same from-scratch seed and common initialization; different diffusion architecture/sampler) was −0.0150 m/s root speed (95% CI −0.0229 to −0.0072), −0.0981 m root path (−0.1490 to −0.0463), −0.0149 m/s joint velocity (−0.0235 to −0.0062), −0.0225 m/s² joint acceleration (−0.1077 to +0.0656), +2.12 m/s³ jerk RMS (−1.50 to +5.89), −0.0003 m/s sliding proxy (−0.0090 to +0.0080), +0.0074 geometric contact proxy fraction (+0.0013 to +0.0132), −0.0295 s proxy episode duration (−0.0807 to +0.0204), and +0.0030 penetration fraction (+0.0011 to +0.0050). Descriptive matched-panel comparison only; objective and architecture differ.

Foot sliding and contact are geometric proxies from the existing metric implementation, not contact-label agreement. Per-motion rows and the machine-readable incremental summary are in `C_DDPM_Z0_u191500_ema/`.
