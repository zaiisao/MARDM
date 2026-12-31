# C_DDPM_Z0 update-191,500 evaluation (in progress)

Checkpoint: `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`  
SHA-256: `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`  
Update 191,500; raw and EMA states present; EMA evaluated. Trained from scratch with seed 3407 and the same initial-state identity as B_SIT. This is a mature MARDM-DDPM-XL reference, not stage matched to the update-24,895 SiT checkpoint. Direct clean-latent prediction is enabled as required by the checkpoint configuration.

Protocol: same 4,648 caption-expanded HumanML3D test entries, deterministic seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. Evaluation runs on GPUs 1–3; GPU 0 training is untouched. Generated motions are CPU-scored from saved chunks.

As of 2027-01-01 08:43 KST, **640/4,648 entries (13.77%)** have been physically scored. FID and embedding metrics are pending.

| Metric | Generated | Ground truth, same 384 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3458 | 0.3263 |
| Root path length (m) | 2.3221 | 2.2279 |
| Mean joint velocity (m/s) | 0.5073 | 0.4445 |
| Mean joint acceleration (m/s²) | 3.9541 | 2.8105 |
| Joint jerk RMS (m/s³) | 128.4314 | 83.6562 |
| Foot sliding proxy speed (m/s) | 0.2476 | 0.1234 |
| Geometric contact proxy fraction | 0.6640 | 0.7326 |
| Geometric contact proxy episode duration (s) | 1.1004 | 2.1012 |
| Joint-center penetration fraction | 0.0346 | 0.0000 |

On the 640 matching indices, the corrected geometric-loss checkpoint versus C_DDPM had these source-clustered paired differences (geometric-loss update 24,895 minus C_DDPM update 191,500): root speed −0.0931 m/s (95% CI −0.1115 to −0.0752), root path −0.6415 m (−0.7710 to −0.5214), joint velocity −0.0635 m/s (−0.0842 to −0.0429), joint acceleration +2.0974 m/s² (+1.8438 to +2.3208), jerk RMS +88.79 m/s³ (+77.40 to +98.38), foot sliding proxy +0.1866 m/s (+0.1718 to +0.2010), contact proxy fraction −0.2165 (−0.2307 to −0.2015), and penetration fraction +0.0300 (+0.0255 to +0.0346). This is an interim, non-stage-matched comparison; it is not causal.

Foot sliding and contact are geometric proxies from the existing metric implementation, not contact-label agreement. Per-motion rows and the machine-readable incremental summary are in `C_DDPM_Z0_u191500_ema/`.
