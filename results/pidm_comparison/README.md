# PIDM variance schedule comparison (interim, update 20)

Implementation commit: `3bc3b6d` on `human-rewrite`. Both arms used the original HumanML3D train split, 67D statistics, pretrained AE, and strict posterior/prior contact checkpoints. Each started from scratch with seed 3407 and the same native training configuration. The baseline neutralized only the variance scale (`sqrt(c_pidm / c_pidm) = 1`). Initial MARDM state tensors were identical; all 20 batch hashes and sequence-level timestep matrices matched exactly.

Gradient rows use the same real first batch, posterior states, mask/noise seed, and the first training step's `[replica, motion]` timestep matrix for each checkpoint. The CSV records reconstruction NLL, total physical NLL and each component, plus gradient norms, physical/reconstruction ratios, and cosine similarities for predicted latents, diffusion MLP, and MAR transformer.

At update 20, the unweighted arm had reconstruction NLL `389661.69` and physical NLL `2581.71`; PIDM had `389670.62` and `62.18`. Component NLLs (height, pitch, velocity, penetration) were `[-645.08, -187.84, 4166.55, -751.92]` unweighted and `[-104.83, 177.25, 108.96, -119.21]` with PIDM. Negative continuous Gaussian NLL values are valid because the normalized density may exceed one.

| Update | Arm | Latent ratio / cosine | Diffusion MLP ratio / cosine | MAR ratio / cosine |
| ---: | --- | ---: | ---: | ---: |
| 0 | Unweighted | 0.03195 / 0.01094 | 0.01672 / 0.13969 | undefined / undefined |
| 0 | PIDM | 0.00181 / 0.05380 | 0.00121 / 0.13076 | undefined / undefined |
| 1 | Unweighted | 0.03205 / 0.01106 | 0.01687 / 0.13132 | undefined / undefined |
| 1 | PIDM | 0.00184 / 0.05396 | 0.00130 / 0.11389 | undefined / undefined |
| 5 | Unweighted | 0.03192 / 0.01166 | 0.01671 / 0.13173 | 0.02822 / 0.84533 |
| 5 | PIDM | 0.00182 / 0.05741 | 0.00128 / 0.12511 | 0.00116 / 0.84458 |
| 20 | Unweighted | 0.03191 / 0.01213 | 0.02093 / 0.08061 | 0.05233 / 0.86536 |
| 20 | PIDM | 0.00174 / 0.06467 | 0.00141 / 0.09348 | 0.00182 / 0.85178 |

The PIDM variance schedule substantially reduced physical gradient norms relative to reconstruction gradients in all groups. MAR gradients were zero at initialization and update 1, then finite and aligned at updates 5 and 20. All measured gradient norms were finite; cosine is undefined when both norms are zero. The one-arm update-100 capture was reused for the later calibration-only sweep; a paired unweighted update-100 run was not launched.
