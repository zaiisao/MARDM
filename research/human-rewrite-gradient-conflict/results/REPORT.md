# Matched reconstruction and physics experiment

Base: `human-rewrite` at `1a120eb1689bb58ca184cfc91d2141b981e8abc3`. Four generators trained from identical random initialization on HumanML3D. Native direct z0 DDPM, reconstruction VLB, PIDM variance, frozen AE and contact models. AdamW, batch 64, learning rate 2e-4, betas 0.9 and 0.99, weight decay 1e-5, 2,000-update warmup and EMA 0.9999. Evaluation uses raw weights, CFG 1, 18 MAR iterations and 50 DDPM steps. Four fixed validation batches of eight use mixed native timesteps in evaluation mode. Gradient norms cover all trainable generator parameters. The control measures the hypothetical c=0.0001 physics gradient; its training gradient excludes physics.

Initialization and data, index and timestep hashes agree for 104 shared updates. Generated geometry and contact paths match across arms. Generation uses eight fixed prompts and one seed; paired bootstrap intervals over prompts are exploratory and do not capture training seed variation.

## Gradient and generation results

| Update | Arm | Mean cosine | Negative batches / 4 | Physics / recon norm | Stick cm/s | Penetration cm | Root travel m | Joint speed m/s | Swing m/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | control | 0.110 | 1 | 0.001 | 34.625 | 0.383 | 0.981 | 0.296 | 0.300 |
| 100 | c_0.0001 | 0.110 | 1 | 0.001 | 34.581 | 0.382 | 0.978 | 0.295 | 0.300 |
| 100 | c_0.001 | 0.111 | 1 | 0.006 | 34.192 | 0.379 | 0.949 | 0.292 | 0.298 |
| 100 | c_0.01 | 0.114 | 1 | 0.050 | 31.081 | 0.346 | 0.732 | 0.267 | 0.277 |

## Interpretation

- Update 100: c_0.0001: cosine +0.110 (1/4 negative), sticking -0.044 cm/s, root travel -0.003 m, joint speed -0.000 m/s versus control; c_0.001: cosine +0.111 (1/4 negative), sticking -0.433 cm/s, root travel -0.032 m, joint speed -0.004 m/s versus control; c_0.01: cosine +0.114 (1/4 negative), sticking -3.544 cm/s, root travel -0.250 m, joint speed -0.028 m/s versus control.

A negative cosine measures local gradient opposition on these batches. The coefficient also changes the physical variance and its gradient scale. Comparisons across four arms and checkpoints from one initialization cannot establish that gradient conflict causes suppression. Use the paired intervals and motion quality proxies in the CSV files to assess movement alongside sliding. Jerk and bone-length variation are limited proxies for motion quality. Airborne clearance is measured on the prescribed airborne transitions, with missing values when none exist.

## Artifacts

Gradient components, per-prompt metrics and paired bootstrap intervals are in the CSV files. The checkpoint manifest records server paths and hashes. Matched skeleton animations use the same camera across arms. Full training logs, raw and EMA weights, optimizer states and generated arrays are stored under /disk2/janine/sogang_human_rewrite_gradient_conflict_20261224.

Reproduce with the MARDM environment and the commands in the experiment README.
