# Matched reconstruction and physics experiment

Base: `human-rewrite` at `1a120eb1689bb58ca184cfc91d2141b981e8abc3`. Four generators trained from identical random initialization on HumanML3D. Native direct z0 DDPM, reconstruction VLB, PIDM variance, frozen AE and contact models. AdamW, batch 64, learning rate 2e-4, betas 0.9 and 0.99, weight decay 1e-5, 2,000-update warmup and EMA 0.9999. Evaluation uses raw weights, CFG 1, 18 MAR iterations and 50 DDPM steps. Four fixed validation batches of eight use mixed native timesteps in evaluation mode. Gradient norms cover all trainable generator parameters. The control measures the hypothetical c=0.0001 physics gradient; its training gradient excludes physics.

Initialization and data, index and timestep hashes agree for 758 shared updates. Generated geometry and contact paths match across arms. Generation uses eight fixed prompts and one seed; paired bootstrap intervals over prompts are exploratory and do not capture training seed variation.

## Gradient and generation results

| Update | Arm | Mean cosine | Negative batches / 4 | Physics / recon norm | Stick cm/s | Penetration cm | Root travel m | Joint speed m/s | Swing m/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | control | 0.110 | 1 | 0.001 | 34.625 | 0.383 | 0.981 | 0.296 | 0.300 |
| 100 | c_0.0001 | 0.110 | 1 | 0.001 | 34.581 | 0.382 | 0.978 | 0.295 | 0.300 |
| 100 | c_0.001 | 0.111 | 1 | 0.006 | 34.192 | 0.379 | 0.949 | 0.292 | 0.298 |
| 100 | c_0.01 | 0.114 | 1 | 0.050 | 31.081 | 0.346 | 0.732 | 0.267 | 0.277 |
| 500 | control | 0.092 | 0 | 0.001 | 91.852 | 0.764 | 2.353 | 0.811 | 0.993 |
| 500 | c_0.0001 | 0.092 | 0 | 0.001 | 93.468 | 0.790 | 2.384 | 0.831 | 1.026 |
| 500 | c_0.001 | 0.091 | 0 | 0.013 | 82.219 | 0.715 | 2.213 | 0.759 | 0.912 |
| 500 | c_0.01 | 0.102 | 0 | 0.101 | 65.516 | 0.734 | 1.783 | 0.641 | 0.791 |
| 1000 | control | 0.081 | 1 | 0.002 | 64.427 | 2.048 | 1.524 | 0.516 | 0.615 |
| 1000 | c_0.0001 | 0.046 | 1 | 0.002 | 64.631 | 1.496 | 1.527 | 0.528 | 0.614 |
| 1000 | c_0.01 | 0.065 | 0 | 0.103 | 34.738 | 1.805 | 0.866 | 0.346 | 0.453 |

## Interpretation

- Update 100: c_0.0001: cosine +0.110 (1/4 negative), sticking -0.044 cm/s, root travel -0.003 m, joint speed -0.000 m/s versus control; c_0.001: cosine +0.111 (1/4 negative), sticking -0.433 cm/s, root travel -0.032 m, joint speed -0.004 m/s versus control; c_0.01: cosine +0.114 (1/4 negative), sticking -3.544 cm/s, root travel -0.250 m, joint speed -0.028 m/s versus control.
- Update 500: c_0.0001: cosine +0.092 (0/4 negative), sticking +1.616 cm/s, root travel +0.031 m, joint speed +0.020 m/s versus control; c_0.001: cosine +0.091 (0/4 negative), sticking -9.633 cm/s, root travel -0.141 m, joint speed -0.052 m/s versus control; c_0.01: cosine +0.102 (0/4 negative), sticking -26.336 cm/s, root travel -0.571 m, joint speed -0.170 m/s versus control.
- Update 1000: c_0.0001: cosine +0.046 (1/4 negative), sticking +0.204 cm/s, root travel +0.003 m, joint speed +0.012 m/s versus control; c_0.01: cosine +0.065 (0/4 negative), sticking -29.690 cm/s, root travel -0.658 m, joint speed -0.170 m/s versus control.

### Movement tradeoff at update 1000

- c_0.0001: sticking +0.3%, root travel +0.2%, joint speed +2.3%, swing -0.2%, penetration -26.9% versus control. Mean cosine +0.046.
- c_0.01: sticking -46.1%, root travel -43.2%, joint speed -32.9%, swing -26.4%, penetration -11.9% versus control. Mean cosine +0.065.

### Conflict and suppression

- c_0.0001: mean cosine from +0.110 to +0.046; root travel ratio from 0.997 to 1.002. Across these 3 checkpoints, descriptive Pearson r = -0.083.
- c_0.001: mean cosine from +0.111 to +0.091; root travel ratio from 0.967 to 0.940. Across these 2 checkpoints, descriptive Pearson r = +1.000.
- c_0.01: mean cosine from +0.114 to +0.065; root travel ratio from 0.746 to 0.568. Across these 3 checkpoints, descriptive Pearson r = +0.958.
These checkpoints are dependent and few in number. Coefficient, gradient magnitude, and training progress change together, so the correlations cannot identify a causal effect.

A negative cosine measures local gradient opposition on these batches. The coefficient also changes the physical variance and its gradient scale. Comparisons across four arms and checkpoints from one initialization cannot establish that gradient conflict causes suppression. Use the paired intervals and motion quality proxies in the CSV files to assess movement alongside sliding. Jerk and bone-length variation are limited proxies for motion quality. Airborne clearance is measured on the prescribed airborne transitions, with missing values when none exist.

## Artifacts

Gradient components, per-prompt metrics and paired bootstrap intervals are in the CSV files. The checkpoint manifest records server paths and hashes. Matched skeleton animations use the same camera across arms. Full training logs, raw and EMA weights, optimizer states and generated arrays are stored under /disk2/janine/sogang_human_rewrite_gradient_conflict_20261224.

Reproduce with the MARDM environment and the commands in the experiment README.

## Missing milestones

- c_0.001: stopped after update 758; update 759 failed with ValueError: valid ankle and toe coordinates must be finite. Later milestones are unavailable.
- c_0.01: stopped after update 1042; update 1043 failed with ValueError: valid ankle and toe coordinates must be finite. Later milestones are unavailable.

## Interrupted attempt

c_0.001 stopped after 758 updates when decoded ankle/toe coordinates became nonfinite. The run resumed from its latest checkpoint with optimizer and EMA state. Data and timestep hashes agree for 758 overlapping updates: True. The original attempt log is preserved. CUDA arithmetic may differ after replay.

## Interrupted attempt

c_0.01 stopped after 1042 updates when decoded ankle/toe coordinates became nonfinite. The run resumed from its latest checkpoint with optimizer and EMA state. Data and timestep hashes agree for 1042 overlapping updates: True. The original attempt log is preserved. CUDA arithmetic may differ after replay.
