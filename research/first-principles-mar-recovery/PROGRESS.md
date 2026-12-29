# Stage 6 progress

Branch `research/first-principles-mar-recovery` is based on corrected Stage 4/5 commit `a5a6be92524a93d0c5b3dccc86d330cb2aa8c22d`.

The existing 32-source two-seed panel is `/disk2/janine/mardm_historical_optimizer_recovery_2k/controlled_localized_2000_32.npz` (SHA-256 `8a0483ae0b16ae8f07725e218181108bf726e9766e8c2c41729baecac9bd9b73`). Its source panel and posterior-plan hashes match the published `current_localized_2000.json`; it contains generated world coordinates for raw and EMA A/B, both conditions, and both seeds. The exact update-2000 checkpoint hashes are A `edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787` and B `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`.

`stage6_mar_trace.py` temporarily observes the existing native `model.generate()` path. It does not update weights or change the sampler. A raw-A replay has matched the stored baseline and intervention arrays with maximum world-coordinate error `2.9e-6 m` and mean absolute error below `7.4e-8 m`. The same validation and traces for raw B and both EMA checkpoints are running on separate RTX A6000s.

The contact edit changes only the existing per-token direct physical condition. The MAR transformer itself receives text and current motion latents; it has no direct contact-plan input in this implementation. Therefore its hidden-state response can begin only after generated latent content differs. Full conclusions await the paired inner-DDPM, outer-MAR, hybrid-latent and root/relative-foot summaries.
