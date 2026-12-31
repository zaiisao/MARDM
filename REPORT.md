# Training report

## Status

The implementation uses the vanilla MARDM training configuration and the
official MDM auxiliary-loss form: decoded/recovered joint-position MSE,
finite-difference joint-velocity MSE, and predicted foot displacement on
ground-truth contact edges. The upstream MDM parser defaults these lambdas to
zero; its documented command enabling all three sets them to 1. This run uses
that enabled setting, with each coefficient 1.0. Contact labels are read
from the original HumanML3D 263-channel files (columns 259:263), aligned to
the same random crop, and are not model inputs.

The MARDM transport loss is unchanged. For the linear velocity-prediction
path, predicted clean latent is recovered as `x_t - t * v_pred`; it is
scattered back into the original masked-token layout and decoded by the
frozen AE. Geometric reductions cover valid frames/edges adjacent to a
predicted token. The AE parameters are frozen while gradients pass through
the decoder to the predicted latent.

## Run identity

- Base: vanilla MARDM `origin/main` at `4579ec83a97340f5bffcad71ccbc212c0735028d`
- Branch: `research/mdm-geometric-losses`
- Dataset: `/disk4/jaehoon/HumanML3D`
- AE: `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`
- Training output: `/disk2/janine/mardm_geometric_losses/checkpoints/t2m/MARDM_mdm_geometry_3loss/model`
- Device: NVIDIA A6000, CUDA 12.1 environment (`MARDM`)
- Loss weights: joint position 1, joint velocity 1, foot contact 1

The vanilla MARDM configuration is unchanged: SiT-XL, batch size 64,
500 epochs, 2,000 warmup updates, learning rate 2e-4, four diffusion
replicas, AdamW `(0.9, 0.99)` with weight decay 1e-5, seed 3407, and
maximum length 196. This report will be updated with the launched run,
separate loss curves, FID/retrieval metrics, and physical consistency metrics.

## MDM mapping notes

The official MDM source combines `rcxyz_mse`, `vel_mse`, and `fc` with their
respective `lambda_rcxyz`, `lambda_vel`, and `lambda_fc` coefficients. MDM's
HumanML3D foot-contact helper is marked incomplete in the upstream source, so
this run uses the original HumanML3D four contact-label channels as explicitly
requested. The labels gate zero-displacement loss for the corresponding
ankle/foot joints on edges labeled in contact at both endpoints.

## Launch progress (2026-12-31)

The run is active on GPU 0 (NVIDIA RTX A6000; approximately 29 GiB allocated,
90-94% utilization during recorded checks). Dataset and AE input hashes are in
`results/mdm_geometric_losses/input_hashes.sha256`. The full vanilla schedule
is 191,500 optimizer updates (500 epochs, 383 batches/epoch). At update 7,950,
the latest 50-update means were native diffusion loss 0.1852, joint-position
loss 0.1009, joint-velocity loss 0.0021, foot-contact loss 0.0032, and total
loss 0.2914. These are training values only; no final quality or physical
metrics are available yet. Compact early logs are in
`results/mdm_geometric_losses/initial_training_metrics.csv`; full logs and
checkpoints remain on the server under `/disk2/janine/mardm_geometric_losses/`.

The first epoch completed and wrote the resumable `latest.tar` checkpoint on
the server (4.69 GB). The latest progress check reached update
7,950/191,500 (about 23 hours remain at the observed throughput). The first full validation pass (23 batches) averaged native loss
0.40776, joint-position loss 0.16570, joint-velocity loss 0.001862, and
foot-contact loss 0.002741; their sum is the reported total validation loss
0.57806. Early training and first-epoch validation tables are committed under
`results/mdm_geometric_losses/`. The estimated full schedule at the observed
throughput is about one day, before final evaluation.

Validation totals over the first two completed epochs were 0.5781 and 0.5023. The per-component validation means for both passes are in `results/mdm_geometric_losses/validation_by_epoch.csv`.

At the latest completed validation pass, total loss was 0.3509. The saved `latest.tar` was refreshed at 2026-12-31 19:53; the process remains active.

At the latest full validation pass, total loss was 0.2959. The latest resumable checkpoint was refreshed at 2026-12-31 20:19, and GPU 0 remained above 90% utilization.

## Preliminary physical panel and FID status (2026-12-31)

The update-8,809 EMA checkpoint (epoch index 22; SHA-256
`de5f6905e24d46d32e90e4bec5123e61e520b3bb0b148b9c3927def50b21ff6f`) and a
saved vanilla `MARDM_SiT_XL` EMA checkpoint (update 191,500, epoch 499;
SHA-256 `194733240a9b41eda2e9fcbdbafda98b7fc03274e0138160428cec7a16f9f600`)
were evaluated with the same 256-prompt panel, seeds, 18-step sampler, CFG
4.5, and temperature 1.0. Per-motion rows and the source summaries are in
`results/mdm_geometric_losses/physical_panels/`.

| Mean metric | Vanilla SiT-XL, update 191,500 | Geometric losses, update 8,809 |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.533 | 0.439 |
| Root horizontal path (m) | 3.491 | 3.137 |
| Foot sliding proxy speed (m/s) | 0.338 | 1.049 |
| Proxy contact fraction | 0.500 | 0.107 |
| Proxy contact duration (s) | 0.497 | 0.061 |
| Joint-center penetration fraction | 0.0122 | 0.0435 |

Contact duration is a geometric low-and-slow proxy (distal foot height below
0.08 m and vertical speed below 0.10 m/s), not a ground-truth contact label.
This older saved SiT checkpoint is a secondary context row, not the primary
control. The Codex artifact audit found the exact completed from-scratch
vanilla SiT-XL run, `B_SIT`, at update 191,500 / epoch 499. Its saved config
matches this run's model, batch size, seed, LR, warmup, EMA, and update count.
Its checkpoint SHA-256 is
`aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`.
That is the primary baseline; the same-panel evaluation is queued to resume
when a FID GPU frees, and will replace the secondary comparison for
conclusions. A partial run was stopped before writing results after it slowed
the FID shard sharing GPU 2. The 20-epoch
`DDPM_MSE_finetune_control` is excluded from primary comparison because it
uses the DDPM-XL preset and starts from a pretrained checkpoint.

The first tool-managed training/FID sessions exited before completing. The
latest training checkpoint was intact at update 24,512 / checkpoint epoch 63;
138 later unsaved updates were lost. Resume now starts at epoch 64 and restores
the saved model, EMA, AdamW, and scheduler state. The historical trainer
checkpoint does not store RNG or sampler state, so the post-resume data order
and stochastic draws are not bitwise continuous with the interrupted process.
This limitation is recorded rather than treating the lost updates as complete.

The interim FID evaluation has been relaunched in persistent tmux sessions as
three disjoint shards, repeat indices 0–6, 7–13, and 14–19, across GPUs 1–3.
Each repeat uses deterministic seed `3407 + repeat_index`; the 20-repeat
evaluation definitions and panel are unchanged. Training resumes on GPU 0.
The per-shard JSON and logs are under
`/disk2/janine/mardm_geometric_losses/eval_step_8809/`. The exact B_SIT
physical panel remains pending until an FID GPU frees. Full checkpoints and
large logs remain on the server and are not committed.

At 2026-12-31 14:27 UTC, resumed training was at update 29,100; the latest
saved checkpoint was update 28,725 / epoch index 74. The FID shards had no
aggregate output yet (repeat 0–6: repeat 0 complete, repeat 1 at 8/145;
repeat 7–13: 15/145; repeat 14–19: 18/145). The compact progress snapshot is
`results/mdm_geometric_losses/progress_2026-12-31T1427Z.json`, and the 50-step
training loss CSV now includes all logged updates through 29,100.
