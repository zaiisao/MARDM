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

## Interim evaluation at update 8,809

The user requested an evaluation before waiting for the full 500 epochs. I
snapshotted the latest completed-epoch checkpoint (epoch index 22,
global update 8,809; SHA-256 in
`results/mdm_geometric_losses/interim_checkpoint_sha256.txt`). Two interim
checks are running while training continues: the repository's existing
20-repeat MARDM test evaluator on GPU 1 (multimodality disabled to keep this
readout focused on FID/retrieval/matching/diversity), and a fixed 256-prompt
physical panel on GPU 2. Training remains on GPU 0. The physical panel reports
foot sliding under the existing low-and-slow geometric proxy, root horizontal
velocity/path length, penetration, and contact-proxy duration; that duration
is explicitly not ground-truth contact. Results will be appended when both
jobs finish. Snapshot and full evaluation logs remain outside Git under
`/disk2/janine/mardm_geometric_losses/eval_step_8809/`.
