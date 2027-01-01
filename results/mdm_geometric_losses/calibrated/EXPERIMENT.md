# Calibrated MARDM-SiT arm

## Current status

Calibration and training are queued. At queue registration, all four RTX A6000 GPUs were busy: GPU 0 was running the corrected geometric-loss arm, and GPUs 1–3 were serving historical evaluation workers. The queue waits for one GPU with no compute process, under 1.2 GiB memory use, and at most 5% utilization for three consecutive checks. It will not preempt or share with an occupied GPU.

The calibration will read the latest stable raw checkpoint from the corrected clean-endpoint run, use HumanML3D training batches with the autoencoder frozen, and perform no optimizer updates. The native loss and each MDM geometric loss will share one forward pass, including its masks, conditioning, noise and diffusion timesteps. Statistics will include five timestep bins and a separate batch set for weight verification.

Training will start from a fresh seed-3407 initialization, matching the corrected `(1, 1, 1)` run's initialization path. The calibration checkpoint is not used to initialize the new model. Only the fixed `lambda_pos=0`, calibrated `lambda_vel`, and calibrated `lambda_foot` differ. The arm is named `mdm_geometric_calibrated` and uses a separate checkpoint directory and log.

## Artifacts

- [`calibration.json`](calibration.json): checkpoint identity, gradient percentiles, conflicts, outliers, and selected weights.
- [`gradient_statistics.csv`](gradient_statistics.csv): per-batch objective norms, ratios and cosine similarities overall and in each timestep bin.
- [`training_config.json`](training_config.json): frozen launch configuration and queue/training status.
- [`TRAINING_PROGRESS.md`](TRAINING_PROGRESS.md): milestone updates and unweighted/weighted training losses as checkpoints are saved.
- `physical_panel/update_<step>/summary.json`: matched validation-panel physical metrics.
- `fid/update_<step>/summary.json`: full-test FID, R-Precision, matching distance, diversity and CLIP alignment.

The calibration target of 0.2 is a conservative experimental choice, not a proven optimum. Training and evaluation will proceed only on GPUs that become genuinely idle; current jobs remain untouched.
