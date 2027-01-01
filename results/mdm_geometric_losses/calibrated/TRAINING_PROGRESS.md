# Training progress

## Update 300

Early training is active on GPU 1 (PID 3115534). This 50-update window was logged at update 300:

| Loss | Mean |
|---|---:|
| Native diffusion | 0.2766 |
| Joint position, unweighted and disabled | 0.0000 |
| Joint velocity, unweighted | 0.0003 |
| Foot contact, unweighted | 0.0001 |
| Joint velocity, weighted | 0.0283 |
| Foot contact, weighted | 0.0129 |
| Total | 0.3178 |

The next retained checkpoint is update 2,000. The training log remains at `/disk2/janine/mardm_geometric_calibrated_20270101/logs/train.log`.

## Update 2000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_002000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it: 5- 184 niter:  2100  16m 1s (- 1445m 57s) completed:  1%) loss_native: 0.1392  loss_joint_position: 0.0000  loss_joint_velocity: 0.0002  loss_foot_contact: 0.0001  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0153  loss_weighted_foot_contact: 0.0060  loss: 0.1605  lr: 0.0002 `
