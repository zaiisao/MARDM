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

The update-2,000 checkpoint is retained. The initial training log is `/disk2/janine/mardm_geometric_calibrated_20270101/logs/train.log`.

## Update 2000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_002000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it: 5- 184 niter:  2100  16m 1s (- 1445m 57s) completed:  1%) loss_native: 0.1392  loss_joint_position: 0.0000  loss_joint_velocity: 0.0002  loss_foot_contact: 0.0001  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0153  loss_weighted_foot_contact: 0.0060  loss: 0.1605  lr: 0.0002 `

## Resume from update 2681; latest log update 2850

The original queue exited after the update-2k FID evaluator failed to locate GloVe, which also ended its child training process. The calibrated arm resumed from its own update-2681 `latest.tar` in independent tmux session `mdm_geometric_calibrated_train` on GPU 1. The checkpoint restored raw and EMA weights, AdamW and scheduler state. RNG and sampler state were absent from that checkpoint, so the data stream after resume is freshly seeded.

At update 2850, the latest 50-update window was:

| Loss | Mean |
|---|---:|
| Native diffusion | 0.1215 |
| Joint position, unweighted and disabled | 0.0000 |
| Joint velocity, unweighted | 0.0001 |
| Foot contact, unweighted | 0.0001 |
| Joint velocity, weighted | 0.0126 |
| Foot contact, weighted | 0.0050 |
| Total | 0.1391 |

The resumed training log is `/disk2/janine/mardm_geometric_calibrated_20270101/logs/train_resume.log`.

## Update 5000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_005000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:13-  20 niter:  5000  17m 59s (- 671m 5s) completed:  2%) loss_native: 0.1009  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0099  loss_weighted_foot_contact: 0.0039  loss: 0.1147  lr: 0.0002 `

## Update 10000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_010000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:26-  91 niter: 10050  57m 0s (- 1029m 15s) completed:  5%) loss_native: 0.0862  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0093  loss_weighted_foot_contact: 0.0036  loss: 0.0990  lr: 0.0002 `

## Update 20000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_020000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:52- 183 niter: 20100  134m 44s (- 1149m 0s) completed: 10%) loss_native: 0.0732  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0069  loss_weighted_foot_contact: 0.0029  loss: 0.0831  lr: 0.0002 `

## Update 24000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_024000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:76-  41 niter: 29150  204m 55s (- 1141m 17s) completed: 15%) loss_native: 0.0685  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0059  loss_weighted_foot_contact: 0.0029  loss: 0.0773  lr: 0.0002 `

## Update 30000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_030000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:101-  66 niter: 38750  279m 12s (- 1100m 37s) completed: 20%) loss_native: 0.0655  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0058  loss_weighted_foot_contact: 0.0028  loss: 0.0741  lr: 0.0002 `

## Live status, 2027-01-02 01:07 UTC

The resumed calibrated training process is active on GPU 1 (PID 3159984). Its latest recorded update is 49,500; the last 50-update log reports native loss 0.0646, unweighted velocity 0.0001, unweighted foot 0.0000, weighted velocity 0.0060, weighted foot 0.0028, total loss 0.0734, and learning rate 0.0002. The exact milestone checkpoint at update 40,000 is expected to be retained; 50,000 is the next scheduled milestone.

Host GPU check with `nvidia-smi` succeeded: GPU 0 is occupied by the original corrected geometric-loss training (PID 2554303), GPU 1 by this calibrated arm, GPU 2 by the update-30,000 FID evaluation (PID 3338480), and GPU 3 is idle. No existing job was changed. The update-30,000 FID evaluator has generated all 4,384 evaluation samples and is finishing its remaining metric work; its summary is not present yet. Physical-panel results remain available through update 30,000.

## Update 40000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_040000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:131- 376 niter: 50550  370m 24s (- 1032m 49s) completed: 26%) loss_native: 0.0607  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0050  loss_weighted_foot_contact: 0.0025  loss: 0.0682  lr: 0.0000 `

## Live status, 2027-01-02 01:14 UTC

The calibrated run is active on GPU 1 and has reached update 55,250. The latest 50-update window reports native loss 0.0573, unweighted velocity and foot losses both 0.0000 at the displayed precision, weighted velocity 0.0044, weighted foot 0.0024, total loss 0.0641, and learning rate 0.0000 after the 50k schedule milestone.

The full-test FID at update 30,000 completed on 4,648 test samples with EMA weights: FID 2.21877; predicted R-Precision 0.42362 / 0.61360 / 0.71515; matching distance 3.66083; diversity 10.41324; CLIP alignment 0.57367. The matched 256-item physical panel at update 40,000 is also complete (see `EXPERIMENT.md`). At the latest host GPU check, GPU 0 remained occupied by the original geometric-loss run, GPU 1 by calibrated training, GPU 2 was busy, and GPU 3 was idle. No existing job was changed.

## Update 50000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_050000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:168- 355 niter: 64700  479m 49s (- 940m 21s) completed: 33%) loss_native: 0.0571  loss_joint_position: 0.0000  loss_joint_velocity: 0.0001  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0045  loss_weighted_foot_contact: 0.0024  loss: 0.0640  lr: 0.0000 `

## Update 60000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_060000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:209-  52 niter: 80100  598m 14s (- 832m 0s) completed: 41%) loss_native: 0.0557  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0042  loss_weighted_foot_contact: 0.0024  loss: 0.0623  lr: 0.0000 `

## Live status, 2027-01-02 05:04 KST

The calibrated arm is active on GPU 1 at update 80,400. The latest 50-update window reports native loss 0.0565, unweighted velocity and foot losses 0.0000 at the displayed precision, weighted velocity 0.0044, weighted foot 0.0024, total loss 0.0632, and learning rate 0.0000.

Full-test evaluations have now completed through update 50,000. At 40k: FID 1.32442, predicted R-Precision 0.44836 / 0.63941 / 0.75000, matching distance 3.53185, diversity 10.78859, CLIP alignment 0.60604. At 50k: FID 1.22763, predicted R-Precision 0.45633 / 0.65512 / 0.75301, matching distance 3.51871, diversity 10.82725, CLIP alignment 0.61058. Both use 4,648 HumanML3D test samples and EMA checkpoints; detailed summaries are under `fid/update_40000/` and `fid/update_50000/`.

The corrected (1,1,1) reference training log ends at update 191,500 / 100% with validation loss 0.082; its training process is no longer present. A physical-panel evaluation for the calibrated update-60,000 checkpoint is active on GPU 0. GPU 1 is occupied by calibrated training; GPUs 2 and 3 were idle in the host check. No jobs were interrupted or restarted.

## Update 70000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_070000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:254- 267 niter: 97550  731m 51s (- 704m 50s) completed: 50%) loss_native: 0.0544  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0040  loss_weighted_foot_contact: 0.0023  loss: 0.0607  lr: 0.0000 `

## Update 80000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_080000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:302- 283 niter:115950  872m 44s (- 568m 39s) completed: 60%) loss_native: 0.0532  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0038  loss_weighted_foot_contact: 0.0022  loss: 0.0592  lr: 0.0000 `

## Update 90000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_090000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:349- 382 niter:134050  1011m 28s (- 433m 29s) completed: 70%) loss_native: 0.0532  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0040  loss_weighted_foot_contact: 0.0023  loss: 0.0595  lr: 0.0000 `

## Live status, 2027-01-02 12:21 KST

The calibrated training arm is still active at update 137,300 (71% per the training log). Its latest 50-update window reports native loss 0.0538, weighted velocity 0.0038, weighted foot 0.0023, total loss 0.0599, and learning rate 0.0000. FID summaries are committed through update 80,000. The update-90,000 matched physical panel is complete; its full-test FID evaluation is still running, with sample generation underway. At the host check, GPU 0 was occupied by evaluation, GPU 1 by calibrated training, and GPUs 2 and 3 were idle. The branch has the latest validation-panel commit; the current status is being pushed now. Training and milestone evaluations remain unfinished.

## Additional update-130000 evaluation launched, 2027-01-02 12:23 KST

The update-90,000 FID run was already active, so I left it untouched. To get a current-stage comparison sooner, I launched the existing physical-panel and full-test FID scripts for the latest available milestone checkpoint (update 130,000) in separate sessions, assigned to GPUs 2 and 3. Their logs and outputs are under `/disk2/janine/mardm_geometric_calibrated_20270101/{logs,eval}`. The existing evaluation queue remains active for the intervening 100k–120k milestones and future checkpoints; it will see the 130k summaries after they are published and skip duplicates.

## Evaluation update, 2027-01-02 13:42 KST

The update-130,000 physical panel is complete and recorded in `EXPERIMENT.md`. Its full-test FID remains in progress, as does the previously active update-90,000 FID. Using idle GPU 2, I also started the matched physical panels for updates 100,000, 110,000, and 120,000; those outputs will be published as each completes. Training remains active (latest observed update 147,800, total loss 0.0596). GPU 1 remains assigned to training; GPU 0 and GPU 3 are occupied by the 90k and 130k FID evaluations respectively. Existing jobs were left untouched.

## Update 100000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_100000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:395- 364 niter:151650  1148m 46s (- 301m 52s) completed: 79%) loss_native: 0.0529  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0038  loss_weighted_foot_contact: 0.0023  loss: 0.0589  lr: 0.0000 `

## Update 110000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_110000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:441- 346 niter:169250  1285m 2s (- 168m 56s) completed: 88%) loss_native: 0.0521  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0038  loss_weighted_foot_contact: 0.0022  loss: 0.0580  lr: 0.0000 `

## Update 120000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_120000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:487- 378 niter:186900  1420m 46s (- 34m 58s) completed: 97%) loss_native: 0.0523  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0037  loss_weighted_foot_contact: 0.0022  loss: 0.0582  lr: 0.0000 `

## Update-130000 full-test evaluation

The full-test evaluation completed on 4,648 HumanML3D test samples with the EMA checkpoint. FID is 0.72882; predicted R-Precision is 0.47784 / 0.67491 / 0.77560; matching distance is 3.35282; diversity is 10.68921; CLIP alignment is 0.63114. The detailed summary and checkpoint hash are recorded under `fid/update_130000/` and in `EXPERIMENT.md`.

## Live status, 2027-01-02 19:05 KST

Training is still active at update 189,550 (98% per the log); latest total loss is 0.0573 (native 0.0514, weighted velocity 0.0037, weighted foot 0.0022). Full-test FID results are recorded through update 110,000 and at update 130,000. The update-120,000 matched physical panel is complete and pushed. Its full-test FID is now running on GPU 2. The host check showed GPU 1 assigned to training; GPUs 0 and 3 idle. No active training or evaluation job was interrupted.

## Training complete, 2027-01-02 20:24 KST

The calibrated training arm reached update 191,500 (100%) and completed its final validation pass; validation loss was 0.062. The final logged 50-update window reports native loss 0.0541, unweighted velocity and foot losses 0.0000 at displayed precision, weighted velocity 0.0042, weighted foot 0.0023, total loss 0.0606, and learning rate 0.0000. Full-test FID results through update 110,000 and at 130,000 are committed. The update-120,000 FID remains in progress; two evaluations for that checkpoint/output directory are currently active on separate GPUs, and were left untouched. Later milestone evaluations remain in the existing queue.

## Update 130000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_130000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:499- 382 niter:191500  1456m 16s (- 0m 0s) completed:100%) loss_native: 0.0541  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0042  loss_weighted_foot_contact: 0.0023  loss: 0.0606  lr: 0.0000 `

## Update 140000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_140000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:499- 382 niter:191500  1456m 16s (- 0m 0s) completed:100%) loss_native: 0.0541  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0042  loss_weighted_foot_contact: 0.0023  loss: 0.0606  lr: 0.0000 `

## Update 150000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_150000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:499- 382 niter:191500  1456m 16s (- 0m 0s) completed:100%) loss_native: 0.0541  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0042  loss_weighted_foot_contact: 0.0023  loss: 0.0606  lr: 0.0000 `

## Update 160000

Checkpoint: `/disk2/janine/mardm_geometric_calibrated_20270101/checkpoints/t2m/mdm_geometric_calibrated/model/update_160000.tar` (stored on the training volume).

Latest 50-update training log: `ep/it:499- 382 niter:191500  1456m 16s (- 0m 0s) completed:100%) loss_native: 0.0541  loss_joint_position: 0.0000  loss_joint_velocity: 0.0000  loss_foot_contact: 0.0000  loss_weighted_joint_position: 0.0000  loss_weighted_joint_velocity: 0.0042  loss_weighted_foot_contact: 0.0023  loss: 0.0606  lr: 0.0000 `
