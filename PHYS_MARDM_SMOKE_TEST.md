# PhysMARD Smoke Test

- Tested commit: `5d1a30ab3925696839e6821f668f57b2138b374f`
- Environment/device: MARDM conda environment, CUDA 12.4, NVIDIA RTX A6000 (GPU 3)
- Training checkpoint: `/tmp/physmard-smoke/checkpoints/t2m/physmard_smoke/model/latest.tar`
- AE: `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`
- Posterior: `/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt`
- Deployment prior: `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt`

The native `train_MARDM.py` entry point ran for one epoch over 1,292 prepared examples (20 updates at batch size 64) and one validation batch. The temporary dataset directory used the first 67 HumanML3D features and corresponding first 67 mean/std values, matching `dim_pose=67` and the pretrained AE. No source implementation was changed.

Training command (the temporary runner invokes `train_MARDM.py` and records per-update gradients):

```bash
CUDA_VISIBLE_DEVICES=3 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  /tmp/physmard-smoke/runner.py \
  --dataset_name t2m --dataset_dir /tmp/physmard-smoke/data \
  --checkpoints_dir /tmp/physmard-smoke/checkpoints --name physmard_smoke \
  --posterior_contact_checkpoint /disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt \
  --prior_contact_checkpoint /disk3/jaehoon/contact_model_20261223/contact_prior_best.pt \
  --batch_size 64 --epoch 1 --log_every 1 --num_workers 4
```

Generation commands (run from `/tmp/physmard-smoke`; the second uses the native default CFG 4.5):

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/home/sogang/jaehoon/MARDM-fix/MARDM \
  /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  /home/sogang/jaehoon/MARDM-fix/MARDM/sample.py \
  --dataset_name t2m --dataset_dir /tmp/physmard-smoke/data \
  --checkpoints_dir /tmp/physmard-smoke/checkpoints --name physmard_smoke \
  --prior_contact_checkpoint /disk3/jaehoon/contact_model_20261223/contact_prior_best.pt \
  --text_prompt 'a person walks forward' --motion_length 64 --cfg 1 --repeat_times 1

CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/home/sogang/jaehoon/MARDM-fix/MARDM \
  /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  /home/sogang/jaehoon/MARDM-fix/MARDM/sample.py \
  --dataset_name t2m --dataset_dir /tmp/physmard-smoke/data \
  --checkpoints_dir /tmp/physmard-smoke/checkpoints --name physmard_smoke \
  --prior_contact_checkpoint /disk3/jaehoon/contact_model_20261223/contact_prior_best.pt \
  --text_prompt 'a person walks forward' --motion_length 64 --repeat_times 1
```

## Training updates

Losses are per update. Gradient norm is for all trainable MARDM parameters after the combined objective backward pass.

| Update | Reconstruction NLL | Physical NLL | Total | MARDM grad norm |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 534003.56 | 2866.30 | 536869.88 | 1770963.12 |
| 2 | 765257.69 | 2797.43 | 768055.12 | 1958823.88 |
| 3 | 717568.38 | 2530.61 | 720099.00 | 1929926.38 |
| 4 | 545693.50 | 3575.77 | 549269.25 | 1786208.38 |
| 5 | 499125.06 | 3491.40 | 502616.47 | 1684042.12 |
| 6 | 535375.44 | 3730.47 | 539105.88 | 1474092.88 |
| 7 | 824834.62 | 2570.83 | 827405.44 | 2358040.25 |
| 8 | 548264.19 | 4106.59 | 552370.81 | 1678774.50 |
| 9 | 568300.62 | 4048.41 | 572349.06 | 1683601.75 |
| 10 | 521364.00 | 3330.66 | 524694.69 | 1745341.38 |
| 11 | 549242.00 | 2965.73 | 552207.75 | 1858603.00 |
| 12 | 670868.00 | 3516.53 | 674384.56 | 1959102.00 |
| 13 | 786521.25 | 4690.15 | 791211.38 | 2478679.50 |
| 14 | 568536.31 | 3492.56 | 572028.88 | 1793800.25 |
| 15 | 530705.81 | 3354.37 | 534060.19 | 1693601.38 |
| 16 | 755288.94 | 3773.89 | 759062.81 | 1862110.00 |
| 17 | 556351.00 | 2768.20 | 559119.19 | 2156948.50 |
| 18 | 892634.12 | 3277.02 | 895911.12 | 2697576.25 |
| 19 | 428911.78 | 2762.33 | 431674.12 | 1462870.38 |
| 20 | 516013.91 | 2492.14 | 518506.06 | 1713223.62 |

For update 1, separate MARDM gradient norms were `1,764,536.62` from reconstruction and `36,484.75` from physics (physics/reconstruction ratio `0.02068`). The frozen AE decoder output received gradient norm `904.34`; AE parameters and both contact models had no gradients. SHA-256 state hashes for AE, posterior, and prior matched before and after all updates. Both independently loaded contact checkpoints used strict state-dict loading.

Peak PyTorch allocated GPU memory was `15.72 GiB`. Mean interval across measured updates 2–20 was `3.29 s`; the full training process, including initialization, validation, and save, took `84.47 s`. Validation reported total `501105.19`, reconstruction `497390.59`, and physics `3714.58`.

Both generation runs completed with the deployment prior. Decoded output was finite with shape `(64, 22, 3)` for CFG 1 and the native CFG 4.5 default. Physical conditioning was supplied in both paths.

## Runtime notes

The first launch with the raw upstream HumanML3D stats failed because its feature width is 263 while the pretrained AE expects 67 (`Conv1d` expected 67 channels, got 263). The smoke run used a temporary 67D view of the real HumanML3D features and sliced matching statistics. Direct use of the unsliced upstream dataset remains blocked; for that setup, the smallest fix is to slice loaded mean/std to `dim_pose` in the entry points before dataset normalization and decoding.

Two attempts on contended GPUs were interrupted by memory pressure. GPU 0 reached 68 MiB free and failed a 116 MiB allocation; the retry on GPU 1 was stopped when its free memory fell to 6.4 GiB. The complete run on cleared GPU 3 had no runtime errors or OOMs.

The training and generation pipeline passed with the 67D-prepared dataset. Before preliminary training against the raw upstream directory, resolve the mean/std width mismatch above. This 20-update run says nothing about motion quality.
