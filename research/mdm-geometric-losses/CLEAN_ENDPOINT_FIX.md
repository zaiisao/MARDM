# Clean endpoint recovery correction

## Bug and fix

The linear SiT transport uses `x0` as the Gaussian endpoint and `x1` as clean data:

```text
xt = (1 - t) * x0 + t * x1
ut = x1 - x0
```

The previous `pred_clean = xt - t * model_output` expression did not recover `x1`. It is replaced in `diffusions/transport/transport.py` with:

```text
pred_clean = xt + (1 - t) * model_output
```

The ordinary velocity-matching diffusion loss is unchanged. The geometric losses continue to use the decoded predicted-clean latent, now recovered with the correct endpoint convention.

## Oracle verification

`research/mdm-geometric-losses/verify_clean_endpoint.py` calls the actual `Transport.training_losses()` and linear path sampler with oracle velocity `ut = (x1 - xt) / (1 - t)`. It tests `t = [0, 0.1, 0.5, 0.9, 0.999]`.

| dtype | maximum absolute `pred_clean - x1` error |
|---|---:|
| float64 | 2.22e-16 |
| float32 | 1.19e-7 |

The oracle velocity loss is zero within the same tolerances. Command:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/mdm-geometric-losses/verify_clean_endpoint.py
```

## Previous incorrect run preservation

The old checkpoint directory, logs, per-motion results, and physical evaluation archives remain in `/disk2/janine/mardm_geometric_losses/`. The old trainer and outstanding FID processes were stopped with Ctrl-C. Completed FID repetition summaries parsed from their logs are retained as `fid_restarted_*_partial.json` in the old run's `eval_step_8809` directory. No old checkpoint was overwritten.

## Corrected training launch

The corrected run uses the same SiT-XL model, frozen AE, HumanML3D data, seed 3407, batch size 64, 500-epoch schedule, 2,000-update warmup, AdamW (2e-4, betas 0.9/0.99, weight decay 1e-5), original masks and loss reductions, and all three geometric-loss coefficients set to 1.0. It starts without `--is_continue` in a separate output directory.

Launch confirmation (2027-01-01 02:45 KST): persistent tmux session `mdm_geom_clean_endpoint`, GPU 0. Output directory: `/disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/checkpoints`. The AE symlink resolves to the same checkpoint as the prior run (SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`). Startup reports 500 epochs, 191,500 iterations, 383 train iterations per epoch, and 23 validation batches per epoch. The fresh output directory has no model checkpoint and the command does not pass `--is_continue`.

Exact launch command:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 python -u train_MARDM.py \
  --dataset_name t2m --dataset_dir /disk4/jaehoon \
  --checkpoints_dir /disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/checkpoints \
  --name MARDM_mdm_geometry_3loss --model MARDM-SiT-XL --ae_name AE \
  --seed 3407 --batch_size 64 --epoch 500 --warm_up_iter 2000 \
  --lr 0.0002 --milestones 50000 --lr_decay 0.1 \
  --diffmlps_batch_mul 4 --num_workers 4 --log_every 50 \
  --lambda_rcxyz 1 --lambda_vel 1 --lambda_fc 1
```

The previous trainer and FID processes received Ctrl-C. Their logs and checkpoints remain untouched. Completed FID repetitions parsed from logs remain in partial JSON files under the old run's `/disk2/janine/mardm_geometric_losses/eval_step_8809/` directory. The evaluation entry point now atomically updates its `--repeat_output` JSON after each completed repetition, so corrected-run FID results are available incrementally. No FID results from the corrected run have been produced yet.
