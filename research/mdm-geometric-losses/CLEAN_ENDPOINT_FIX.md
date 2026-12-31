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

The corrected run uses the same SiT-XL model, frozen AE, HumanML3D data, seed 3407, batch size 64, 500-epoch schedule, 2,000-update warmup, AdamW (2e-4, betas 0.9/0.99, weight decay 1e-5), original masks and loss reductions, and all three geometric-loss coefficients set to 1.0. It starts without `--is_continue` in a separate output directory. The launch path, command, and start confirmation are appended after launch.
