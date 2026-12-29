# Frozen native velocity-counterbalance diagnostic

This diagnostic loads the raw update-2,000 physics checkpoint and the native paired MAR training path. It never performs training or saves modified model weights. Four workers can run on four separate A6000s: three use the next three 64-source training batches at the checkpoint's recorded data offset; the fourth uses an independently sampled validation batch.

The worker compares the existing B objective with the signed correlated AIR/SLIDE velocity residual (C1, `rho=0.25`), its `rho=1` control, and the direction-independent amplitude likelihood (C2). It records source, timestep, posterior variance, geometry, sampled-state and mask-alignment evidence; gradients; disposable AdamW updates; and same-draw predicted-clean motion changes. Timing/direction perturbations reuse the decoded paired velocity blocks.

Run with the project's `MARDM` environment:

```sh
OUT=/disk2/janine/mardm_frozen_velocity_counterbalance/replay
mkdir -p "$OUT"
python research/frozen-velocity-counterbalance/run_replay.py --replicate 0 --split train --device cuda:0 --batch-size 64 --out "$OUT"
python research/frozen-velocity-counterbalance/run_replay.py --replicate 1 --split train --device cuda:1 --batch-size 64 --out "$OUT"
python research/frozen-velocity-counterbalance/run_replay.py --replicate 2 --split train --device cuda:2 --batch-size 64 --out "$OUT"
python research/frozen-velocity-counterbalance/run_replay.py --replicate 3 --split val   --device cuda:3 --batch-size 64 --out "$OUT"
```

The exact checkpoint and asset provenance is in `experiment_config.json`. Main likelihood differences are compared by gradients, preferred scales, clipped AdamW movement, and physical motion measurements. Absolute C1 and C2 NLLs are not compared because they observe different feature dimensions.
