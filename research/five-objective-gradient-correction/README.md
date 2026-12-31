# Frozen five-objective gradient correction

This research-only mode uses the frozen update-2,000 physics checkpoint and the existing mixed-timestep replay. It computes five observable edge-speed gradients on exactly the final linear weight and bias of `DiffMLPs.net.final_layer`, forms the regularized joint direction, and evaluates disposable finite parameter displacements. No optimizer, EMA, scheduler, or model state is retained.

Project runtime: `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`.

Train one matched replicate:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --stronger-c2-only --five-objective-correction --conditions mixed \
  --split train --replicate 0 --device cuda:0 \
  --out /disk2/janine/mardm_five_objective_gradient_correction/train_r0
```

Repeat for training replicates 1 and 2, using separate GPUs and output directories. Apply a training-derived displacement to the same fixed validation replay without recomputing its coefficients:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --stronger-c2-only --five-objective-correction --conditions mixed \
  --apply-displacement /disk2/janine/mardm_five_objective_gradient_correction/train_r0/five_displacements_0.pt \
  --split val --replicate 3 --device cuda:0 \
  --out /disk2/janine/mardm_five_objective_gradient_correction/heldout_r0
```

The server output contains a one-proposal displacement payload and compact CSV/JSON measurements. Candidate updates are reconstructed from the AdamW proposal plus saved selected-layer directions. Do not commit the displacement payload.
