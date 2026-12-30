# Constrained displacement diagnostic

This branch extends the frozen native replay with disposable post-AdamW
displacement projections. It does not change `physical_nll`, c_PIDM, the
checkpoint, or persistent optimizer state.

Run one training batch after an A6000 is actually free:

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --stronger-c2-only --constrained-displacement --conditions mixed \
  --split train --replicate 0 --device cuda:0 \
  --out /disk2/janine/mardm_constrained_gradient_intervention/train_r0
```

Use replicates 0, 1, and 2 for the three training batches. The replay writes
compact CSV/JSON results and a large temporary displacement bundle under the
server output directory. It does not write a model checkpoint. Apply each
training-built bundle to the independent validation draw with:

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/run_replay.py \
  --stronger-c2-only --apply-displacement \
  /disk2/janine/mardm_constrained_gradient_intervention/train_r0/displacements_0.pt \
  --conditions mixed --split val --replicate 3 --device cuda:0 \
  --out /disk2/janine/mardm_constrained_gradient_intervention/heldout_r0
```

The projected subset is explicitly restricted to the last two DiffMLP residual
blocks and output layer. Per-target grouped constraints include the fixed
gradient contribution from all other parameters. The native velocity blocks
remain the finite-motion evaluation units. The subset and grouping do not
constitute a full-generator, individual-block projection.
