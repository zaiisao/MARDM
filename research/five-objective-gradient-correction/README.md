# Frozen five-objective gradient correction

This research-only mode compares the existing frozen B+C2 AdamW proposal with five observable edge-speed objectives. It performs disposable one-step replays; it does not train or save model checkpoints.

## Reproduction

Use the existing `MARDM` environment and the exact checkpoint in the report. Each training batch is replayed independently:

```bash
python research/frozen-velocity-counterbalance/run_replay.py \
  --stronger-c2-only --five-objective-correction --conditions mixed \
  --split train --replicate 0 --device cuda:0 --cpu-threads 2 \
  --out /disk2/janine/mardm_five_objective_gradient_correction/train_r0
```

Repeat with `--replicate 1/2`, distinct output directories and available GPUs. Apply a training-derived displacement to the fixed validation replay with:

```bash
python research/frozen-velocity-counterbalance/run_replay.py \
  --stronger-c2-only --five-objective-correction --conditions mixed \
  --apply-displacement /disk2/janine/mardm_five_objective_gradient_correction/train_r0/five_displacements_0.pt \
  --split val --replicate 3 --device cuda:0 --cpu-threads 2 \
  --out /disk2/janine/mardm_five_objective_gradient_correction/heldout_r0
```

Large displacement payloads and edge tables remain on the research server. Compact results are under `results/`.
