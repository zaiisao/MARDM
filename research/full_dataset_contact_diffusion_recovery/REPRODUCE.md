# Reproduction

Use the MARDM environment at
`/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`.
Run from the repository root with `PYTHONPATH=.` and select an available GPU
with `CUDA_VISIBLE_DEVICES`. The scripts default to the project paths in
`common.py`. Before reproducing, redirect `STORE` and the output directory
to a new location in a separate worktree to preserve the published artifacts.

The executed sequence was the Phase I screen, the single training run, and
the evaluation commands below. Phase I results were committed before training.

```sh
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
PKG=research.full_dataset_contact_diffusion_recovery
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.phase1"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.train"
for step in 0 1000 3000 5000 10000; do
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.evaluate" --step "$step" --count 18 --cfg 1 --controls correct
done
for cfg in 1 4.5; do
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.evaluate" --step 10000 --count 18 --cfg "$cfg"
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.evaluate" --step 10000 --count 18 --cfg "$cfg" --controls reversed --suffix _reversed
done
for step in 0 10000; do
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.teacher_eval" --step "$step"
done
for module in data_manifest contact_coverage checkpoint_manifest artifact_manifest summarize teacher_summary training_curves responses figures event_details focus_summary; do
  PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 "$PY" -u -m "$PKG.$module"
done
```

The J3 historical reference requires the separate command
`"$PY" -m "$PKG.evaluate" --variant J3 --count 18 --cfg 1 --controls correct`.
The original run evaluated 1k, 3k and 5k with correct plans only. The example
loop evaluates all controls at all milestones unless restricted as shown.
The saved initial EMA is the P0 baseline. The historical J3 checkpoint and
all dependencies are listed in the checkpoint manifest.
