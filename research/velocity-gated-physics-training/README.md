# Velocity-gated physical supervision

This campaign continues corrected P0 with frozen corrected P3 and native RIC.
The production velocity gate is opt-in. The default retains all velocity
observations. The gated variant retains only STICK transition velocity
observations, including their Gaussian normalizers. Height and pitch remain
unchanged.

## Reproduction

Run from the repository root in the MARDM environment. The scripts bind the
existing server checkpoints and validation assets in `vg_common.py` and
`eval_common.py`. Outputs are written to `OUT` in `vg_common.py`. Use a new
output directory when rerunning training. The training script refuses to
overwrite an arm directory.

```sh
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
export PYTHONPATH="$PWD:$PWD/research/velocity-gated-physics-training"
DIR=research/velocity-gated-physics-training
"$PY" -m pytest -q "$DIR/test_velocity_gating.py"
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/reconcile.py"
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/train.py" --arm calibrate
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/train.py" --arm A
CUDA_VISIBLE_DEVICES=3 "$PY" -u "$DIR/train.py" --arm B
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/train.py" --arm C
CUDA_VISIBLE_DEVICES=3 "$PY" -u "$DIR/train.py" --arm D
for ARM in P0 A B C D; do
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$DIR/evaluate.py" --arm "$ARM"
done
"$PY" "$DIR/training_audit.py"
"$PY" "$DIR/analyze.py"
"$PY" "$DIR/subgroups.py"
CUDA_VISIBLE_DEVICES=1 "$PY" "$DIR/standing.py"
"$PY" "$DIR/render.py"
```

Choose available GPUs before running. GPU numbers above are examples of the
devices used in this campaign. Evaluation resumes completed setting files.
The two generation draws share random streams across arms and conditions.
A single training seed limits inference about training variability.

## Outputs

Training checkpoints, optimizer states, generated example tensors and videos
remain under `/disk3/jaehoon/velocity_gated_physics_training_20261220`.
Compact configurations, logs, source-level results and paired statistics are
stored under `results/`. Checkpoint hashes are recorded in the training audit.

The fixed plans for recorded conditions come from the frozen P3 posterior
applied to held-out reference motions. These are external to the generator but
are inferred labels, without independent contact verification. Text plans use
the frozen P3 text prior. Manual plans are explicit cyclic templates and their
phase shifts. Standing and constant sliding templates have no shift effect.

The final packaging and verification steps are

```sh
CUDA_VISIBLE_DEVICES=1 "$PY" "$DIR/save_plans.py"
"$PY" "$DIR/package.py"
"$PY" "$DIR/summarize.py"
"$PY" "$DIR/verify_outputs.py"
```

The parity tests read the pinned base implementation from Git history.
The complete run passed five tests. The plan audit matched all 3,024
generated records and verified nine server-side videos.
