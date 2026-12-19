#!/bin/sh
set -eu
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
D=research/component_validation_pipeline
"$PY" -u "$D/run_pipeline.py" --resume --budget-hours 8
"$PY" -u "$D/diagnostics/semantics.py"
"$PY" "$D/component_summary.py"
"$PY" "$D/synthesize.py"
"$PY" "$D/report.py"
