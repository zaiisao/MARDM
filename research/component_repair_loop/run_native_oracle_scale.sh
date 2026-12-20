#!/bin/sh
set -eu
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
S=research/component_repair_loop/native_oracle_scale.py
R=research/component_repair_loop/results
STORE=${REPAIR_STORE:-/disk3/jaehoon/component_repair_loop_20261220}
if [ ! -f "$STORE/native_oracle_scale_prepared.pt" ]; then
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S" cache --shard 0 &
 p0=$!
 CUDA_VISIBLE_DEVICES=3 "$PY" -u "$S" cache --shard 1 &
 p1=$!
 wait "$p0"; wait "$p1"
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S" prepare
fi
if [ "$(find "$STORE/native_oracle_scale_edits" -name '*.pt' 2>/dev/null | wc -l)" -lt 96 ]; then
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S" oracle --shard 0 &
 p0=$!
 CUDA_VISIBLE_DEVICES=3 "$PY" -u "$S" oracle --shard 1 &
 p1=$!
 wait "$p0"; wait "$p1"
fi
[ -f "$R/native_oracle_scale_fit.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S" fit
[ -f "$R/native_oracle_scale_calibration.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S" calibration
if "$PY" -c 'import json; assert json.load(open("research/component_repair_loop/results/native_oracle_scale_calibration.json"))["gate_pass"]'; then
 [ -f "$R/native_oracle_scale_development.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S" development
fi
