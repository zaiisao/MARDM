#!/bin/sh
set -eu
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
S=research/component_repair_loop
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/structured_clearance_native.py" "$1" --shard 0 & p0=$!
CUDA_VISIBLE_DEVICES=3 "$PY" -u "$S/structured_clearance_native.py" "$1" --shard 1 & p1=$!
wait "$p0"; wait "$p1"
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/structured_clearance_native.py" "$1"
