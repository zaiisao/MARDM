#!/bin/sh
set -eu
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
S=research/component_repair_loop
R=$S/results
pass() { "$PY" -c "import json; assert json.load(open('$R/$1.json'))['gate_pass']" 2>/dev/null; }
[ -f "$R/structured_speed_fit.json" ] || "$PY" -u "$S/structured_speed_fit.py"
[ -f "$R/structured_speed_native_development.json" ] || "$PY" -u "$S/structured_speed_native.py" development
if pass structured_speed_native_development; then
 [ -f "$R/structured_speed_native_confirmation_S.json" ] || sh "$S/run_structured_speed_parallel.sh" confirmation_S
 if pass structured_speed_native_confirmation_S; then
  [ -f "$R/structured_speed_native_prior_R.json" ] || sh "$S/run_structured_speed_parallel.sh" prior_R
 fi
fi
