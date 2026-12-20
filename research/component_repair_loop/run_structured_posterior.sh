#!/bin/sh
set -eu
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
S=research/component_repair_loop
R=$S/results
STORE=${REPAIR_STORE:-/disk3/jaehoon/component_repair_loop_20261220}
pass() { "$PY" -c "import json; assert json.load(open('$R/$1.json'))['gate_pass']" 2>/dev/null; }
if [ "$(find "$STORE/structured_posterior_train" -name '*.pt' 2>/dev/null | wc -l)" -lt 64 ]; then
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/structured_posterior_cache.py" --shard 0 & p0=$!
 CUDA_VISIBLE_DEVICES=3 "$PY" -u "$S/structured_posterior_cache.py" --shard 1 & p1=$!
 wait "$p0"; wait "$p1"
fi
export CUDA_VISIBLE_DEVICES=1
[ -f "$R/structured_posterior_fit.json" ] || "$PY" -u "$S/structured_posterior_fit.py"
[ -f "$R/structured_posterior_native_development.json" ] || "$PY" -u "$S/structured_posterior_native.py" development
if pass structured_posterior_native_development; then
 [ -f "$R/structured_posterior_native_confirmation_S.json" ] || "$PY" -u "$S/structured_posterior_native.py" confirmation_S
 if pass structured_posterior_native_confirmation_S; then
  [ -f "$R/structured_posterior_native_prior_R.json" ] || "$PY" -u "$S/structured_posterior_native.py" prior_R
 fi
fi
