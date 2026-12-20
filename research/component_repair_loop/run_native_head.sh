#!/bin/sh
set -eu
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
R=research/component_repair_loop/results
S=research/component_repair_loop
STORE=${REPAIR_STORE:-/disk3/jaehoon/component_repair_loop_20261220}
pass() { "$PY" -c "import json; assert json.load(open('$R/$1.json'))['gate_pass']" 2>/dev/null; }
count() { find "$STORE/native_head_capture_$1" -name '*.pt' 2>/dev/null | wc -l; }
if [ "$(count train)" -lt 32 ]; then
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_capture.py" train --shard 0 & p0=$!
 CUDA_VISIBLE_DEVICES=3 "$PY" -u "$S/native_head_capture.py" train --shard 1 & p1=$!
 wait "$p0"; wait "$p1"
fi
[ "$(count calibration)" -ge 4 ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_capture.py" calibration
[ -f "$R/native_head_fit.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_fit.py" fit
[ -f "$R/native_head_calibration.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_fit.py" calibration
if pass native_head_calibration; then
 [ "$(count development)" -ge 6 ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_capture.py" development
 [ -f "$R/native_head_development.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_fit.py" development
 if pass native_head_development; then
  [ -f "$R/native_head_rollout_development.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_native.py" development
  if pass native_head_rollout_development; then
   [ -f "$R/native_head_rollout_confirmation_P.json" ] || CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_native.py" confirmation_P
  fi
 fi
fi
