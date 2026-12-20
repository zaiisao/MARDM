#!/bin/sh
set -eu
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
S=research/component_repair_loop
R=$S/results
STORE=${REPAIR_STORE:-/disk3/jaehoon/component_repair_loop_20261220}
pass() { "$PY" -c "import json; assert json.load(open('$R/$1.json'))['gate_pass']" 2>/dev/null; }
if [ "$(find "$STORE/native_head_extra" -name '*.pt' 2>/dev/null | wc -l)" -lt 96 ]; then
 CUDA_VISIBLE_DEVICES=1 "$PY" -u "$S/native_head_expand.py" --shard 0 & p0=$!
 CUDA_VISIBLE_DEVICES=3 "$PY" -u "$S/native_head_expand.py" --shard 1 & p1=$!
 wait "$p0"; wait "$p1"
fi
export CUDA_VISIBLE_DEVICES=1
[ -f "$R/native_head_expanded_fit.json" ] || "$PY" -u "$S/native_head_expanded_fit.py" fit
[ -f "$R/native_head_expanded_calibration.json" ] || "$PY" -u "$S/native_head_expanded_fit.py" calibration
if pass native_head_expanded_calibration; then
 [ "$(find "$STORE/native_head_capture_development" -name '*.pt' 2>/dev/null | wc -l)" -ge 6 ] || "$PY" -u "$S/native_head_capture.py" development
 [ -f "$R/native_head_expanded_development.json" ] || "$PY" -u "$S/native_head_expanded_fit.py" development
 if pass native_head_expanded_development; then
  [ -f "$R/native_head_expanded_rollout_development.json" ] || "$PY" -u "$S/native_head_expanded_native.py" development
  if pass native_head_expanded_rollout_development; then
   [ -f "$R/native_head_expanded_rollout_confirmation_P.json" ] || "$PY" -u "$S/native_head_expanded_native.py" confirmation_P
   if pass native_head_expanded_rollout_confirmation_P; then
    [ -f "$R/native_head_expanded_caption_Q.json" ] || "$PY" -u "$S/native_head_expanded_caption.py"
   fi
  fi
 fi
fi
