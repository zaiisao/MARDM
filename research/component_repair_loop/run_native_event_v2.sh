#!/bin/sh
set -eu
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
export PYTHONPATH="$PWD" REPAIR_DEVICE=cuda:0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run() { script="$1"; shift; "$PY" -u "research/component_repair_loop/$script" "$@"; }
R=research/component_repair_loop/results
[ -f "$R/native_absolute_event_fit_v2.json" ] || run native_absolute_event_fit.py fit --steps 250
[ -f "$R/native_absolute_event_development_v2.json" ] || run native_absolute_event_fit.py development
[ -f "$R/native_absolute_event_calibration_v2.json" ] || run native_absolute_event_calibrate.py
[ -f "$R/native_event_error_breakdown_v2.json" ] || run native_event_error_breakdown.py
[ -f "$R/native_joint_event_ladder_n4_v2.json" ] || run native_joint_event_ladder.py --sources 4
[ -f "$R/native_joint_event_ladder_n32_v2.json" ] || run native_joint_event_ladder.py --sources 32
[ -f "$R/native_oracle_distill_expanded_fit_v2.json" ] || run native_oracle_distill_expanded.py fit
[ -f "$R/native_oracle_distill_expanded_calibration_v2.json" ] || run native_oracle_distill_expanded.py calibration
if "$PY" -c 'import json; assert json.load(open("research/component_repair_loop/results/native_oracle_distill_expanded_calibration_v2.json"))["gate_pass"]'; then
 [ -f "$R/native_oracle_distill_expanded_development_v2.json" ] || run native_oracle_distill_expanded.py development
fi
