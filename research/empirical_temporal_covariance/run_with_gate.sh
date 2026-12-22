#!/bin/sh
# Usage: sh research/empirical_temporal_covariance/run_with_gate.sh /new/output/path /path/window_covariances.npz [cuda:2]
set -u
out=$1
cov=$2
device=${3:-cuda:2}
python_bin=${PYTHON_BIN:-/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python}
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
"$python_bin" -u -m research.empirical_temporal_covariance.run --device "$device" --out "$out" --covariance "$cov" &
pid=$!
"$python_bin" -u -m research.correlated_sticking.watchdog --pid "$pid" --out "$out" &
gate=$!
wait "$pid"
status=$?
wait "$gate"
exit "$status"
