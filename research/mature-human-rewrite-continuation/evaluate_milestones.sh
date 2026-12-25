#!/usr/bin/env bash
set -euo pipefail
root=$1
arm=$2
gpu=$3
script=/tmp/mardm-mature-continuation/research/mature-human-rewrite-continuation/evaluate_quality.py
python=/disk2/jaesik/miniconda3/envs/PhysMARD/bin/python
for step in 100 500 1000 2000 5000; do
  padded=$(printf '%04d' "$step")
  while [[ ! -s "$root/$arm/metrics_${padded}.json" ]]; do sleep 20; done
  [[ -s "$root/$arm/quality_${padded}.json" ]] && continue
  PYTHONPATH=/disk3/anaconda3/envs/yoon_sd/lib/python3.10/site-packages "$python" -u "$script" \
    --checkpoint "$root/$arm/step_${padded}.pt" \
    --out "$root/$arm/quality_${padded}.json" --device "cuda:$gpu" \
    > "$root/$arm/quality_${padded}.log" 2>&1
done
