# Reproduction

Run from the verified repository root in the MARDM environment. The commands use an isolated GPU and a new output directory. Paths and hashes for the initializers are in training_config.json.

```sh
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
BASE=/disk4/jaehoon/pidm_timestep_recovery_20261218
EXP=research/pidm-timestep-recovery
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES=2 "$PY" -u "$EXP/calibrate.py" \
  --config /disk4/jaehoon/physmard_verified_20261217/J3/training_config.json \
  --out "$BASE/calibration.json"
C=$("$PY" -c "import json; print(json.load(open('$BASE/calibration.json'))['applied_coefficient'])")
CUDA_VISIBLE_DEVICES=2 "$PY" -u train_physmard.py --arm J3 \
  --dataset-dir /disk4/jaehoon \
  --base-checkpoint /disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar \
  --p0-checkpoint /disk4/jaehoon/physmard_verified_20261217/P0_final_5000/checkpoint_005000.pt \
  --p3-checkpoint /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --p3-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --ae-checkpoint /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar \
  --output "$BASE/J3" --updates 1000 --batch-size 4 --device cuda:0 \
  --seed 2026121601 --num-workers 4 --diagnostics-every 100 --c-pidm "$C"
for STEP in 100 300 1000; do
  CK=$(printf '%s/J3/checkpoint_%06d.pt' "$BASE" "$STEP")
  CUDA_VISIBLE_DEVICES=0 "$PY" -u "$EXP/calibrate.py" \
    --config "$BASE/J3/training_config.json" --checkpoint "$CK" \
    --coefficient "$C" --out "$BASE/gradient_step_${STEP}.json"
done
CUDA_VISIBLE_DEVICES=2 "$PY" -u "$EXP/evaluate.py" \
  --checkpoint "$BASE/J3/checkpoint_001000.pt" --coefficient "$C" \
  --output "$BASE/evaluation" --device cuda:0
OPENBLAS_NUM_THREADS=1 "$PY" "$EXP/historical_distributions.py" \
  --out "$EXP/results/historical_distributions.json"
OPENBLAS_NUM_THREADS=1 "$PY" "$EXP/analyze.py" --external "$BASE" --out "$EXP/results"
"$PY" "$EXP/verify_pairing.py" --evaluation "$BASE/evaluation" --out "$EXP/results/baseline_pairing_check.json"
"$PY" "$EXP/render.py" --evaluation "$BASE/evaluation" --out "$BASE/visuals"
cp "$BASE/evaluation/"*.json "$BASE/evaluation/per_motion_results.jsonl" "$EXP/results/"
"$PY" "$EXP/write_report.py" --results "$EXP/results" --external "$BASE"
"$PY" "$EXP/package.py" --external "$BASE" --experiment "$EXP"
```

Copy calibration JSON and PNG, gradient JSON and PNG, training JSONL and checkpoint SHA256 inventory into the experiment directory as well. The archived transfer script expects the historical panel, reference arrays and evaluation normalization paths in research/physical-likelihood-transfer/run_transfer_diagnostic.py. The renderer requires ffmpeg. The recorded run used GPU 2 for training and evaluation and GPU 0 for checkpoint diagnostics.
