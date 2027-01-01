#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/sogang/jaehoon/MARDM-fix/MARDM
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
DATA=/disk4/jaehoon
BASE=/disk2/janine/mardm_geometric_calibrated_20270101
CALIBRATION_CKPT=/disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/checkpoints/t2m/MARDM_mdm_geometry_3loss/model/latest.tar
OUT="$ROOT/results/mdm_geometric_losses/calibrated"
TRAIN_CKPTS="$BASE/checkpoints"
TRAIN_NAME=mdm_geometric_calibrated
mkdir -p "$BASE/logs" "$BASE/eval" "$OUT"
exec >>"$BASE/logs/queue.log" 2>&1
cd "$ROOT"

log() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" >&2; }

find_free_gpu() {
  local rows index uuid used util busy candidate stable=0 found
  candidate=
  while :; do
    found=0
    rows=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)
    while IFS=, read -r index uuid used util; do
      index=$(echo "$index" | xargs); uuid=$(echo "$uuid" | xargs)
      used=$(echo "$used" | xargs); util=$(echo "$util" | xargs)
      [[ "$used" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] || continue
      (( used <= 1200 && util <= 5 )) || continue
      busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' | grep -Fxc "$uuid" || true)
      (( busy == 0 )) || continue
      found=1
      if [[ "$candidate" == "$index" ]]; then
        stable=$((stable + 1))
      else
        candidate=$index; stable=1
      fi
      if (( stable >= 3 )); then
        printf '%s\n' "$index"
        return 0
      fi
      break
    done <<< "$rows"
    if (( found == 0 )); then candidate=; stable=0; fi
    log "No genuinely idle GPU yet; waiting 30s."
    sleep 30
  done
}

gpu_idle_now() {
  local wanted=$1 row index uuid used util busy
  row=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F, -v wanted="$wanted" '$1+0 == wanted {print; exit}')
  [[ -n "$row" ]] || return 1
  IFS=, read -r index uuid used util <<< "$row"
  uuid=$(echo "$uuid" | xargs); used=$(echo "$used" | xargs); util=$(echo "$util" | xargs)
  [[ "$used" =~ ^[0-9]+$ && "$util" =~ ^[0-9]+$ ]] || return 1
  (( used <= 1200 && util <= 5 )) || return 1
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits 2>/dev/null \
         | tr -d '[:space:]' | grep -Fxc "$uuid" || true)
  (( busy == 0 ))
}

wait_for_checkpoint_stable() {
  local previous= stable=0 current
  while :; do
    current=$(stat -c '%s:%Y' "$CALIBRATION_CKPT" 2>/dev/null || true)
    if [[ -n "$current" && "$current" == "$previous" ]]; then
      stable=$((stable + 1))
      (( stable >= 3 )) && return 0
    else
      stable=0; previous=$current
    fi
    log "Waiting for corrected-run raw checkpoint to be stable before read."
    sleep 30
  done
}

publish() {
  local message=$1
  if git -C "$ROOT" add results/mdm_geometric_losses/calibrated \
      train_MARDM.py evaluate_physical_panel.py research/mdm-geometric-losses/calibrate_geometric_weights.py \
      research/mdm-geometric-losses/run_calibrated_queue.sh; then
    if git -C "$ROOT" diff --cached --quiet; then return 0; fi
    git -C "$ROOT" commit -m "$message" || return 1
    local attempt
    for attempt in 1 2 3 4 5; do
      git -C "$ROOT" fetch origin research/mdm-geometric-losses || return 1
      git -C "$ROOT" rebase origin/research/mdm-geometric-losses || return 1
      if git -C "$ROOT" push origin research/mdm-geometric-losses; then return 0; fi
      sleep 3
    done
    return 1
  fi
}

log "Queue active on research/mdm-geometric-losses; waiting for an idle GPU."
while :; do
  GPU=$(find_free_gpu)
  log "GPU $GPU is idle across three checks; waiting for stable checkpoint file."
  wait_for_checkpoint_stable
  if gpu_idle_now "$GPU"; then break; fi
  log "GPU $GPU became occupied during checkpoint stabilization; selecting another idle GPU."
done
log "Starting read-only gradient calibration on GPU $GPU."
CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4 "$PY" -u research/mdm-geometric-losses/calibrate_geometric_weights.py \
  --checkpoint "$CALIBRATION_CKPT" --dataset-dir "$DATA" --output-dir "$OUT" \
  --calibration-batches 12 --verification-batches 8

CAL_JSON="$OUT/calibration.json"
USABLE=$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1])).get("calibration_usable", False)).lower())' "$CAL_JSON")
if [[ "$USABLE" != true ]]; then
  log "Calibration stability gate failed; not launching training with unstable weights."
  cat > "$OUT/EXPERIMENT.md" <<EOF
# Calibrated MARDM-SiT arm

Gradient calibration completed on the corrected clean-endpoint raw checkpoint. The stability gate in \
[\`calibration.json\`](calibration.json) did not pass, so training was held for investigation. Per-batch and \
five-bin statistics are in [\`gradient_statistics.csv\`](gradient_statistics.csv). No checkpoint or running job was modified.
EOF
  publish "Record calibrated geometric gradient diagnostics"
  exit 2
fi

LAMBDAS=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))["weights"]; print(d["lambda_vel"], d["lambda_foot"])' "$CAL_JSON")
read -r LAMBDA_VEL LAMBDA_FOOT <<< "$LAMBDAS"
cat > "$OUT/EXPERIMENT.md" <<EOF
# Calibrated MARDM-SiT arm

Gradient calibration used the corrected clean-endpoint raw checkpoint recorded in \
[\`calibration.json\`](calibration.json). Selected fixed weights: \`lambda_pos=0\`, \`lambda_vel=$LAMBDA_VEL\`, \
\`lambda_foot=$LAMBDA_FOOT\`. The target weighted gradient ratio is 0.2; independent verification results and \
five timestep-bin distributions are reported in the calibration JSON and CSV.

Training starts from scratch with seed 3407 and the same model initialization path, architecture, frozen AE, \
HumanML3D data, batch size 64, optimizer, schedule, EMA, masks, and corrected clean-endpoint objective as the \
corrected (1,1,1) run. No calibration checkpoint weights or optimizer updates are used for initialization.

Queue status: calibration complete; training launch pending.
EOF
cat > "$OUT/training_config.json" <<EOF
{
  "arm": "$TRAIN_NAME",
  "status": "launching",
  "initialization": "fresh seed-3407 initialization, matching corrected (1,1,1) run; calibration checkpoint not used",
  "architecture": "MARDM-SiT-XL",
  "dataset": "HumanML3D",
  "seed": 3407,
  "batch_size": 64,
  "epochs": 500,
  "warm_up_updates": 2000,
  "learning_rate": 0.0002,
  "milestones": [50000],
  "lr_decay": 0.1,
  "optimizer": "AdamW(betas=(0.9,0.99), weight_decay=1e-5)",
  "diffmlps_batch_mul": 4,
  "num_workers": 4,
  "ema_decay": 0.9999,
  "lambda_pos": 0.0,
  "lambda_vel": $LAMBDA_VEL,
  "lambda_foot": $LAMBDA_FOOT,
  "training_gpu": $GPU,
  "checkpoint_dir": "$TRAIN_CKPTS/t2m/$TRAIN_NAME/model",
  "log": "$BASE/logs/train.log",
  "retained_updates": [2000, 5000, 10000, 20000, 24000]
}
EOF
publish "Record calibrated MARDM-SiT training configuration"

mkdir -p "$TRAIN_CKPTS/t2m/AE/model"
if [[ ! -e "$TRAIN_CKPTS/t2m/AE/model/latest.tar" ]]; then
  ln -s /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar "$TRAIN_CKPTS/t2m/AE/model/latest.tar"
fi
log "Launching fresh calibrated arm on GPU $GPU with fixed weights ($LAMBDA_VEL, $LAMBDA_FOOT)."
CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4 "$PY" -u train_MARDM.py \
  --dataset_name t2m --dataset_dir "$DATA" --checkpoints_dir "$TRAIN_CKPTS" \
  --name "$TRAIN_NAME" --model MARDM-SiT-XL --ae_name AE --seed 3407 --batch_size 64 \
  --epoch 500 --warm_up_iter 2000 --lr 0.0002 --milestones 50000 --lr_decay 0.1 \
  --diffmlps_batch_mul 4 --num_workers 4 --log_every 50 \
  --lambda_rcxyz 0 --lambda_vel "$LAMBDA_VEL" --lambda_fc "$LAMBDA_FOOT" \
  > "$BASE/logs/train.log" 2>&1 &
TRAIN_PID=$!
sleep 15
if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
  log "Training process exited during startup; inspect $BASE/logs/train.log."
  exit 3
fi
config_tmp="$OUT/training_config.json.tmp"
"$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); d["status"]="running"; d["training_pid"] = int(sys.argv[2]); print(json.dumps(d,indent=2))' \
  "$OUT/training_config.json" "$TRAIN_PID" > "$config_tmp"
mv "$config_tmp" "$OUT/training_config.json"
cat >> "$OUT/EXPERIMENT.md" <<EOF

Launch confirmed: GPU $GPU, PID $TRAIN_PID. Training log: \`$BASE/logs/train.log\`. The training process uses a \
separate checkpoint directory and retains raw/EMA weights at updates 2k, 5k, 10k, 20k, 24k and each subsequent \
10k milestone. Weighted and unweighted geometric terms are logged independently.
EOF
publish "Launch calibrated MARDM-SiT training arm"

MILESTONES=(2000 5000 10000 20000 24000)
for ((step=30000; step<=191500; step+=10000)); do MILESTONES+=("$step"); done
for step in "${MILESTONES[@]}"; do
  checkpoint="$TRAIN_CKPTS/t2m/$TRAIN_NAME/model/update_$(printf '%06d' "$step").tar"
  while [[ ! -f "$checkpoint" ]] && kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 60; done
  [[ -f "$checkpoint" ]] || continue
  progress="$OUT/TRAINING_PROGRESS.md"
  if ! grep -q "update $step" "$progress" 2>/dev/null; then
    train_line=$(grep 'ep/it:' "$BASE/logs/train.log" | tail -n 1 || true)
    mkdir -p "$OUT"
    printf '\n## Update %s\n\nCheckpoint: `%s` (stored on the training volume).\n\nLatest 50-update training log: `%s`\n' \
      "$step" "$checkpoint" "$train_line" >> "$progress"
    publish "Record calibrated arm training update $step"
  fi

  eval_gpu=$(find_free_gpu)
  panel_tmp="$BASE/eval/physical_update_$step"
  CUDA_VISIBLE_DEVICES="$eval_gpu" OMP_NUM_THREADS=4 "$PY" -u evaluate_physical_panel.py \
    --checkpoints_dir "$TRAIN_CKPTS" --name "$TRAIN_NAME" --checkpoint-path "$checkpoint" \
    --dataset_dir "$DATA" --out_dir "$panel_tmp" --device cuda \
    > "$BASE/logs/physical_update_$step.log" 2>&1
  mkdir -p "$OUT/physical_panel/update_$step"
  cp "$panel_tmp/summary.json" "$OUT/physical_panel/update_$step/summary.json"
  printf '\n### Matched validation physical panel, update %s\n\n' "$step" >> "$OUT/EXPERIMENT.md"
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("Panel items: %d. Checkpoint SHA-256: `%s`." % (d["panel_count"],d["checkpoint_sha256"])); [print("- %s: mean %.6g, median %.6g" % (k,v["mean"],v["median"])) for k,v in d["metrics"].items()]' \
    "$OUT/physical_panel/update_$step/summary.json" >> "$OUT/EXPERIMENT.md"
  publish "Record calibrated arm validation panel update $step"

  fid_gpu=$(find_free_gpu)
  fid_tmp="$BASE/eval/fid_update_$step"
  CUDA_VISIBLE_DEVICES="$fid_gpu" OMP_NUM_THREADS=4 "$PY" -u research/mdm-geometric-losses/evaluate_fid_distributed.py \
    --checkpoint "$checkpoint" --checkpoints_dir "$TRAIN_CKPTS" --dataset_dir "$DATA" \
    --output_dir "$fid_tmp" --world_size 1 \
    > "$BASE/logs/fid_update_$step.log" 2>&1
  mkdir -p "$OUT/fid/update_$step"
  cp "$fid_tmp/summary.json" "$OUT/fid/update_$step/summary.json"
  printf '\n### Full-test evaluation, update %s\n\n' "$step" >> "$OUT/EXPERIMENT.md"
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("Checkpoint SHA-256: `%s`." % d.get("checkpoint_sha256")); print(json.dumps(d.get("metrics",{}),indent=2))' \
    "$OUT/fid/update_$step/summary.json" >> "$OUT/EXPERIMENT.md"
  publish "Record calibrated arm full-test metrics update $step"
done

wait "$TRAIN_PID" || true
log "Training process finished; queue completed milestone evaluations that had saved checkpoints."
