#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/sogang/jaehoon/MARDM-fix/MARDM
GLOVE_ROOT=/home/sogang/jaehoon/MARDM
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
DATA=/disk4/jaehoon
BASE=/disk2/janine/mardm_geometric_calibrated_20270101
CKPTS="$BASE/checkpoints"
NAME=mdm_geometric_calibrated
OUT="$ROOT/results/mdm_geometric_losses/calibrated"
mkdir -p "$BASE/logs" "$BASE/eval" "$OUT"
exec >>"$BASE/logs/evaluation_queue.log" 2>&1

log() { printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" >&2; }

find_free_gpu() {
  local rows index uuid used util busy candidate= stable=0 found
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
      if [[ "$candidate" == "$index" ]]; then stable=$((stable + 1)); else candidate=$index; stable=1; fi
      if (( stable >= 3 )); then printf '%s\n' "$index"; return 0; fi
      break
    done <<< "$rows"
    if (( found == 0 )); then candidate=; stable=0; fi
    log "No genuinely idle evaluation GPU yet; waiting 30s."
    sleep 30
  done
}

publish() {
  local message=$1 attempt
  git -C "$ROOT" add results/mdm_geometric_losses/calibrated research/mdm-geometric-losses/monitor_calibrated_evaluations.sh || return 1
  git -C "$ROOT" diff --cached --quiet && return 0
  git -C "$ROOT" commit -m "$message" || return 1
  for attempt in 1 2 3 4 5; do
    git -C "$ROOT" fetch origin research/mdm-geometric-losses || return 1
    git -C "$ROOT" rebase origin/research/mdm-geometric-losses || return 1
    git -C "$ROOT" push origin research/mdm-geometric-losses && return 0
    sleep 3
  done
  return 1
}

append_summary() {
  local kind=$1 step=$2 summary=$3
  if [[ "$kind" == physical ]]; then
    printf '\n### Matched validation physical panel, update %s\n\n' "$step" >> "$OUT/EXPERIMENT.md"
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("Panel items: %d. Checkpoint SHA-256: `%s`." % (d["panel_count"],d["checkpoint_sha256"])); [print("- %s: mean %.6g, median %.6g" % (k,v["mean"],v["median"])) for k,v in d["metrics"].items()]' "$summary" >> "$OUT/EXPERIMENT.md"
  else
    printf '\n### Full-test evaluation, update %s\n\n' "$step" >> "$OUT/EXPERIMENT.md"
    "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("Checkpoint SHA-256: `%s`." % d.get("checkpoint_sha256")); print(json.dumps(d.get("metrics",{}),indent=2))' "$summary" >> "$OUT/EXPERIMENT.md"
  fi
}

MILESTONES=(5000 10000 20000 24000)
for ((step=30000; step<=191500; step+=10000)); do MILESTONES+=("$step"); done
for step in "${MILESTONES[@]}"; do
  checkpoint="$CKPTS/t2m/$NAME/model/update_$(printf '%06d' "$step").tar"
  while [[ ! -f "$checkpoint" ]]; do sleep 60; done
  if ! grep -q "update $step" "$OUT/TRAINING_PROGRESS.md" 2>/dev/null; then
    train_line=$( (grep 'ep/it:' "$BASE/logs/train.log"; grep 'ep/it:' "$BASE/logs/train_resume.log" 2>/dev/null || true) | tail -n 1 || true)
    printf '\n## Update %s\n\nCheckpoint: `%s` (stored on the training volume).\n\nLatest 50-update training log: `%s`\n' \
      "$step" "$checkpoint" "$train_line" >> "$OUT/TRAINING_PROGRESS.md"
    publish "Record calibrated arm training update $step"
  fi

  physical_summary="$OUT/physical_panel/update_$step/summary.json"
  if [[ ! -f "$physical_summary" ]]; then
    while :; do
      gpu=$(find_free_gpu)
      tmp="$BASE/eval/physical_update_$step"
      if CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 "$PY" -u "$ROOT/evaluate_physical_panel.py" \
          --checkpoints_dir "$CKPTS" --name "$NAME" --checkpoint-path "$checkpoint" \
          --dataset_dir "$DATA" --out_dir "$tmp" --device cuda \
          > "$BASE/logs/physical_update_$step.log" 2>&1 && [[ -f "$tmp/summary.json" ]]; then
        mkdir -p "$(dirname "$physical_summary")"; cp "$tmp/summary.json" "$physical_summary"
        append_summary physical "$step" "$physical_summary"
        publish "Record calibrated arm validation panel update $step"
        break
      fi
      log "Physical panel update $step failed; retaining training and retrying later."
      sleep 300
    done
  fi

  fid_summary="$OUT/fid/update_$step/summary.json"
  if [[ ! -f "$fid_summary" ]]; then
    while :; do
      gpu=$(find_free_gpu)
      tmp="$BASE/eval/fid_update_$step"
      if (cd "$GLOVE_ROOT" && CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 "$PY" -u \
          "$ROOT/research/mdm-geometric-losses/evaluate_fid_distributed.py" \
          --checkpoint "$checkpoint" --checkpoints_dir "$CKPTS" --dataset_dir "$DATA" \
          --output_dir "$tmp" --world_size 1) > "$BASE/logs/fid_update_$step.log" 2>&1 \
          && [[ -f "$tmp/summary.json" ]]; then
        mkdir -p "$(dirname "$fid_summary")"; cp "$tmp/summary.json" "$fid_summary"
        append_summary fid "$step" "$fid_summary"
        publish "Record calibrated arm full-test metrics update $step"
        break
      fi
      log "Full-test FID update $step failed; retaining training and retrying later."
      sleep 300
    done
  fi
done
