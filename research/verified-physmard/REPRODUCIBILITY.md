# Reproducibility record

Python executable: `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python` (Python 3.10, PyTorch 2.2.0, CUDA 12.1 build). `PYTHONPATH` was the `research/verified-physmard` checkout root. All runs used the existing environment and no dependencies were installed. P0 and J3 GPU visibility is recorded in their run manifests; `CUDA_VISIBLE_DEVICES` maps the assigned physical device to `cuda:0` in each command.

The command blocks record the invocation/configuration used. Checkpoints and generated NPZ arrays remain under `/disk4/jaehoon/physmard_verified_20261217`; only logs, configs, hashes, metrics, reports and the 9.7 MB video zip are pushed.

## P3 refit

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/contact-likelihood-recovery/scripts/fit_corrected_p3.py \
  --dataset-root /disk4/jaehoon/HumanML3D \
  --run-dir /disk4/jaehoon/physmard_verified_20261217/P3 \
  --device cuda:0 --seed 20261204 --train-clips 512 --validation-clips 128 \
  --epochs 20 --batch-feet 16 \
  --reference-manifest /disk3/jaehoon/physmard_scheme2_20261204/posterior_fit_512_128_seed20261204_pd/manifest.json \
  --adapt-updates 64
```

This command performs the 20 weak-supervised epochs and the 64-update label-free adaptation (geometry population frozen); it is not a smoke-only run.

## P0 contact-conditioning schedule

Shared base / AE / posterior paths are the base initializer and AE in `results/training/checkpoint_manifest.json`, P3 `/disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt`, and config `/disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json`. Shared flags: `--device cuda:0 --seed 2026121601 --batch-size 16 --lr 0.0001 --warmup 75 --ema-decay 0.99`; optimizer is AdamW with betas `(0.9,0.99)` and weight decay `1e-5`.

```sh
# Updates 1–3,000 (checkpoint configuration labels the arm L).
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/contact-likelihood-recovery/scripts/train_contact_arms.py \
  --arm L --output /disk4/jaehoon/physmard_verified_20261217/P0_stage1 \
  --initializer /disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar \
  --posterior /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --posterior-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --dataset-root /disk4/jaehoon/HumanML3D \
  --ae-checkpoint /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar \
  --device cuda:0 --seed 2026121601 --updates 3000 --batch-size 16 --lr 1e-4 --warmup 75 --ema-decay 0.99

# Resume to update 4,000 and unfreeze the conditioning head at 1e-5.
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/contact-likelihood-recovery/scripts/train_contact_arms.py \
  --arm L --output /disk4/jaehoon/physmard_verified_20261217/P0_head_4000 \
  --resume /disk4/jaehoon/physmard_verified_20261217/P0_stage1/checkpoint_003000.pt \
  --initializer /disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar \
  --posterior /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --posterior-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --dataset-root /disk4/jaehoon/HumanML3D \
  --ae-checkpoint /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar \
  --device cuda:0 --seed 2026121601 --updates 4000 --batch-size 16 --lr 1e-4 --warmup 75 --ema-decay 0.99 \
  --unfreeze-conditioning-head --head-lr 1e-5

# Resume to update 5,000; this final checkpoint metadata labels the arm P0.
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/contact-likelihood-recovery/scripts/train_contact_arms.py \
  --arm P0 --output /disk4/jaehoon/physmard_verified_20261217/P0_final_5000 \
  --resume /disk4/jaehoon/physmard_verified_20261217/P0_head_4000/checkpoint_004000.pt \
  --initializer /disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar \
  --posterior /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --posterior-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --dataset-root /disk4/jaehoon/HumanML3D \
  --ae-checkpoint /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar \
  --device cuda:0 --seed 2026121601 --updates 5000 --batch-size 16 --lr 1e-4 --warmup 75 --ema-decay 0.99 \
  --unfreeze-conditioning-head --head-lr 1e-5
```

The resume stages restore saved optimizer/RNG/data-order state. The code adds the final requested update to its save-step set, so checkpoints at 4,000 and 5,000 are written without an explicit `--save-steps` override.

## J3

```sh
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u train_physmard.py \
  --arm J3 --dataset-dir /disk4/jaehoon \
  --base-checkpoint /disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar \
  --p0-checkpoint /disk4/jaehoon/physmard_verified_20261217/P0_final_5000/checkpoint_005000.pt \
  --p3-checkpoint /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --p3-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --ae-checkpoint /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar \
  --output /disk4/jaehoon/physmard_verified_20261217/J3 \
  --updates 1000 --batch-size 4 --device cuda:0 --seed 2026121601 --num-workers 4 --diagnostics-every 100
```

The launch redirected standard output to `/disk4/jaehoon/physmard_verified_20261217/logs/J3.log`. Configuration includes AdamW, LRs `1e-4 / 1e-5 / 1e-6`, warmup 75, EMA `.99`, no clipping, and checkpoint steps `[0,100,300,1000]`.

## Generation and evaluation

```sh
# New P0 and J3 each use ordinary text-conditioned learned P3 priors.
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/verified-physmard/generate_verified_panel.py \
  --arm Verified_P0_EMA \
  --p0-checkpoint /disk4/jaehoon/physmard_verified_20261217/P0_final_5000/checkpoint_005000.pt \
  --p3-checkpoint /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --p3-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --device cuda:0 --batch-size 8

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/verified-physmard/generate_verified_panel.py \
  --arm Verified_J3_EMA \
  --p0-checkpoint /disk4/jaehoon/physmard_verified_20261217/P0_final_5000/checkpoint_005000.pt \
  --p3-checkpoint /disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt \
  --p3-config /disk4/jaehoon/physmard_verified_20261217/P3/p3_corrected_config.json \
  --j3-checkpoint /disk4/jaehoon/physmard_verified_20261217/J3/checkpoint_001000.pt \
  --device cuda:0 --batch-size 8

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/verified-physmard/evaluate_verified_panel.py

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/verified-physmard/evaluate_b6_persistent_support_speed.py --device cuda:0

PYTHONPATH=/home/sogang/.codex/worktrees/contact-likelihood-recovery/MARDM \
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/verified-physmard/render_verified_comparisons.py
```

The fixed panel generator uses the pre-existing batch-size-8 protocol with paired seed reset per batch. Arrays and their SHA-256 identities are listed in `results/evaluation/panel_artifact_manifest.json`.
