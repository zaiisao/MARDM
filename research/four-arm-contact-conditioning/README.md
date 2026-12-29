# Four-arm contact conditioning

The study branch starts from `origin/human-rewrite` at `11bee9a`. It compares direct conditioning (A/C) with the same direct pathway plus a zero-initialized, MAR-side contact residual (B/D), crossed with paired-difference supervision (C/D). The existing AE, text encoder, posterior, deployment prior, diffusion model and MAR backbone remain frozen.

The MAR residual adapts the historical aligned local cross-attention idea from `origin/research/direct-denoiser-contact-conditioning` at `726b9e14`. It encodes the two feet and the four ordered contact states assigned to each latent token, attends to both feet at the same or adjacent tokens, shares one residual module across MAR blocks, and has no geometry input. This is intentionally smaller than the historical per-block geometry-plus-contact implementation. Its final residual projection starts at zero.

The paired cache and supervised reduction are reused from the historical direct-denoiser experiment: `/disk1/jaehoon/direct_denoiser_contact_20261221/paired_current.npz`, SHA-256 `6f80bbc71428e19522d94cd92af3e023baa178a1b1eeefdfcf2800889f2bffe4`. It contains the 117 screened training sources, shared-context pair targets, masks, geometry, ordered states and text features. The model predicts clean latents at a shared diffusion time with shared noise, then supervises `(pred_1 - pred_0)` against `(target_1 - target_0)` on the cached aligned mask. C and D use the one shared coefficient recorded in `calibration.json`.

## Run

Use the registered MARDM environment. The isolated research worktree is `/tmp/physmard-four-arm-contact-conditioning`; the server output and logs are under `/disk2/janine/mardm_four_arm_contact_conditioning/`.

```sh
cd /tmp/physmard-four-arm-contact-conditioning
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python

CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/run.py preflight
CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/run.py calibrate

CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/run.py train --arm A --steps 500 > /disk2/janine/mardm_four_arm_contact_conditioning/logs/arm_A.stdout 2>&1 &
CUDA_VISIBLE_DEVICES=1 "$P" research/four-arm-contact-conditioning/run.py train --arm B --steps 500 > /disk2/janine/mardm_four_arm_contact_conditioning/logs/arm_B.stdout 2>&1 &
CUDA_VISIBLE_DEVICES=2 "$P" research/four-arm-contact-conditioning/run.py train --arm C --steps 500 > /disk2/janine/mardm_four_arm_contact_conditioning/logs/arm_C.stdout 2>&1 &
CUDA_VISIBLE_DEVICES=3 "$P" research/four-arm-contact-conditioning/run.py train --arm D --steps 500 > /disk2/janine/mardm_four_arm_contact_conditioning/logs/arm_D.stdout 2>&1 &
wait
```

Resume each arm from `arm_X/checkpoint_0500.pt` with `--steps 1000`, then from `checkpoint_1000.pt` with `--steps 2000`. Checkpoints store only trainable weights, optimizer state, native-stream permutation/cursor, pair RNG state and Python/NumPy/PyTorch RNG states. Training uses AdamW, learning rate `0.001`, betas `(0.9, 0.999)`, zero weight decay, global gradient clipping at `1.0`, batch 16, and a fixed 2,000-update budget. The reconstruction term is the current VLB returned by `MARDM.forward_loss`; no physical loss is called.

All arms use the same seed, native source permutation and per-update dataset/forward seed. C and D use the same pair pool, pair sampling stream, shared timestep and noise. GPU IDs above were observed idle during preflight; recheck `nvidia-smi` before starting any run.

See `REPORT.md` for the final results and `run.py` for exact training and calibration code.

## Evaluation

The final matched panel and source-level summaries use these commands. Run each arm on a separate available GPU and keep outputs under the experiment directory.

```sh
CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/run.py diagnose --arm A --step 2000
CUDA_VISIBLE_DEVICES=1 "$P" research/four-arm-contact-conditioning/run.py diagnose --arm B --step 2000
CUDA_VISIBLE_DEVICES=2 "$P" research/four-arm-contact-conditioning/run.py diagnose --arm C --step 2000
CUDA_VISIBLE_DEVICES=3 "$P" research/four-arm-contact-conditioning/run.py diagnose --arm D --step 2000
CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/evaluate_controlled.py --arm A --step 2000
CUDA_VISIBLE_DEVICES=1 "$P" research/four-arm-contact-conditioning/evaluate_controlled.py --arm B --step 2000
CUDA_VISIBLE_DEVICES=2 "$P" research/four-arm-contact-conditioning/evaluate_controlled.py --arm C --step 2000
CUDA_VISIBLE_DEVICES=3 "$P" research/four-arm-contact-conditioning/evaluate_controlled.py --arm D --step 2000

CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/evaluate_quality.py --arm A --step 0
CUDA_VISIBLE_DEVICES=0 "$P" research/four-arm-contact-conditioning/evaluate_quality.py --arm A --step 2000
CUDA_VISIBLE_DEVICES=1 "$P" research/four-arm-contact-conditioning/evaluate_quality.py --arm B --step 2000
CUDA_VISIBLE_DEVICES=2 "$P" research/four-arm-contact-conditioning/evaluate_quality.py --arm C --step 2000
CUDA_VISIBLE_DEVICES=3 "$P" research/four-arm-contact-conditioning/evaluate_quality.py --arm D --step 2000
"$P" research/four-arm-contact-conditioning/analyze_controlled.py --step 2000
"$P" research/four-arm-contact-conditioning/analyze_quality_panel.py --step 2000
```

Quality metrics and captured arrays use one fixed seed, contact-prior plans, CFG 1, 18 MAR iterations, 50 diffusion steps and the 256-motion length-stratified test panel. `--capture-only` recreates the same quality motion panels without recomputing the metrics. Outputs are summarized in `results/training_summary.json`, `REPORT.md`, and the committed CSV and PNG files under `results/`.
