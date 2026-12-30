# Matched temporal denoiser continuation under C2

## Milestone 1 — implementation and preflight

This experiment starts from the verified physics-trained `B_physics` update-2,000 checkpoint (`0158048…df0cc0c1`, SHA-256 in `experiment.json`) and continues the existing trainer for exactly 100 updates per arm. The matched objective is the existing reconstruction and physical likelihood sum, including AIR height, plus the existing C2 amplitude component at native precision 1. The saved contact posterior, AE, optimizer and scheduler are resumed; no production training code or checkpoint is modified.

The three residual adapters are inserted after the existing denoiser residual blocks and before its final prediction layer. They have 123,681 (A), 121,347 (B) and 124,340 (C) parameters. B and C use the original selected-token coordinates on a per-motion, per-replica, per-CFG grid and only exchange queried tokens within radius two. The zero-initialized output projection makes the checkpoint prediction-preserving at update 2,000.

GPU preflight ran on an NVIDIA RTX A6000 using the MARDM Python environment. The new B+C2 replay exactly matched the frozen velocity replay on the fixed draw: reconstruction, all five physical components, C2 increment and total had zero absolute error; the predicted latent hash and shared-parameter gradient hash matched. The adapter path checks found zero response beyond radius two and across groups, and nonzero local responses for B/C after a reversible nonzero projection probe.

Raw and EMA initial generation matched the unadapted checkpoint exactly for the fixed early left-lift plan and seed, including decoded motion, world motion, prescribed states, geometry and both posterior readouts. All three adapters received all 18 prescribed-contact calls.

The optimizer preflight mapped all 462 saved parameter slots and all 160 populated moment states exactly. Newly added adapter parameter tensors began without optimizer state. A disposable one-clip AdamW step was finite, changed only parameters with gradients, and retained `None`-gradient skip behavior. The original checkpoint SHA remained unchanged.

Numerical details are in the three machine-readable JSON files under `results/`. At +25, all three arms have saved complete raw/EMA/optimizer checkpoints outside Git. Checkpoint SHA-256 values are recorded in `experiment.json`; JSONL training curves through +25 are in `results/training_progress_2000_2025.jsonl`. Across all 25 shared updates, batch indices/data, sampled diffusion timesteps, states and geometry, and forward RNG before/after hashes match exactly between A, B and C. The arms are continuing toward +50 and +100.

## Planned evaluation

Training checkpoints are stored outside Git under `/disk2/janine/mardm_temporal_denoiser_c2/{A,B,C}`. The fixed prescribed contact panel and the existing corrected per-foot evaluator remain the primary behavior check. Results will be added at each requested milestone; raw weights are primary and EMA is reported separately.
