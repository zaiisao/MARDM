# Matched temporal denoiser continuation under C2

## Milestone 1 — implementation and preflight

This experiment starts from the verified physics-trained `B_physics` update-2,000 checkpoint (`0158048…df0cc0c1`, SHA-256 in `experiment.json`) and continues the existing trainer for exactly 100 updates per arm. The matched objective is the existing reconstruction and physical likelihood sum, including AIR height, plus the existing C2 amplitude component at native precision 1. The saved contact posterior, AE, optimizer and scheduler are resumed; no production training code or checkpoint is modified.

The three residual adapters are inserted after the existing denoiser residual blocks and before its final prediction layer. They have 123,681 (A), 121,347 (B) and 124,340 (C) parameters. B and C use the original selected-token coordinates on a per-motion, per-replica, per-CFG grid and only exchange queried tokens within radius two. The zero-initialized output projection makes the checkpoint prediction-preserving at update 2,000.

GPU preflight ran on an NVIDIA RTX A6000 using the MARDM Python environment. The new B+C2 replay exactly matched the frozen velocity replay on the fixed draw: reconstruction, all five physical components, C2 increment and total had zero absolute error; the predicted latent hash and shared-parameter gradient hash matched. The adapter path checks found zero response beyond radius two and across groups, and nonzero local responses for B/C after a reversible nonzero projection probe.

Raw and EMA initial generation matched the unadapted checkpoint exactly for the fixed early left-lift plan and seed, including decoded motion, world motion, prescribed states, geometry and both posterior readouts. All three adapters received all 18 prescribed-contact calls.

The optimizer preflight mapped all 462 saved parameter slots and all 160 populated moment states exactly. Newly added adapter parameter tensors began without optimizer state. A disposable one-clip AdamW step was finite, changed only parameters with gradients, and retained `None`-gradient skip behavior. The original checkpoint SHA remained unchanged.

Numerical details are in the three machine-readable JSON files under `results/`. All three arms completed exactly 100 updates. Every logged objective was finite and global gradient clipping activated on all 100 updates in every arm. Across all 100 updates and all three arms, batch/data, timestep, posterior geometry/state and forward RNG hashes had zero mismatches. Elapsed times were 573 s (A), 621 s (B) and 601 s (C) under concurrent GPU workloads. The complete 300-row log is in `results/training_progress_2000_2100.jsonl`; update-2100 checkpoint hashes are in `experiment.json`.

The first direct noisy-token Jacobian measurements are complete for all arms at +0/+25/+50/+100, using eight source-motion groups and native timesteps 0, 4, 9, 12, 24, 40 and 49. A remains exactly pointwise. B's mean neighboring-to-self response ratio across offsets ±1/±2 and timesteps is 0 at +0, 2.77e-6 at +25, 3.66e-6 at +50 and 5.33e-6 at +100. C's corresponding values are 0, 1.43e-6, 1.36e-6 and 1.81e-6. Maximum individual ratios at +100 were 1.68e-5 for B and 7.58e-6 for C. Both mechanisms learned a measurable but very weak local path; these measurements do not by themselves show useful coordination. Full rows and means are in the `temporal_sensitivity_*.csv` files.

## Planned evaluation

Training checkpoints are stored outside Git under `/disk2/janine/mardm_temporal_denoiser_c2/{A,B,C}`. The fixed prescribed contact panel and the existing corrected per-foot evaluator remain the primary behavior check. Results will be added at each requested milestone; raw weights are primary and EMA is reported separately.

## Milestone 3 — primary panel generation in progress

The matched raw baseline panels (update 2,000, both RAW and EMA) and all A/B/C raw panels at +25 and +50 have been generated on NVIDIA RTX A6000 GPUs and evaluated with the corrected prescribed-contact evaluator. The +100 raw A and B panels are also complete and evaluated; +100 C is still generating. Generated arrays, prescribed states, posterior readouts, geometry and checkpoint identities remain on the research server under `/disk2/janine/mardm_temporal_denoiser_c2/generation/`.

Evaluated per-motion, per-foot, event, confusion, plan-identification and compressed per-frame physical measurements are saved under `results/prescribed/`. Paired bootstrap comparisons are still running, so no behavioral conclusion is drawn in this partial milestone. The separate 256-prompt baseline quality panel is complete for RAW and EMA; its trained-arm comparisons are still running.
