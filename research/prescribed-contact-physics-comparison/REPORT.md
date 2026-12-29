# Prescribed contact execution: matched mature physics checkpoint pair

## Milestone 1 — identity and inference setup

This comparison uses the matched update-2,000 historical pair. The original directory names in the task brief had moved: the files are now `A_reconstruction/step_2000.pt` and `B_physics/step_2000.pt` under `/disk2/janine/mardm_historical_optimizer_recovery_2k/`. Their SHA-256 values match the existing `controlled_intervention_corrected/current_localized_2000.json` record exactly. Both checkpoint dictionaries report `total_it=2000` and contain raw `mardm` and EMA `ema_mardm` weights.

| Property | R — reconstruction only | P — reconstruction + physical likelihood |
|---|---|---|
| Checkpoint | `A_reconstruction/step_2000.pt` | `B_physics/step_2000.pt` |
| Checkpoint SHA-256 | `edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787` | `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` |
| Update | 2,000 | 2,000 |
| Shared initialization SHA-256 | `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec` | same |
| Generator | text-conditioned MARDM-DDPM-XL | same |
| Contact conditioning | direct physical state/geometry input | same |
| Dual conditioning | no | no |
| Prediction target | x-start | same |
| Reconstruction objective | same direct x-start VLB/reconstruction path | same |
| `c_PIDM` | 0 | `0.0003890523122530724` |

The two on-disk training configs are otherwise identical; their only differences are `c_pidm` and the assigned device. Config hashes and asset provenance are in `checkpoint_manifest.json`.

P used the historical `physical_nll` implementation, with the clipped posterior variance for the sampled diffusion timestep and `variance_scale=sqrt(posterior_variance/c_PIDM)`. Its active components were grounded contact height, flat-contact pitch for flat sticking/sliding states, horizontal support velocity on STICK transitions, and minimum-landmark penetration. It did **not** train with AIR-height likelihood, non-flat contact pitch, vertical velocity, or SLIDE velocity terms. Contact-observation scales loaded from the matched posterior were contact-height SD `0.0202876180 m`, flat-pitch SD `0.0940244123 rad`, and STICK horizontal-speed SD `0.0326435044 m/s`. The posterior AIR-height SD is an inference-model scale and was not an active generator likelihood term in P.

The frozen AE hash is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`. The canonical HumanML3D `Mean.npy` and `Std.npy` hashes match the training configs exactly. Generation uses the historical model definition/checkpoint key contract from `controlled_contact_generation.py`; CPU compatibility checks loaded both raw and EMA states for R and P with no unexpected keys. The only missing model keys were the 302 `clip_model.*` weights, which the historical loader intentionally permits. `AE.decode` is treated as canonical-normalized RIC and is denormalized once before world-coordinate reconstruction.

The evaluator and plan source is the corrected prescribed-contact experiment at `0390662`, including its per-foot state masks, matched target/opposite clearance windows, destination-frame support region, and transition-edge handling. All 16 plan texts, state sequences, durations, groups, and eight seeds were validated against its committed manifest. The generation adapter passes each prescribed state tensor into the historical generator's `contact_condition` call and checks exact equality during replay. It resets Python, NumPy, PyTorch, and CUDA RNGs for every plan/seed, uses CFG 1, 18 MAR iterations, 50 DDPM steps, temperature 1, and temporal stride 4. It does not sample the contact prior or alter generated feet after sampling.

## Results status

R/raw generation produced 48 of 128 motions on GPU 3 while GPUs 0–2 were occupied by the existing finite-update audit. The audit then started another process on GPU 3. To avoid competing, the inference process was stopped cleanly after saving its current motion; all 48 outputs remain on disk and are checkpoint/plan/seed identified. The adapter now reuses only outputs whose checkpoint hash, arm, weight type, and prescribed sequence match exactly, then resumes missing motions. Generation is paused until the frozen audit releases the GPUs. No training or optimizer updates are part of this experiment.
