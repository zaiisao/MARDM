# Corrected PhysMARD training report

**Branch:** `research/verified-physmard`  
**External run root:** `/disk4/jaehoon/physmard_verified_20261217`  
**Status:** P3 and P0 stages 1–2 complete; P0 stage 3 running; J3 pending.

## Matched baseline protocol

The primary baseline is the previous corrected contact-likelihood recovery run at `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217`. Source manifests and prior configuration files were inspected. The new run keeps the same base generator initializer, HumanML3D split, seeds, P0 stage schedule, J3 optimizer, learning rates, batch sizes, EMA, checkpoint schedule, and fixed 256-entry generation panel. The intentional protocol changes are the accumulated verified implementation corrections and a newly refit P3, including feature statistics computed with the historical repeat-first velocity convention. Existing trained posterior normalization buffers were not rewritten; the new P3 fit starts from its documented anatomical initialization and computes its own consistent feature statistics.

| Component | Reused settings |
|---|---|
| Base MARDM | `/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar`; SHA-256 `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57` |
| Frozen AE | `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`; SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79` |
| P3 | Reference split manifest SHA-256 `0bc797fda1952dd6da496029fb8bd8a53bf3f972dfa44e55a4f8697ef88f4622`; 512 train / 128 held-out motions; seed `20261204`; 20 weak-supervision epochs, 4 geometry draws, batch-feet 16; then 64 label-free updates with geometry population frozen; AdamW LR `2e-4`, weight decay `1e-4`, 4 geometry draws, weak path weight 10 during supervised epochs. |
| P0 | Seed `2026121601`; batch 16; AdamW, contact LR `1e-4`, warmup 75, EMA `.99`; stage 1 3,000 updates, stage 2 resumes to 4,000 with conditioning-head LR `1e-5`, stage 3 resumes to 5,000. |
| J3 | Seed `2026121601`; batch 4; 1,000 updates; AdamW; generator/posterior/tolerance LR `1e-4` / `1e-5` / `1e-6`; warmup 75; EMA `.99`; no gradient clipping; saves at 0, 100, 300, and 1,000. Objective remains `A + B_height + B_pitch + B_velocity - C + D`. |

All training is run on GPU 0, NVIDIA RTX A6000, in `/home/sogang/mnt/db_2/anaconda3/envs/MARDM`. Checkpoint binaries and raw full logs remain outside Git; compact machine-readable histories, run manifests and checkpoint hashes are versioned under `results/training/` as stages finish.

## P3 — complete

The refit completed 1,280 weak-supervised optimizer updates and 64 label-free adaptation updates. All reported validation values were finite. The split and initialization are recorded in the external run manifest and copied P3 histories/config in `results/training/P3/`.

Final held-out statistics after adaptation:

- Negative contact log partition: `-217.3755`.
- Geometry KL: `7.7708` nats.
- Weak-path NLL: `188.7870` (weak labels are diagnostic heuristics, not ground truth).
- Frame occupancy for states 0–6: `[0.1793, 0.5293, 0.0362, 0.1755, 0.0183, 0.0274, 0.0340]`.
- Mean transition rate: `0.1183` per frame.
- Weak-label MAP agreement: `0.7543`; posterior probability on weak state: `0.7333`.
- Mean posterior geometry: `[-0.1488, -0.4421, 0.7896, -0.0949, 1.0933, -0.0982]`; mean marginal SD: `[0.0194, 0.0133, 0.0276, 0.0151, 0.0324, 0.0239]`.
- Physical scales: air height mean `0.11640 m`, air-height SD `0.06904 m`, contact-height SD `0.02534 m`, flat-pitch SD `0.10217 rad`, other-pitch mean/SD `-0.42623 / 0.29864 rad`, stick/slide/free speed SD `0.06040 / 0.22122 / 0.49954 m/s` (checkpoint calibration; held-out estimated means are in the P3 history).
- Framewise-argmax contact episodes (count / mean / median frames): state 1 `819 / 24.86 / 11`, state 2 `656 / 1.71 / 1`, state 3 `589 / 10.92 / 3`, state 4 `380 / 1.31 / 1`, state 5 `172 / 5.31 / 2`, state 6 `563 / 2.11 / 1`.
- Final posterior checkpoint: `/disk4/jaehoon/physmard_verified_20261217/P3/posterior_update_64.pt`; SHA-256 `7fe5eff79b6f9cd5c4a43e78a626e499a7766515ac6d23c28e7da65ec4e0edd6`.

The previous corrected P3 held-out record is preserved under the prior experiment path: negative log partition `-391.4342`, geometry KL `17.1994`, weak-path NLL `313.7608`, and weak-label MAP agreement `0.6855`. It was an adaptation-only fit (`0` weak-supervised epochs, 64 label-free updates), whereas this requested refit uses the historical 20-epoch weak-supervision schedule plus 64 label-free updates. Feature statistics also follow the corrected first-frame convention. These P3 scores are descriptive, not a controlled same-schedule comparison. The single validation summary is not evidence of broad generalization.

## P0 — stage 1 complete

The first 3,000 contact-conditioning updates completed with no nonfinite losses or gradients. Across 3,000 updates, loss mean/median were `0.01689 / 0.01591`; unclipped gradient norm mean/max were `0.00700 / 0.07766`. The update-3,000 checkpoint SHA-256 is recorded in `results/training/P0_stage1/milestone.json`; its binary remains external. Stage 2 resumes the same optimizer state and data-order/RNG state, unfreezes the conditioning head, and continues to update 4,000.

## P0 — stage 2 complete; stage 3 running

The head-unfreeze resume completed updates 3,001–4,000 with finite losses and gradient norms. Stage loss mean was `0.01635`; unclipped gradient norm mean/max were `0.01901 / 0.16212`. Checkpoint SHA-256 and full stage history are in `results/training/P0_stage2/`. The final 1,000 updates are running from this exact state.

## P0 final stage and J3

Training updates, objective-term diagnostics, per-group gradients, parameter evolution, anomaly checks, checkpoint locations and hashes will be appended here as the remaining stages complete. P0 contact-plan interventions will use newly sampled conditions from this P3 posterior. J3 diagnostics are computed every 100 updates; the instrumentation is committed separately and does not change objective or optimizer behavior.
