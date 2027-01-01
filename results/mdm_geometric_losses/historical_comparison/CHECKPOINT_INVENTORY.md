# Historical checkpoint inventory and evaluation plan

Inventory updated 2027-01-01 KST. No checkpoint is being retrained. GPU 0 remains occupied by corrected geometric-loss training and has not been interrupted. B_SIT, C_DDPM_Z0 and historical PhysMARD B_physics full-panel evaluations are complete. The historical PhysMARD result includes 4,648/4,648 physical rows and pooled global FID; see `comparison_summary.csv` and `PHYSB_PROGRESS.md`. Human-rewrite physics update-2,000 EMA evaluation is running on GPUs 1–3. Five-objective A/C/D update-2,100 EMA checkpoints are inventoried and queued after that run; GPU 0 training remains untouched.

## Current target

| Model | Checkpoint/update | Exposure and initialization | Weights / architecture | Availability and evaluation |
|---|---|---|---|---|
| MARDM with three geometric losses | EMA snapshot at 24,895; SHA-256 `3fc7cd913dbaeaa61212220ef5fd2d2f9675ec38d0efd04edd5b6e10a41a6cd2` | Training from scratch, seed 3407; 24,895 updates | MARDM-SiT-XL; corrected linear-transport clean endpoint; EMA | Complete 4,648-entry evaluation already in `../full_test_physical/update_24895/`; run time 1,042.9 s on 3 GPUs. This is the reference row for the comparison. |

## Vanilla MARDM-SiT (primary baseline)

| Candidate | Training checkpoint | Exposure and initialization | Weights / architecture | Current evidence |
|---|---|---|---|---|
| B_SIT stage-nearest evaluation | Update 24,000 checkpoint SHA-256 `d1ffdb1519a1b98656da94198b9926782d479f3838685264e0cf9c2a2093ba16` is named in a saved generation manifest, but the checkpoint file is no longer present. The original run retains update 191,500 (`latest.tar` / `update191500.tar`), SHA-256 `aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`. | B_SIT trained from scratch, seed 3407, batch 64, 191,500 updates; shared initial-state SHA-256 `19f83253fac49f3aa643c9572d239760d743a1cbc58ef8d5571f18ad0b7f4d44`. Config lists 383 updates/epoch, LR 2e-4, AdamW betas 0.9/0.99, weight decay 1e-5, warmup 2,000, EMA 0.9999. | MARDM-SiT-XL, linear-interpolant velocity; EMA evaluated. | Full 4,648-entry evaluation completed with MAR=18, CFG=4.5, temperature=1, native SiT sampler. FID 0.56409; R-Precision 0.48989/0.68309/0.78808; matching distance 3.30647; diversity 10.31152; CLIP 0.63481. Full physical metrics are in `B_SIT_U191500_PROGRESS.md`. This is 166,605 updates beyond the target stage and is not stage matched. |

The 24,000 panel and final B_SIT checkpoint are documented in the original `repro_workspace` manifests. The baseline used the same nominal MARDM-SiT-XL, batch, seed, learning rate, optimizer and EMA configuration as the corrected experiment. Its archived training loader used manual saved epoch permutation/cursor indexing (the config notes different worker/RNG mechanics), so the training stream is not asserted to be bit-identical. The corrected run’s clean-endpoint fix does not change B_SIT's `generate` or sampling methods; inference-only code is therefore the same despite training-path instrumentation differences.

## Other original MARDM checkpoints

| Candidate | Checkpoint | Provenance and exposure | Compatibility / status |
|---|---|---|---|
| C_DDPM_Z0 | `/home/sogang/jaehoon/MARDM/repro_workspace/experiments/from_scratch/runs/C_DDPM_Z0/latest.tar`, SHA-256 `87b62d513b83410b7562be2526dab6ab9af049d272ca0bf194ba97284419f0ca`, update 191,500 | From scratch, same seed 3407 and common initial-state SHA as B_SIT; raw and EMA states. | MARDM-DDPM-XL clean-latent parameterization; native DDPM 50-step token sampler inside MAR=18. Mature different-architecture reference, not stage matched. Full 4,648-entry evaluation complete: FID 0.55750, R-Precision 0.47311/0.66114/0.76076, matching distance 3.43197, diversity 10.39984, CLIP 0.61731. See `C_DDPM_Z0_PROGRESS.md`. |
| Direct-x0 DDPM pilot | `/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext/step24000.tar`; update 24,000, raw only, no EMA. | Fine-tuned for 24,000 steps from pretrained `DDPM_MSE` update 191,500, so cumulative exposure is at least 215,500. It is not a 24k-from-scratch checkpoint. | DDPM-XL direct-x0 pilot with a different initialization/parameterization from B_SIT. It can be considered only as a mature/fine-tuning reference, never as the stage-matched vanilla baseline. |

## PhysMARD checkpoints identified

| Family | Available checkpoint | Exposure distinction | Compatibility status |
|---|---|---|---|
| Historical physical-likelihood training | `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`; update 2,000, epoch 6, offset 5,440. | Its config points to `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_A_control/model/latest.tar` at update 12,000, SHA-256 `97dd32760f3ea6a6fc273b973f8f761d627c71112a850b41419b1772760a7503`; about 14,000 cumulative updates, not 2k from scratch. | Contact-conditioned MARDM-DDPM-XL; raw/EMA. EMA evaluation complete on the full 4,648-entry panel using the frozen deployment prior and native DDPM sampler. FID 0.63872; R-Precision 0.48042/0.67599/0.77539; matching distance 3.35924; diversity 10.22859; CLIP 0.63153. Full physical results and paired tables: `PHYSB_PROGRESS.md`, `physB_update2000_u14k_ema/`. |
| Mature human-rewrite physical likelihood | `/disk2/janine/mardm_mature_human_rewrite_20261225/physics_c_0.0003890523122530724/step_2000.pt`, SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`. | Separate run identity from historical B; its initialization also traces to the 12,000-update z0u_A checkpoint and adds 2,000 updates, about 14,000 cumulative exposure. | Direct contact-conditioned continuation; raw/EMA; use deployment prior and native DDPM sampler. |
| AIR-height matched continuation | P0/P1 checkpoints at updates 2,025, 2,050 and 2,100 under `/disk2/janine/mardm_matched_air_height_continuation/` | 25/50/100 continuation updates from the historical physical update-2,000 checkpoint; 2,025/2,050/2,100 cumulative global update position. | Same contact-conditioned family; P0 is historical-objective continuation, P1 adds calibrated AIR-height. |
| Five-objective continuation | A/C/D checkpoints through update 2,100 under `/disk2/janine/mardm_five_objective_continuation/`; update-2,100 hashes: A `ff6383427bf8fb882825331dfe97e7c6763611e1202884f6f12a0c80d63de6ba`, C `6947d8ee258a122a8e4cef7c85b342b1493c29d8a5ad89c89f88eec0cf6bdaae`, D `762a979db3a5c4764716a14a652f4a5a77c9593b50885ac23f206c392a17db71`. | 100 continuation updates from the same update-2,000 physical checkpoint; about 14,100 cumulative exposure from the 12k z0u base. Contact-conditioned; A/C/D update rules differ from geometric-loss training. |

Additional older direct-z0/contact-adapter runs exist at `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_{A_control,B_r0.1,C_r0.3,D_r1.0}/model/it012000.tar`. Their logs state that each began from `/disk4/jaehoon/MARDM/analysis/xstart_pilot/runs/xstart_ext2/init_z0_48k_ema.tar` (SHA-256 `494895cc8e146bb72bc1c4d4090c089f954c20c8b81728dcae060f8aa5a9f44f`) and continued 12,000 updates, so cumulative exposure is at least 60,000. These use an older contact-adapter architecture. The shared initialization and 12k fine-tunes are reported as mature references, not stage matches.

For PhysMARD runs, the contact prior at `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt` has SHA-256 `6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918`, matching the recorded config. Evaluation uses this text-conditioned deployment prior (not oracle ground-truth contact), native DDPM 50-step token sampler, MAR=18, CFG=4.5, temperature=1. Results are kept distinct from the text-only SiT evaluator; geometric contact values remain proxies. No old 256-prompt result is relabeled as a full-test result.

## Evaluation order

1. B_SIT update 191,500 full-panel evaluation is complete. See `B_SIT_u191500_ema/`.
2. C_DDPM_Z0 update 191,500 full-panel evaluation is complete. See `C_DDPM_Z0_u191500_ema/`.
3. Historical B_physics update 2,000 (~14k cumulative) full-panel evaluation is complete. See `physB_update2000_u14k_ema/`.
4. Next, evaluate the distinct mature human-rewrite physics update-2,000 checkpoint and A/C/D five-objective update-2,100 checkpoints. Reuse the exact full-test panel, deployment prior, native sampler and saved physical scorer; preserve different run provenance.
5. Keep stage-matched claims separate from mature-reference rows: B_SIT update 24,000 checkpoint bytes are unavailable, and update-24,000 panel metrics are validation-only. No exact full-panel vanilla stage match exists in the recovered artifacts.
