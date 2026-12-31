# Historical checkpoint inventory and evaluation plan

Inventory started 2027-01-01 KST. No checkpoint is being retrained. GPU 0 is occupied by corrected geometric-loss training; at discovery, GPUs 1–3 were idle. Evaluation will use the existing distributed 4,648-entry test evaluator, and physical metrics will be calculated on CPU from saved motion tensors.

## Current target

| Model | Checkpoint/update | Exposure and initialization | Weights / architecture | Availability and evaluation |
|---|---|---|---|---|
| MARDM with three geometric losses | EMA snapshot at 24,895; SHA-256 `3fc7cd913dbaeaa61212220ef5fd2d2f9675ec38d0efd04edd5b6e10a41a6cd2` | Training from scratch, seed 3407; 24,895 updates | MARDM-SiT-XL; corrected linear-transport clean endpoint; EMA | Complete 4,648-entry evaluation already in `../full_test_physical/update_24895/`; run time 1,042.9 s on 3 GPUs. This is the reference row for the comparison. |

## Vanilla MARDM-SiT (primary baseline)

| Candidate | Training checkpoint | Exposure and initialization | Weights / architecture | Current evidence |
|---|---|---|---|---|
| B_SIT stage-nearest evaluation | Update 24,000 checkpoint SHA-256 `d1ffdb1519a1b98656da94198b9926782d479f3838685264e0cf9c2a2093ba16` is named in a saved generation manifest, but the checkpoint file is no longer present. The original run currently retains only update 191,500 (`latest.tar` / `update191500.tar`), SHA-256 `aeca286c18008372714768935d2bf7e3c32a6830bc10bb47b05cbfa56ae983bc`. | B_SIT trained from scratch, seed 3407, batch 64, 191,500 updates; shared initial-state SHA-256 `19f83253fac49f3aa643c9572d239760d743a1cbc58ef8d5571f18ad0b7f4d44`. Config lists 383 updates/epoch, LR 2e-4, AdamW betas 0.9/0.99, weight decay 1e-5, warmup 2,000, EMA 0.9999. | MARDM-SiT-XL, linear-interpolant velocity; raw and EMA states are present in the final checkpoint. | The exact update-24,000 checkpoint cannot be reevaluated on the test set. Existing update-24,000 metrics are from a 256-item HumanML3D validation panel (`dev_panel_256`, panel SHA `0b4c4b...12d0`), native sampler, raw weights. They are not full-test results. The final update-191,500 checkpoint is available and is the nearest retained checkpoint; it is 166,605 updates beyond the target stage. |

The 24,000 panel and final B_SIT checkpoint are documented in the original `repro_workspace` manifests. The baseline used the same nominal MARDM-SiT-XL, batch, seed, learning rate, optimizer and EMA configuration as the corrected experiment. Its archived training loader used manual saved epoch permutation/cursor indexing (the config notes different worker/RNG mechanics), so the training stream is not asserted to be bit-identical. The corrected run’s clean-endpoint fix does not change the B_SIT model architecture or inference sampler.

## PhysMARD checkpoints identified

| Family | Available checkpoint | Exposure distinction | Compatibility status |
|---|---|---|---|
| Historical physical-likelihood training | `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, expected SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`; update 2,000 | Continuation/training position is 2,000 from its recorded shared initial state; this is not the later 12k-pretrained human-rewrite run. | Contact-conditioned architecture. Requires its native contact-plan/deployment-prior path; the text-only B_SIT evaluator cannot be reused without validating the conditioning adapter. |
| Mature human-rewrite physical likelihood | `/disk2/janine/mardm_mature_human_rewrite_20261225/physics_c_0.0003890523122530724/step_2000.pt`; manifest SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8` | 2,000 continuation updates initialized from a reconstruction checkpoint at update 12,000: about 14,000 cumulative optimizer-update exposure, not a 2k-from-scratch model. | Direct contact-conditioned continuation; native contact prior / conditioning path required. |
| AIR-height matched continuation | P0/P1 checkpoints at updates 2,025, 2,050 and 2,100 under `/disk2/janine/mardm_matched_air_height_continuation/` | 25/50/100 continuation updates from the historical physical update-2,000 checkpoint; 2,025/2,050/2,100 cumulative global update position. | Same contact-conditioned family; P0 is historical-objective continuation, P1 adds calibrated AIR-height. |
| Five-objective continuation | A/C/D checkpoints at updates 2,001, 2,005, 2,010, 2,025, 2,050 and 2,100 under `/disk2/janine/mardm_five_objective_continuation/` | 1/5/10/25/50/100 updates continued from the same historical physical update-2,000 checkpoint. These are not independent 1–100-update-from-scratch models. | Contact-conditioned family; A/C/D use different selected-layer update rules, so they are not interchangeable with the three geometric-loss objective. |

For these PhysMARD runs, EMA availability, exact state-dict compatibility, contact prior identity, and permitted/native test-set inference will be checked against their own manifests before any generation. If a public test-set score would require a new or mismatched contact-plan source, that limitation will be reported rather than hidden by comparing incompatible metrics. No old 256-prompt contact-conditioned result will be relabeled as a 4,648-entry test result.

## Evaluation order

1. Evaluate available B_SIT update 191,500 using EMA (raw state only if EMA fails a documented compatibility check), with the same 4,648 test entries, deterministic per-index crop/caption seeds, normalization, 18 MAR iterations, CFG 4.5, temperature 1, and its native SiT transport sampler.
2. Reuse compatible full-test generated motions/embeddings if their manifest, checkpoint digest, test index/caption/crop protocol and sampler match exactly; otherwise generate once and save tensors.
3. Score physical metrics on CPU with the exact current `evaluate_physical_panel.summarize_motion` definitions. Preserve geometric contact proxies as proxies.
4. Inventory other original MARDM and PhysMARD artifacts for exact test-protocol reuse and native inference compatibility. Evaluate the most relevant compatible checkpoints next, reporting each as it completes.
5. Keep training-stage comparisons separate from mature-reference rows. In particular, update 191,500 is not a stage-matched estimate for update 24,895; update-24,000 B_SIT panel metrics are validation-only and checkpoint weights are unavailable.
