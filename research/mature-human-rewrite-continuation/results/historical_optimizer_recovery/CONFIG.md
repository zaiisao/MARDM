# Historical optimizer recovery: matched 2k continuation

This campaign changes only the optimizer configuration in the existing human-rewrite research runner. Both arms start from the same mature reconstruction-only EMA at update 0; neither resumes the previous 2k continuation.

| Setting | Value |
|---|---:|
| Reconstruction-only arm A `c_pidm` | `0` |
| Physics arm B `c_pidm` | `0.0003890523122530724` |
| AdamW learning rate | `2e-5` (constant) |
| AdamW betas / weight decay | `(0.9, 0.99)` / `0` |
| Global gradient clipping | norm `1.0`, `error_if_nonfinite=True` |
| EMA decay | `0.999` |
| Warmup | none |
| Batch / seed / maximum updates | `64` / `3407` / `2000` |
| Checkpoint updates | `0, 100, 500, 1000, 1500, 2000` |

Initializer: `/disk1/jaehoon/MARDM/checkpoints/t2m/z0u_A_control/model/latest.tar`. The existing initialization routine is retained: transfer 160 matching non-CLIP tensors, omit the seven historical `contact_adapter` tensors, zero `DiffMLPs.net.physical_embed.weight`, then copy the initialized generator into EMA. Optimizer state is fresh.

All objective, model, data, contact and inference code remains unchanged. Per-update logs record matching data/index/timestep hashes plus preclip norm and clipping activation. SIGINT/SIGTERM saves the most recently completed update with raw, EMA, optimizer, scheduler and RNG state.

Server output root: `/disk2/janine/mardm_historical_optimizer_recovery_2k/` (large checkpoints and arrays stay there). New fixed-panel and four-way prior/posterior evaluations will be recorded here as compact JSON/CSV summaries after their checkpoints are available.
