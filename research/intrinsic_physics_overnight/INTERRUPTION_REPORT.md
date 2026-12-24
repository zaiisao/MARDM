# Intrinsic physics overnight: interruption record

At the user's request, all active workers launched for this experiment were stopped with `SIGINT`. No other GPU worker was signaled. A final process check found no `research/intrinsic_physics_overnight/run.py` process and no remaining compute process in `nvidia-smi`. The separate retrospective Motion67 AE audit was not interrupted or modified.

## Preserved state

| Arm | Last training-log step | Latest full checkpoint | State in checkpoint |
|---|---:|---:|---|
| Reconstruction-only control | 2,027 | 2,000 | raw generator, EMA, AdamW, scheduler and data cursor |
| c_PIDM=0.0001 | 240 | 100 | raw generator, EMA, AdamW, scheduler and data cursor; deterministic failure snapshot at update 241 |
| c_PIDM=0.001 | 1,070 | 1,000 | raw generator, EMA, AdamW, scheduler and data cursor |
| c_PIDM=0.01 | 1,072 | 1,000 | raw generator, EMA, AdamW, scheduler and data cursor |

All `training.jsonl`, milestone checkpoints, saved metrics, gradient audits and generated motion arrays remain on the research server at `/disk2/janine/sogang_intrinsic_physics_overnight_20261224/runs_v4/`. The update-2,000 control checkpoint and both update-1,000 physics checkpoints were written before interruption and include optimizer and EMA state. The log tails after those milestones are preserved, but steps after each latest checkpoint do not have a matching optimizer/EMA checkpoint. Saving a new exact interruption checkpoint would have required a signal handler or executing code inside the running training process; that was not available, so the workers were interrupted cleanly at the Python process level and the preceding complete checkpoint remains the resumable state.

The c=0.0001 worker had already failed at update 241 during the intrinsic decoder backward; its deterministic replay and failure tensors are documented in `REPORT.md` and `results/update250/failure_analysis.json`.

## Resumption

If training is deliberately resumed later, use only the latest complete checkpoint in the table, not a log-tail update number. This report does not request or initiate a resume. No representation, training code, or production pipeline was changed for interruption.
