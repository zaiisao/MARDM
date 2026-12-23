# Sweep stopped at user request

The two active workers (control and c=0.0001) and publication watcher were
terminated gracefully with SIGTERM. No other jobs were stopped. No further
training was scheduled. The original checkpoint files, optimizer and EMA states,
logs, evaluation arrays and videos remain on server storage; nothing was deleted.
See inventory.json for checkpoint paths, hashes and final log records. Updates
after the last saved checkpoint existed only in memory; no new checkpoint was
written at interruption. The complete available training logs are archived here.

| Arm | Last completed update | Saved checkpoints | Outcome |
|---|---:|---|---|
| Control | 1976 | 100, 500, 1000 | User stop |
| 0.0001 | 1968 | 100, 500, 1000 | User stop |
| 0.001 | 758 | 100, 500 | Nonfinite ankle/toe at 759 |
| 0.01 | 1042 | 100, 500, 1000 | Nonfinite ankle/toe at 1043 |

The two failures reproduced from saved checkpoints with matching loss traces.
The error detects nonfinite decoded coordinates; it does not establish the
upstream cause. See the failure JSON files and prior results/REPORT.md.

At update 1000, c=0.01 reduced sticking speed by 46.1% but root travel by
43.2%, joint speed by 32.9% and swing by 26.4% versus control. Mean gradient
cosine was +0.065. The c=0.0001 arm had +0.3% sticking speed and +0.2%
root travel. The matched generation panel is eight prompts with one seed;
these observations cannot establish a causal role of gradient conflict.
The requested 5000-update comparison is incomplete.
