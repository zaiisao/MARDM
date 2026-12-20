# PhysMARD component repair loop

This branch runs bounded, independent component repairs against frozen checkpoints. Promotion requires the criteria in `protocol.json`. The original generation configuration remains the integration baseline unless a candidate passes all relevant gates.

## Run

Use the MARDM environment and an available GPU. The controller records stage status in server storage and skips completed outputs on resume.

```sh
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=0
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
$P -u research/component_repair_loop/run_loop.py --resume --budget-hours 8
$P research/component_repair_loop/artifacts.py
$P research/component_repair_loop/synthesize.py
```

The default server root is `/disk3/jaehoon/component_repair_loop_20261220`. Set `REPAIR_STORE` to use another location. The controller reserves 30 minutes for reporting. Existing outputs should be retained for resumption. Run without `--resume` only in a fresh output location.

## Evidence

The frozen split manifest records source IDs, captions and lengths. The original 24-source panel is used for historical regression only. New development and confirmation panels are source-disjoint from training and historical panels. Confirmation panels are opened only when the development gate passes. UnderPressure uses subjects S1–S6 for fitting and S7 for screening. Its binary labels cannot validate seven-state contact semantics.

`REPORT.md` gives results and limitations. `DECISIONS.md`, `repair_ledger.json` and `component_registry.json` record decisions. `manifests/artifacts.json` identifies server artifacts and checkpoint provenance. Large tensors and rejected checkpoints stay on server storage. The optional contact reordering fix applies only when hard pseudo reordering is enabled.

## Additional evidence commands

The controller skips expensive follow-ups after a failed development gate. The following commands reproduce the historical regression and bounded diagnostics that informed the later repair choices. Run them after the corresponding candidate fits.

```sh
$P research/component_repair_loop/geometry.py extract --split historical
$P research/component_repair_loop/geometry.py historical
$P research/component_repair_loop/generator_regression.py historical
$P research/component_repair_loop/generator_regression.py development
$P research/component_repair_loop/generator_fit_diagnostic.py train
$P research/component_repair_loop/generator_fit_diagnostic.py development
$P research/component_repair_loop/ledger_details.py
$P research/component_repair_loop/update_register.py
$P research/component_repair_loop/plot.py
```

The recorded campaign stopped before the eight-hour ceiling after the justified candidates failed their gates. It retained the original integrated configuration and documented the missing independent labels and validated plan supervision. Further speculative objective or architecture searches were not performed.

## Continued component validation

The current goal remains active. See `continuation_state.json`, the appended
sections of `REPORT.md`, and `repair_ledger.json` for scoped decisions. The
continuation controller can resume status checks without duplicating jobs.

```sh
PYTHONPATH="$PWD" /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u \
  research/component_repair_loop/continue_loop.py --resume --run-cpu
```

GPU evaluations are explicit commands and require an idle device check.
The controller does not launch GPU work automatically. The event-local native
confirmation uses cached per-batch results when resumed. The additional
constructive laterality test remains pending until an idle GPU is available.
The binary loading readout is an optional scoped readout and does not change
the seven-state posterior or production generator.
