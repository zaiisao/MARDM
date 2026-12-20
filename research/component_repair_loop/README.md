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
