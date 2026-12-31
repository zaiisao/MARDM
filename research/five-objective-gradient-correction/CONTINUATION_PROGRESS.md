# Five-objective continuation — progress

The runner and a one-time common-panel preparation mode are committed on `research/five-objective-continuation`. GPU preflight found four RTX A6000s; three arm jobs were run on GPUs 0–2 and GPU 3 was used only to prepare the shared validation inputs.

Update 1 reproduced the frozen replicate-0 replay: Arm A matched exactly; Arm C and D fixed-mask objective values differed by at most 7.10e-5 and 1.32e-4, respectively. Selected AdamW displacement norms agree within 1.3e-12, and checked motion metrics differ by at most 6.8e-5.

A pilot reached saved +25 checkpoints, but its three validation index lists differed because the dataset list length varied during independent construction. Those pilot validation results are excluded. The final run will restart all three arms from the untouched update-2,000 checkpoint and load one shared panel artifact. Its primary panel hash matches the prior frozen replicate-3 manifest (`0b0c195c…413be`); the disjoint 64-source panel was preselected with seed 20261231. This makes every arm and milestone use identical validation inputs.

Final training, validation, unseen-panel and generation results are pending. Server-side checkpoints and arrays are under `/disk2/janine/mardm_five_objective_continuation/`.
