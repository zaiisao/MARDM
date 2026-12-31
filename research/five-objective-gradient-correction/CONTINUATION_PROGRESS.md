# Five-objective continuation — progress

The first continuation pilot is excluded. It passed the frozen update-1 objective check, but inspection found that its C/D path added the correction to the selected layer after AdamW rather than replacing that layer from its pre-update value. Its C/D updates and motion results are invalid. Those files were moved to the server-side `pilot_invalid_additive_selected_update/` directory and will not enter the final analysis.

The runner now implements the specified replacement `S_before + R * direction` and raises if the applied selected-layer displacement norm differs from the native AdamW norm by more than 2e-6 relative. The update-1 gate also checks applied displacement against the published frozen replay.

The canonical fixed validation panel and disjoint preselected panel remain unchanged. Their input tensors and contact draws are shared across all arms; the fixed panel hash matches the prior replicate-3 artifact (`0b0c195c…413be`). A single checkpoint-derived baseline edge map is being used for cohort assignment so cross-GPU threshold-rounding cannot change category membership across arms.

The final three arms are restarting from the original update-2,000 checkpoint. Results are pending; no pilot metric will be presented as final evidence.
