# Five-objective continuation — progress

The final matched run restarted all three arms from raw update-2,000 checkpoint P (`0158048…c0c1`, epoch 6, offset 5,440). Initial raw-model digests match. The selected subset is exactly `DiffMLPs.net.final_layer.linear.weight` and `.bias` (918,016 parameters).

Validation data are now frozen once from the canonical replicate-3 source manifest, then shared as a server-side input artifact. The fixed panel batch hash matches the prior replay (`0b0c195c…413be`). A disjoint 64-motion panel was preselected with seed 20261231 before continuation outcomes were inspected. Across all arms, source IDs, batch, sampled states, geometry, timesteps, forward RNG digests, both validation panels, and panel-file hash match.

Update 1 reproduces the preceding frozen replay. Arm A matches exactly; fixed-mask objective differences for C and D are 7.10e-5 and 1.32e-4. Selected AdamW radii agree within 1.3e-12. The numerical gate is 2e-4 and all three arms pass. Machine-readable provenance and checks are in `results/continuation/INITIALIZATION_AND_UPDATE1.json`.

The three arms are continuing through +100 on separate RTX A6000s. Milestone validation and the unseen panel are scheduled at the requested updates. Large checkpoints, common panel tensors and per-edge outputs remain on the research server under `/disk2/janine/mardm_five_objective_continuation/`.
