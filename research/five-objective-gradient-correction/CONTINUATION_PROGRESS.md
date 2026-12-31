# Five-objective continuation — completed

All three corrected arms completed exactly 100 consecutive updates from the same verified update-2,000 checkpoint. Per-update source/batch/state/geometry/timestep and pre/post forward-RNG hashes match across arms; all selected-layer replacement radii match their native AdamW proposal, and there were zero fallback steps.

Fixed and preselected unseen 64-motion validation panels were evaluated at updates 0, 1, 5, 10, 25, 50 and 100. Baseline-defined error cohorts remain fixed across updates. Prescribed-contact generation reused all 16 plans and eight seeds (128 outputs per arm, 128 baseline outputs). The 256-motion raw quality panel was evaluated, and EMA quality was separately measured for A/C/D.

Final results and the empirical verdict are in `FIVE_OBJECTIVE_CONTINUATION_REPORT.md`. Compact per-source/per-foot validation rows, paired seed generation results, raw and EMA quality metrics, matched-stream hashes, gradient diagnostics, and panel manifests are in `results/continuation/`. Large checkpoints and generated arrays remain on the research server.

The earlier invalid additive pilot is excluded from every result and preserved separately on the server. The corrected experiment ended at global update 2100; no further training was run.
