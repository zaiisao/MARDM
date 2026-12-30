# Preliminary held-out motion check

The three pre-fix disposable displacement bundles were applied to the fixed validation replay. Each replay used the same validation sources, masks, timesteps, noise, contact states, and evaluator inputs; validation gradients were not used to construct these updates.

The CSV reports source-balanced speed-error changes by AIR/SLIDE and frozen pre-update speed-error category. Negative changes mean lower absolute speed error. Sources are the aggregation unit; this preliminary file does not yet include source-cluster bootstrap intervals.

Early pattern: constrained-full updates reduce the mean worsening of overpredicted AIR speed relative to the ordinary update in each of the three held-out replays, while also reducing the amount of improvement on underpredicted AIR. SLIDE changes are small and not consistent across replays. This is a trade-off, not evidence of an unconditional win.

The old runs completed their disposable projections and saved displacement bundles, but hit a final summary logger bug before writing constraint/KKT tables. That bug is fixed and pushed in `64b8b12`; corrected training replays are running. This preliminary motion check therefore does not replace the missing solver feasibility checks or corrected full reports.
