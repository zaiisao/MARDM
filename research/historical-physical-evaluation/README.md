# Historical PhysMARD physical evaluation restoration

This branch restores the fixed 256-entry HumanML3D validation panel and its historical physical evaluator for a matched five-way comparison. No training or architecture changes are part of this evaluation.

## Reproduction

Run from the repository root with the MARDM Python environment. `generate_historical_panel.py` produces the missing AE reconstruction, released-model, and current J3 arrays. The current J3 generation draws geometry from the trained checkpoint's text-conditioned geometry population and draws contact paths from its text-conditioned contact prior. Existing 48k EMA and ground-truth arrays are reused after panel alignment checks.

`evaluate_generated_physics.py` is the restored B6 and historical geometry evaluator. `evaluate_panel.py` runs the expanded B6/contact/episode suite and the separate geometry-derived metrics, plus standard text-motion quality metrics. `render_blinded.py` renders only the cases fixed in `results/video_selection_preregistered.json`; `ANSWER_KEY.json` is separate from the anonymous clips.

Numerical results and manifests are tracked in `results/`. Generated motion arrays and rendered videos are stored outside Git; see `results/generation_manifest.json` and the rendered clip manifest for paths.
