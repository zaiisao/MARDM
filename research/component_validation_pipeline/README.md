# Component validation pipeline

Frozen-checkpoint diagnostics for PhysMARD. No optimizer, training, model changes or guidance are used. The common panels are selected by source ID and caption strata before measurement. Geometry and contact posterior samples, prior samples, and manual templates are saved with the source manifest on server storage.

## Reproduction

Use the MARDM environment from the repository root and set `PYTHONPATH="$PWD"`. Select an available GPU through `CUDA_VISIBLE_DEVICES`. The default artifact directory is `/disk3/jaehoon/component_validation_pipeline_20261219`. Set `CV_STORE` to relocate it. The pipeline resumes completed stages and individual generation batches. The full generation grid and adaptive confirmation are expensive. The entry point invokes followups automatically after generation.

```sh
CUDA_VISIBLE_DEVICES=2 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u research/component_validation_pipeline/run_pipeline.py --resume --budget-hours 8
```

The generation uses native 18-pass MAR and 50-step DDPM. P0 and J3 share corrected P3 geometry and paths to isolate generator changes. The released reference has no contact input. Counterfactual plans are heuristic templates unless explicitly synthetic. Fixed supplied plans, geometric proxy labels and re-inferred P3 paths are kept distinct. The HumanML panel lacks independent contact annotations. A separate UnderPressure held-out binary loading screen uses approximate landmark transfer and does not validate seven-state labels.

## Artifacts

Manifests pin checkpoint SHA-256, source IDs, captions, splits and definitions. Raw arrays and motions remain under the server artifact directory. Compact results and figures are in this directory. See `REPORT.md` and `DECISIONS.md` for interpretation and limitations. The initial and refined synthetic fixtures are both retained to expose the effect of incorrect flat-pitch construction.

The training-estimator diagnostic enables training-mode dropout with frozen parameters and matched random draws. The main teacher-forced and generation diagnostics use evaluation mode.

The extended diagnostics test geometry identifiability, prior coherence, sensor transfer, and matched context/reverse/plan interventions. Their source-level summaries and limitations are in REPORT.md. UnderPressure is an InterDigital product. Cite [Mourot et al. (2022)](https://doi.org/10.1111/cgf.14635) and observe its source license. The sensor stage requires the existing official preprocessed dataset and historical window manifest under /disk4.
