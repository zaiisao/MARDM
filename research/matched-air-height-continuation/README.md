# Matched AIR-height continuation

This branch resumes the raw and EMA state, AdamW moments, scheduler, RNG state,
epoch, and data offset from the verified update-2,000 physics checkpoint. P0
keeps the original physical objective. P1 adds the frozen calibrated AIR pad
height NLL at its native precision. Both arms stop at update 2,100.

The project environment is `/disk4/anaconda3/envs/MARDM`. The HumanML3D
directory is `/disk4/jaehoon/HumanML3D`; its normalizer hashes match the
historical manifest. Both training arms ran in parallel on separate RTX A6000
GPUs. Prescribed and quality evaluations used the four visible RTX A6000 GPUs
as capacity became available.

Training outputs, checkpoints, and generated arrays stay under
`/disk2/janine/mardm_matched_air_height_continuation/`. The measured tables and
decision answers are in [results/REPORT.md](results/REPORT.md); checkpoint and
generated-array hashes are in [results/artifact_manifest.json](results/artifact_manifest.json).
Compact manifests, logs, per-motion metrics, posterior readouts, and paired
per-foot analyses are committed here.
