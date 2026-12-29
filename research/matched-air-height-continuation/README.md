# Matched AIR-height continuation

This branch resumes the raw and EMA state, AdamW moments, scheduler, RNG state,
epoch, and data offset from the verified update-2,000 physics checkpoint. P0
keeps the original physical objective. P1 adds the frozen calibrated AIR pad
height NLL at its native precision. Both arms stop at update 2,100.

The project environment is `/disk4/anaconda3/envs/MARDM`. The HumanML3D
directory is `/disk4/jaehoon/HumanML3D`; its normalizer hashes match the
historical manifest. GPU work is kept on one device sequentially to avoid
competing with existing jobs.

Training outputs, checkpoints, and generated arrays stay under
`/disk2/janine/mardm_matched_air_height_continuation/`. Compact manifests,
logs, per-motion metrics, and tables are committed here.
