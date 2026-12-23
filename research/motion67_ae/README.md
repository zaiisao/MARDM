# Matched motion67 autoencoder comparison

The native, CAWD (λ=0.10), and motion67 runs use fresh identical AE
initialization and a common 10,000-update crop stream. The original run
was launched in the separate `research/motion67-ae` worktree at base
`3a925722dd2e4a8a249fcea9d15e35d0a075f692`. This branch reuses its checkpoints
for read-only evaluation. The source stream draws all motion indices before
crop starts; it is matched across arms, but is not the interleaved historical
CAWD stream. No diffusion training or production integration is included.

Server archive: `/disk2/janine/sogang_motion67_ae_20261224/matched_archive`.
The archive manifests record hashes. The historical panels are copied to the
parent directory as `native_panel.npz` and `extra_panel.npz`. Set
`MOTION67_RUN_DIR` to override the archive location. The original training
script requires a fresh output directory through this variable.

Run with the MARDM environment and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`:

```sh
python research/motion67_ae/selftest.py
python research/motion67_ae/evaluate.py --out research/motion67_ae/results
python research/motion67_ae/movement.py --steps 1000 2000 5000 10000 --out research/motion67_ae/results
python research/motion67_ae/decoder_probe.py --arm motion67 --out /tmp/motion67_probe.json
```

Evaluation files are created exclusively. `panel.py` defines reference windows
(11 frames, 3 cm height, 2 cm horizontal radius), units, and the scorer.
Scores are averaged per clip, then by source after removing leading M.
Training-source overlaps are excluded from summaries. Bootstrap intervals
resample paired source clusters; one training seed does not measure training
variance. The decoder probe holds weights fixed and optimizes only latents.

## Native normalization correction

The first native run used the provided HumanML3D normalization. To meet the
training-only requirement, a second native control was started with moments
fitted on train.txt only, retaining the feature-group standard deviations in
utils/cal_mean_std.py. Its crop stream and initialization match the other two
arms. The original native run remains archived as a historical reference.
The final summary uses the training-only native control; the earlier
summary_early.json and summary_5000.json use the provided normalization.

Native train-only checkpoints: `/disk2/janine/sogang_motion67_ae_20261224/native_trainonly/run/native`.
Training-only statistics and split provenance are in the adjacent
`native_trainonly` directory. To reproduce, set `PYTHONPATH=.`,
`MOTION67_RUN_DIR` to a fresh directory and `MOTION67_NATIVE_STATS` to
the output of `native_stats.py` when running the native arm.

## Decoder probe correction

The earlier decoder probe files named `*_fp64.json`, `decoder_native.json`,
`decoder_cawd.json` and `*step02000.json` contain incorrect motion IDs
because a line-search variable shadowed the ID. Preserve them as historical
outputs. Use the `*_v2.json` probes and `decoder_summary_v2.json` for the
paired results. The corrected probe was rerun without changing model weights.
The final report uses only the corrected IDs.
