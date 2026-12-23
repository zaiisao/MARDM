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
