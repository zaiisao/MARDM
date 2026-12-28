# Differentiable MAR feasibility — preflight

This branch is based on the current human-rewrite implementation. The probe is
adapted to the actual update-2000 generator, saved validation panel, frozen AE,
posterior contact model and deployment contact prior. It performs no optimizer
steps and writes no model checkpoints.

## Verified artifacts

| Artifact | SHA-256 / detail |
|---|---|
| B physics update-2000 checkpoint | `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` |
| A reconstruction-only update-2000 checkpoint | `edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787` |
| Checkpoint contents | raw and EMA model states, optimizer/scheduler, update position and Python/NumPy/Torch/CUDA RNG states |
| Saved panel | 256 rows, `[256,196,22,3]` generated and GT world coordinates; `[256,2,196]` contact states; `[256,12]` geometry; lengths 36–196; 44 motions have length 196 |
| Project environment | `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`, PyTorch 2.2.0, CUDA 12.1, four visible devices in the host execution context |

## GPU status at preflight

Measurements were run on GPU 2, an RTX A6000. GPUs 0 and 1 were occupied by
unrelated workers; GPU 3 was idle. No unrelated process was interrupted. The
host `nvidia-smi` reported GPU 2 idle before the final gradient and batch
scaling checks. The sandboxed shell did not expose CUDA to PyTorch, so GPU
commands ran in the approved host context. The project interpreter then
reported CUDA available and four visible devices.

## Probe choices

The generated-motion physical likelihood uses one common unit variance scale
(`posterior_variance = c_pidm = 1`) for all sampler configurations. The four
likelihood components are reported separately. The default contact source is a
posterior path sampled from the saved real validation motion's world-space
ankle/toe observations; `--contact-source prior` uses the frozen deployment
prior, and `saved` uses the panel's existing plan.

The final benchmark reports numerical parity, sampler fidelity, gradient
connectivity, runtime, memory and the training-objective baseline in
[`BENCHMARK.md`](BENCHMARK.md). The trained weights were only loaded for
inference and gradient measurement; no optimizer step, EMA update, training,
or checkpoint save occurred.
