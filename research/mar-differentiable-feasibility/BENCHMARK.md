# Differentiable MAR generation feasibility

## Current status

The actual-checkpoint probe and the existing-runner training-baseline path are
implemented and statically checked. Numerical benchmarks have not started: at
the last availability check, all four A6000 devices were at 98–100% utilization
with active workers owned by another user. The work has not interrupted those
workers. No training, optimizer step, checkpoint write or sampler benchmark has
run. This report will be updated as measurements finish.

The primary artifact is the B physics update-2000 checkpoint, raw weights. The
A reconstruction-only raw checkpoint and B EMA weights are the secondary
verification targets. Their hashes and the validation panel details are in
[`PREFLIGHT.md`](PREFLIGHT.md).

## Measurement setup

`mar_probe.py` loads actual trained weights, the AE, the contact posterior and
deployment prior. It uses real 256-row validation panel text features and world
motions. Contact plans can be sampled once from posterior observations, sampled
from the deployment prior, or read from the existing panel. Small contact-plan
caches and generated tensor dumps are ignored by Git. The physical likelihood
uses a shared unit variance scale (`posterior_variance = c_pidm = 1`) for all
generated-motion sampler variants; component NLLs and unweighted physical
measurements are emitted separately.

The production MAR outer loop can be compared against the differentiable
unroll with replayed common inner noise. `--trim` evaluates the nested-mask
token-retention optimization. `--checkpoint-activations` enables PyTorch
activation checkpointing with deterministic replay of each inner noise stream.
All paths run in evaluation mode and do not update parameters.

## Commands

Run from the repository root in the existing MARDM environment. First establish
full-sampler parity with a small differentiable reference:

```sh
PYTHONPATH=. python research/mar-differentiable-feasibility/mar_probe.py \
  --device cuda:0 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt \
  --weights raw --outer 4 --inner 4 --batch 1 --contact-source posterior --native-parity
```

Then compare full and trimmed runs, with and without activation checkpointing.
The same output directory and seed reuse an identical cached posterior plan:

```sh
--outer 4 --inner 4 --batch 1 --contact-source posterior
--outer 4 --inner 4 --batch 1 --contact-source posterior --trim
--outer 4 --inner 4 --batch 1 --contact-source posterior --trim --checkpoint-activations
```

After parity passes, run the requested sampler matrix: 4×4 DDIM, 8×4 DDIM,
18×4 DDIM, 18×8 DDIM, 18×16 DDIM, 18×50 DDIM and 18×50 DDPM. Start at batch
1. Test batch 2, 4 and 8 only after observing memory headroom. Use the full
18×50 DDPM and DDIM rows as references for the 32-motion sampler-fidelity panel.
Run the actual training baseline with batch 64 using the existing training
runner, without stepping AdamW or updating EMA:

```sh
PYTHONPATH=. python research/mar-differentiable-feasibility/mar_probe.py \
  --device cuda:0 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt \
  --weights raw --training-baseline --batch 64 --c-pidm 0.0003890523122530724
```

## Initial measured results

All values below use the actual B physics update-2000 raw checkpoint, GPU 2
(RTX A6000), one real validation motion (panel row 161, 196 frames), a sampled
posterior contact path, and the shared unit likelihood scale. Each timing is a
single diagnostic run, not a repeated-run median.

| Configuration | Total time | Peak allocated / reserved | Token predictions | Diffusion calls |
|---|---:|---:|---:|---:|
| 4 MAR × 4 DDIM, trimmed + activation checkpointing | 0.559 s | 2,529 / 3,252 MiB | 49 | 196 |
| 18 MAR × 4 DDIM, trimmed + activation checkpointing | 2.560 s | 2,482 / 2,750 MiB | 49 | 196 |

For 4×4 DDIM, the trimmed path matched both the production outer loop and the
untrimmed differentiable reference under replayed common noise. Maximum latent
discrepancy was `3.34e-6`; maximum decoded RIC discrepancy was `7.94e-4`. The
absolute physical component differences were 0.0097 (height), 0.000084
(pitch), 1.1465 (velocity), and 0.0028 (penetration) at component values on the
order of 58–12,858. The residuals are floating point differences; the largest
relative component difference was below `9e-5`.

The full-generator gradient relative error between untrimmed and trimmed runs
was `1.27e-3` with cosine `0.9999992`. By group, the relative errors were
`1.39e-3` for the DiffMLP, `9.47e-4` for `physical_embed`, and `8.37e-4` for the
MAR transformer; cosines were at least `0.9999990`. Gradients were finite,
frozen AE/contact parameters had no gradients, and a final-round-only loss
reached the first retained outer prediction with nonzero gradient norm 0.604.
This is strong directional agreement, though the full-generator difference is
slightly above a strict `1e-3` threshold.

At 18×4 the generated motion had root horizontal speed 0.221 m/s, travel
2.151 m, root-relative joint speed 0.211 m/s, sticking support speed 0.508 m/s,
sliding support speed 0.685 m/s, airborne ankle/toe speed 0.355 m/s, and maximum
ground penetration 3.82 cm. These are one-motion measurements and are not a
sampler-quality conclusion.

The compact observations are in `results/runtime_memory.csv`; detailed per-run
JSONs are alongside it. This initial stage is complete. Repeated timing medians,
the remaining DDIM/DDPM matrix, batch scaling, the batch-64 training baseline,
secondary A/EMA verification, and the 32-motion fidelity panel remain pending.
