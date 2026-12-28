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

## Results

No runtime, memory, native-parity, gradient-connectivity or sampler-fidelity
values are reported yet. The checked-in JSON/CSV result files will be added as
stages complete. Results from synthetic models are not substituted for trained
checkpoint measurements.
