# Direct gradient-interference intervention: prior-work audit

## Checkpoint and objective

The diagnostic is pinned to the historical optimizer-recovery physics
checkpoint at
`/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`.
Its SHA-256 is
`0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`;
the saved position is update 2,000, epoch 6, offset 5,440. The model has
290,938,368 optimizer-state elements in its `exp_avg` tensors. The native
replay in `research/frozen-velocity-counterbalance/run_replay.py` remains the
source of the objective, data stream, optimizer, and decoder behavior.

## Prior work reviewed

| Work | What it measured | Equivalent to projecting the actual AdamW displacement against individual C2 blocks? |
|---|---|---|
| `REVERSAL_TRACE.md` | Motion 9581 at fixed t=12; local, within-source, cross-replica, and cross-source gradient attribution; disposable optimizer and interpolation traces | No. It identified where a direction changed but did not constrain the displacement. |
| `POPULATION_REVERSAL_TRACE.md` | Own-source versus other-source source-foot-family attribution on the four mixed batches | No. Target-level attribution only. |
| `FOUR_ARM_GRADIENT_REPLAY.md` | Native/balanced group aggregation and four-group PCGrad, followed by disposable AdamW and predicted-motion measurements | No. PCGrad projects four broad group gradients, not the actual displacement against each target. |
| `STRONGER_C2_REPORT.md` | C2 precision multipliers through disposable AdamW | No. This rescales the likelihood gradient. |
| Checkpoint interference trajectory | Repeated attribution at existing checkpoints | No. Retrospective measurement only. |
| `origin/research/temporal-denoiser-c2` | Three temporal adapter training arms from the historical checkpoint | No. It changes the model and trains; no per-target displacement constraints. |
| Matched AIR continuation | Adds calibrated AIR-height supervision during a short continuation | No. It changes the objective, not the displacement after AdamW. |
| `human-rewrite-gradient-conflict` | Gradient conflict measurements and training-path instrumentation | No equivalent hard half-space projection was found. |
| `movement-constrained-pidm` and historical PhysMARD reports | Contact conditioning, objective screens, generation and recovery diagnostics | No equivalent C2-constrained AdamW displacement was found. |

The proposed intervention is distinct: compute the saved-state AdamW proposal,
then find its closest displacement satisfying linearized individual-target
error constraints, and test the actual finite decoded motion. The existing
objective and optimizer state are unchanged.

## Resource estimate and resolution

One trainable-model gradient row is approximately 1.164 GB in float32. The
previous population replay had 5,868 AIR and 2,960 SLIDE blocks over three
training batches (and 752 AIR/SLIDE blocks in validation). Retaining one full
row for every block would require several terabytes per batch. Exact
individual-block projection over all parameters is therefore not a credible
first pass on the available host/GPU memory.

The current implementation will retain fixed contributions from parameters
outside its selected projection subset in every constraint. The diagnostic
will label the subset and grouping explicitly and will not describe it as a
full-generator projection. Grouping will be at most source × foot × state
family × pre-update speed-error category; individual block errors remain the
finite-motion endpoints. This can leave conflicts inside a group and is a
limitation of the intervention, not a change to C2.

At the time of the first resource check, the project environment saw four
RTX A6000 GPUs, with 15.8–32.5 GiB allocated on each. Process inspection
showed existing temporal-denoiser C2 replay jobs on all four GPUs, so this
work did not start a competing GPU process or interrupt those jobs. The
checkpoint audit, projection helper, and numerical solver checks can proceed
without claiming GPU availability for the model replay.

## Projection formulation

For selected coordinates `S`, the untouched proposal on all other
coordinates is included as a fixed scalar contribution per constraint. With
normalized rows `G_S` and `c_i = g_i dot d_outside`, the projected selected
displacement solves `min 0.5 ||u-d0_S||²` subject to
`G_S u + c <= 0`. The helper uses the nonnegative dual and checks primal
violation, dual feasibility, complementarity, and stationarity. A reduced
projection failure will be reported as such; it will not be called full-space
infeasibility.

The replay mode in `research/frozen-velocity-counterbalance/run_replay.py`
initially used `DiffMLPs.net.res_blocks.14`, `.15`, and `final_layer` as its
projected subset. After a 20-minute grouped-gradient pilot accumulated about
68 GiB in one process while shared host availability fell below 50 GiB, that
subset was narrowed to `DiffMLPs.net.final_layer` only. This is the measured
resource-driven reduction. It calculates each grouped target's full gradient
projection onto the ordinary proposal and its selected coordinates; their
difference supplies the fixed outside-subset contribution. The
`constrained_full` arm projects the ordinary proposal in that subset.
`constrained_C2_increment` projects only `d_full - d_base` in that subset,
then adds the unchanged base AdamW displacement. The mode also writes the
ordinary and magnitude-matched controls, per-block finite-motion outcomes,
solver residuals, and a temporary displacement bundle for independent
validation replay. The bundle is not a model checkpoint.

The dual solver passed a one-row analytic projection with a nonzero fixed
outside contribution (solution `[-0.5, 3.0]`) and a three-row example against
SciPy's direct primal SLSQP solution (maximum coordinate discrepancy
`1.24e-11`; maximum primal residual `1.24e-11`; stationarity residual
`5.55e-17`). This verifies solver algebra only; native gradients, AdamW
projection, and finite predictions remain to be measured.

The first stacked model pilot revealed that restoring parameter values after a
disposable AdamW step does not reset PyTorch autograd version counters. The
replay now drops the old graph and rebuilds the same seeded forward before
group-gradient extraction; it records the maximum decoded-motion difference
between the two forwards. The first retry without releasing the old graph
reached CUDA OOM when the second forward was allocated. The corrected process
has remained within available device memory so far; the pre-existing jobs
remain active.

The larger first subset had a high host-memory cost from retaining one
double-precision selected-coordinate row per grouped target. One training
batch has roughly 400 source/foot/family/error-category groups; the two-block
plus output subset requires on the order of 100 GiB for those rows. The
final-layer-only subset is roughly 7.3 million parameters, reducing row
storage to about 23 GiB for 400 constraints. Rows and fixed outside-subset
contributions are normalized together before the dual solve. This remains a
reduced-subspace, grouped-target diagnostic.
