# PhysMARD direct-only consolidation

## Status

The isolated branch starts at `1ec24606a8c73ee26668e3579d4abd62dc4bea07`.
The selected candidate is `physics_ready_direct_armc`, combining the pinned
step-10,000 EMA with the separately trained step-2,000 direct projection and
frozen Arm C. It is an implementation candidate, not a physics-trained result.
No training, resume, optimizer step, calibration or architecture comparison
was launched.

The requested full final regression rerun was blocked by automatic approval
review because a historical verification script contains a disposable
optimizer step. That script was not run. The earlier unchanged regression
suites passed 176 and 25 tests before the final profile integration. The
historical 17 and 4 mutation probes passed after the direct-path port. The
new 12 tests and 10 targeted mutations passed on the final direct paths.
Full final-suite verification remains outstanding. Accordingly the final
branch is **not certified physics-ready**.

## Production changes

- `models/MARDM.py` and `models/contact_conditioning.py` retain geometry
  attention and bypass MAR state attention in the explicit direct-only mode.
  The 56 values are ordered by foot, frame within token, then state. Masked
  token selection and CFG duplication preserve that order.
- `models/DiffMLPs.py` accepts the optional direct feature tensor in native
  loss, continuous NELBO, every DDIM model call, and sampling. CFG retains the
  same contact features in both branches. Legacy calls without the tensor keep
  their previous behavior.
- `models/PhysMARD.py` passes the valid-token direct features to the actual
  differentiable proxy. The public four-value probe return is unchanged.
  Canonical variance schedules, geometry gradient options, penetration,
  sequence reductions and valid-frame masks remain in place.
- `models/foot_contact/frozen_armc.py` and `region_prior.py` load the
  side-specific fixed geometry and normalized seven-state factorized prior.
  The teacher uses observation likelihoods and exact FFBS. The deployment
  prior uses zero observation emissions. Neither uses UnderPressure supervision.
- `physmard_direct_profile.py` verifies hashes, schema, shape and dtype.
  The only missing generator keys permitted at initialization are the exact
  CLIP key set. The direct weight is loaded into its sole intended parameter.
  The strict weights-only bundle loader binds the published bundle and profile
  hashes. No optimizer state is loaded.
- `train_physmard.py` has an explicit opt-in frozen-Arm-C J1 profile. Its
  prospective objective is native MSE plus the canonical sequence-summed
  height, pitch and velocity NLL at unit coefficient. The narrow trainable set
  is documented in `generator_trainable_names`. This future objective has no
  new scale calibration or training validation. Legacy CLI behavior remains
  available. `physmard_contract.py` forwards direct features in its VLB and
  sampler adapters.

## Checkpoint provenance

The five source files were locally SHA256 checked against their published
hashes and strictly loaded with the documented CLIP exception. The combined
weights-only bundle includes generator, AE, teacher and deployment states,
with no optimizer. It was independently strict-loaded on CPU.

See [weights manifest](verification/direct_consolidation/weights_manifest.json)
for exact paths, hashes and dependencies. The bundle is
`/disk1/jaehoon/physmard_physics_ready_direct_20261221/weights_only.pt`,
SHA256 `763315bc1d212c687154aafd321613b9e16cf697b6993a5adce752b4168c50e2`.
Normalization, anatomical JSON, CLIP and semantic evaluator hashes are in
[the dependency manifest](configs/physics_ready_direct_dependencies.json).
The evaluator is used for semantic scoring only.

## Reproduced archived D

The original 48-source panel, saved plans, batch size 4, seed 81000 plus batch
offset, CFG 1, 18 MAR iterations and 50 DDPM steps were used on RTX A6000
`cuda:0`. The preregistered limits were maximum absolute error 0.0001 m and
RMS 0.00001 m. All 48 matched archived world arrays exactly, with maximum
absolute and RMS error **0 m**. An initial run with trainable parameters
enabled missed the tolerance by up to 0.000506 m. Freezing inference parameters
matched the historical execution policy and yielded exact parity. No tolerance
was relaxed.

| Metric | Reproduced mean | Sources |
|---|---:|---:|
| Event F1, 100 ms | 0.17673 | 47 |
| Event error, s | 0.40906 | 47 |
| Timing response | 0.15763 | 38 |
| Laterality response | 0.11040 | 37 |
| Slide response, cm/s | 30.85598 | 46 |
| Fixed-plan sticking speed, cm/s | 38.09103 | 46 |
| Episode drift, cm | 17.85517 | 46 |
| Penetration, cm | 0.40488 | 48 |
| Root travel, m | 1.88597 | 48 |
| Swing speed, m/s | 1.05274 | 38 |
| Text cosine | 0.44473 | 48 |

All comparable correct-plan metrics and the three response means match the
archived values. Missing values are excluded per metric. These are inferred
plan and geometric-proxy metrics. They do not establish independently
annotated seven-state accuracy. Per-source results and source hashes are in
[checkpoint_parity.json](verification/direct_consolidation/checkpoint_parity.json)
and [reproduction_summary.json](verification/direct_consolidation/reproduction_summary.json).

The same panel gives recorded and AE sticking speeds of 2.634 and 15.295 cm/s
respectively, with root travel 1.888 and 1.927 m. The recorded world reference
matches the archived reference to 0.00000024 m. These values are specific to
this panel and its fixed plans.

## Physical observations

Mean sequence-summed NLL over 48 sources is shown below. The optional
penetration factor is disabled in the profile. Its separate diagnostic uses
the canonical timestep scaling; non-proxy stages use t=0.

| Stage | Height | Pitch | Velocity | Optional penetration |
|---|---:|---:|---:|---:|
| Recorded | -52.40 | -88.60 | -231.72 | 1.15 |
| AE | 535.22 | 53.63 | 9433.23 | 9.56 |
| Proxy t=0 | 559.80 | 47.98 | 9789.78 | 9.97 |
| Proxy t=12 | 521.79 | 40.16 | 11413.05 | 13.13 |
| Proxy t=25 | 422.84 | 44.77 | 13428.63 | 12.67 |
| Proxy t=49 | 312.32 | 9.52 | 11298.66 | 284.31 |
| Generated | 542.60 | 119.62 | 24167.12 | 12.60 |

[Residual results](verification/direct_consolidation/physical_residuals.json)
include per-state height and pitch, per-regime velocity axes and Rayleigh
speed references, target scales, standardized moments, quantiles, coverage,
NLL and per-source sequence sums. [Coverage plot](verification/direct_consolidation/residual_coverage.png)
shows descriptive pooled intervals. The virtual likelihood defines a
constraint tolerance, not a required generated marginal distribution.
For example, sticking-x central 95% coverage is 96.9% recorded, 83.5% AE,
35.2% at proxy t=25 and 50.1% generated. Frames are correlated, and these
coverage figures are descriptive. The fixed-plan state assignment itself is
model inferred. No new probability calibration is claimed.

## Gradient and isolation checks

On one recorded source at t=25, the MAR state-swap maximum difference was
zero, MAR geometry RMS change was 0.00001045 and denoiser state RMS change
was 0.01793. Swapping only direct input features with targets, noise, text and
geometry fixed changed decoded motion by 0.03078 RMS in normalized feature
space. Height, pitch and velocity each had finite nonzero gradients to the
direct projection, denoiser output and MAR attention. The AE and Arm C were
frozen. [Gradient evidence](verification/direct_consolidation/checkpoint_gradients.json)
contains individual norms. A change in the physical target alone is not
conditioning evidence.

## Provenance and preserved work

[Branch inventory](verification/direct_consolidation/branches.json) pins 19
post-consolidation branches. The compressed commit ledger lists exact files,
parents and branch-scoped dispositions. Full local logs and diffs against
both the canonical base and each merge base are stored under
`/disk1/jaehoon/physmard_physics_ready_direct_20261221/history`;
[artifact hashes](verification/direct_consolidation/history_artifacts.json)
bind every file. Branch-level dispositions apply to the scoped experiment,
not wholesale acceptance of each ancestor. The build script reproduces the
inventory from local Git objects. No research branch was merged or deleted.

The original issue register, component-repair updates and audit addendum are
retained. TE-04 remains contact reassignment; TE-06 remains branch drift.
TE-08 has a scoped code correction. Scientific issues remain open. Existing
canonical physical modes, CAWD adapters, hard-reorder handling, masking,
continuous VLB weighting and legacy conditioning remain available. Historical
event readouts, supervised binary lifts, alternative likelihoods, velocity
gating and suppressed-motion continuations were not promoted.

## Verification and limitations

- Initial frozen tests 176/176 and 25/25 passed. [Initial log](verification/direct_consolidation/regression_initial.log).
- Historical mutation probes 17/17 and 4/4 killed after port.
  [Results](verification/direct_consolidation/historical_mutations.json).
- Direct production-path tests 12/12 passed, including exact repeated mask
  selection, mixed t=0 and t=3, multi-step proxy, CFG and edit/generate.
  [Test log](verification/direct_consolidation/direct_tests.log).
- Direct mutations 10/10 killed for native, VLB, both proxy calls, generation,
  phase, side, detach, MAR residual and mask.
  [Results](verification/direct_consolidation/direct_mutations.json).
- Final full-suite rerun was blocked by automatic review of the optimizer-step
  risk described above. The initial full run precedes the last changes.
  No optimizer smoke was executed as part of this consolidation.
- Only the selected archived inference and a bounded gradient fixture were
  reproduced. No evidence establishes physical-training benefit, adequate
  convergence, or superiority over the dual pathway. The historical dual
  pathway remains better on several reported metrics.

## Future launch command

This command is documented for a separately authorized future run. It was
**not executed**. The reference unit-weight physical objective has not been
scale-calibrated or validated through training.

```bash
PYTHONPATH="$PWD" /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u \
  train_physmard.py --profile physics_ready_direct_armc --arm J1 \
  --dataset-dir /disk4/jaehoon --output /disk3/jaehoon/physmard_direct_j1_future \
  --device cuda:0 --updates 1000 --diffusion-objective native
```

The original [consolidation report](verification/direct_consolidation/BASE_CONSOLIDATION_REPORT.md) is preserved verbatim.

## Final readiness verification

See [PHYSICS_READINESS_REPORT.md](PHYSICS_READINESS_REPORT.md) for the final non-training regression results, restored calibration, remaining runner blocker and scientific limitations. Earlier sections describe the state at the preceding consolidation commit.
