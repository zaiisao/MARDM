> **Historical configurations:** the upstream-aligned restoration is documented in [UPSTREAM_RESTORATION_AUDIT.md](UPSTREAM_RESTORATION_AUDIT.md). These earlier configurations and coefficients are retained as experiment evidence, not defaults for new training.

# Canonical configurations

## Reference

The inherited reference is native 67D RIC, direct-xstart DDPM, continuous VLB,
constant physical variance, detached measurement geometry, no penetration and
ordinary masking. Corrected P0/J3 use aligned-local contact conditioning.
The P3 conditioner supplies jointly sampled geometry and temporal contact paths.

```sh
export CUDA_VISIBLE_DEVICES=2
PY=/home/sogang/mnt/db_1/anaconda3/envs/qwen/bin/python
ROOT=/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217
BASE=/disk3/jaehoon/physmard_scheme2_20261204/generator_pilot_20261204/runs/t2m/S2-B/model/it003000.tar
AE=/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar
"$PY" -m scripts.checkpoint_smoke --out /tmp/physmard-smoke.json
PYTHON="$PY" sh scripts/run_regressions.sh
"$PY" scripts/run_mutation_checks.py
```

The Python environment needs PyTorch, NumPy, SciPy, pytest, CLIP, torchvision,
timm, torchdiffeq and matplotlib. CLIP weights must be available locally.
The smoke script loads actual checkpoints, generates one 64-frame sequence
using motion-derived posterior contact states and takes one disposable J3
optimizer step. It writes no model checkpoint. Select an idle GPU before running.

The following is a training command template. It was not launched during
consolidation. Choose a new output directory and a GPU with sufficient memory.

```sh
"$PY" train_physmard.py --arm J3 --dataset-dir /disk4/jaehoon \
  --base-checkpoint "$BASE" --p0-checkpoint "$ROOT/P0_final_5000/checkpoint_005000.pt" \
  --p3-checkpoint "$ROOT/P3/posterior_update_64.pt" \
  --p3-config "$ROOT/P3/p3_corrected_config.json" --ae-checkpoint "$AE" \
  --output /disk3/jaehoon/new-physmard-run
```

## Explicit alternatives

Append options to the training command only after checking their assumptions.

| Option | Meaning |
|---|---|
| `--diffusion-objective native` | Native DDPM reconstruction loss, with native token averaging |
| `--physical-variance pidm --c-pidm 0.0016104330998351778` | Historical calibrated coefficient, with physical variance equal to clipped reverse variance divided by the coefficient |
| `--physical-variance additive --additive-schedule configs/physical_additive_schedule.json` | Add fitted centered residual variance to each fixed physical variance |
| `--geometry-gradient full` | Enable direct geometry measurement gradients in addition to conditioning gradients |
| `--penetration` | Add the historical one-sided probit ground-clearance likelihood |
| `--conditioning-demanding-probability 0.25` | Select full-mask conditioning contexts with the specified probability |

Native demanding MSE retains the historical upper-half timestep sampler.
Its expectation differs from ordinary uniform MSE. Demanding VLB uses a
half-uniform, half-upper-half proposal with full timestep support and weights
each sampled term by its inverse marginal probability. Replicas are averaged
before token sums and sequence averaging. This preserves the full timestep
sum for each sampled context. Uniform VLB retains the original factor of T.
Physical NLL includes Gaussian normalizers and sums valid frames per sequence.
Penetration is independent of inferred contact state.

Historical PIDM calibration can be rerun with
`"$PY" -m scripts.calibrate_pidm --config configs/calibration_reference.json --out /tmp/new-pidm-calibration.json`.
The additive equivalent is
`"$PY" -m scripts.calibrate_additive --config configs/calibration_reference.json --out /tmp/new-additive-schedule.json`.
These are optional research workloads and were not run here. Calibration
depends on the checkpoint, physical tolerances and objective. The bundled
historical coefficient and schedule are not guaranteed to transfer.

## CAWD

Use `--representation cawd --cawd-stats research/cawd_ae/results/cawd_stats.npz
--representation-manifest PATH` with an AE, base generator and P0 trained for
the same CAWD representation. The manifest is JSON with `representation` equal
to `cawd` and a `sha256` object containing `ae`, `base`, `p0` and `stats`.
The hashes bind artifacts but cannot establish their training provenance.
Native RIC checkpoints are not interchangeable with CAWD checkpoints even
when tensor shapes match. The historical CAWD baseline is a plain MARDM
checkpoint and does not contain a corrected PhysMARD P0. A compatible
CAWD-conditioned P0 was not verified in this campaign.

The evaluation entry point `evaluation_MARDM.py` accepts the same representation
and stats options, explicit `--ae-checkpoint` and `--generator-checkpoint`,
`--prediction xstart`, and `--split val`. Its CAWD manifest requires `ae`,
`base` and `stats` hashes. The default evaluation split remains test for
backward compatibility. Do not use test results for calibration.

## Evaluation

`python -m scripts.evaluate_motion_artifacts --motions PANEL.npz --out NEW.json`
accepts raw RIC and lengths, with optional paired embedding panels and
calibration arrays. Semantic panels must have identical ordered IDs. Embeddings
must come from the same frozen evaluator. The historical B6 evaluation scripts
remain under `research/historical-physical-evaluation/` and require the
historical teacher and external evaluator assets. They distinguish B6 inferred
landmarks from joint-center penetration. Use the production generation and
physics entry points in `physmard_contract.py` for oracle interventions and
gradient diagnostics. Explicit sampling seeds are restored after interventions.

The endpoint reconstruction experiment from the separate PhysMARD repository
is not a selectable PhysMARD training objective here. Its timestep weighting
and shared-geometry corrections inform the verified kernels. Full historical
endpoint experiments remain on their source branch.

## physics_ready_direct_armc

The named candidate is bound to `configs/physics_ready_direct_armc.json` and
`physmard_direct_profile.py`. It uses native 263-feature RIC, 512-dimensional
latents, 20 Hz and stride 4, direct xstart cosine DDPM, native MSE, 18 MAR
iterations, 50 DDPM steps and CFG 1. Geometry is the side-specific fixed SMPL
mean. Stage I uses recorded motion, the frozen Arm C teacher, and exact FFBS.
Stage II samples the separately distilled frozen Arm C prior with zero
observation emissions. Geometry enters MAR; ordered foot × frame × state
(56 features) enters only the diffusion head. MAR contact residuals are bypassed.
Legacy global/aligned-local and no-direct configurations remain available.

Checkpoint identities and hashes are in `verification/direct_consolidation/weights_manifest.json`.
The prospective J1 profile uses native MSE plus the canonical sequence-summed
height, pitch and velocity NLL at unit coefficient. This reference objective
has not been calibrated or trained. Its narrow trainable set is the direct
projection, denoiser conditioning projection and final modulation, with frozen
AE and Arm C. The original J0–J3 paths remain available without the profile.
No optimizer state is restored. The documented future command is in
`CONSOLIDATION_REPORT.md` and was not executed.

## Physics-ready direct-only continuation contract

See `configs/physics_ready_direct_training.json` and `research/physics_ready_contract/calibration.json`. The selected physical coefficient is the median of eight native/physical full-generator gradient L2 ratios, 8.147538346047993e-8. The original unit-weight profile is unsafe for this continuation and is blocked in the legacy trainer. The specification is not a completed training run. The paired-difference reconstruction auxiliary (historical coefficient 0.17222657) remains documented and disabled. The canonical execution runner and its stopping monitor remain to be implemented against the historical schedule. No optimizer state is carried from the projection-only fit.
