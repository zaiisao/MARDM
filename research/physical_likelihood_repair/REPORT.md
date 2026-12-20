# PhysMARD controlled physical observation likelihood repair

## Decision

No revised physical likelihood is promoted. The frozen multi-point variants
reduced some posterior-weighted residuals but worsened independently measured
three-region classification. Phase II unsupervised calibration was not run.
The existing production likelihood, geometry, prior, chain and generator remain
unchanged.

## Protocol

Config C deterministic SMPL means, seeds 3407–3409, cached UnderPressure
20 Hz windows, subject splits S1–S5 / S6–S7 / S8–S10. Only the existing
supervised and unsupervised checkpoints are evaluated as historical controls.
No UnderPressure labels were used for fitting or threshold selection. No
captions were invented. Level-ground and stairs results are separate in the
JSON summaries. S8–S10 were previously examined and are an exposed benchmark.
The test split was evaluated after fixing the formulation. The first
development run used an inactive-point ground hinge; this was corrected to
a relative-height clearance hinge before test evaluation. Its outputs remain
in `results/dev_pre_clearance_fix` for provenance.

The evaluator uses exact forward–backward with fixed uniform transition
probabilities for the observation comparison. It reports binary loading,
three-region confusion matrices, class F1, probability scores, compatible
mass, entropy, state occupancy, transition frequencies, and timing. Events
are greedily matched within 250 ms, with missed-event rates reported alongside
matched-event MAE. Ambiguous frames are excluded from binary scoring;
heel-only is loaded for binary scoring and excluded from three-region scoring.
These measurements do not identify seven-state truth. Paired 95% intervals
resample source sequences with both feet and all windows together, separately
for each seed. They describe uncertainty conditional on these subjects.

## Level-ground test results

Means across the three seeds. The region-uniform control uses the original
likelihood with equal total mass per observable region. It is a diagnostic
and has not been applied to the learned prior.

| Formulation | Region macro-F1 | Loading F1 | Brier |
|---|---:|---:|---:|
| original | 0.6993 | 0.9012 | 0.1133 |
| supervised | 0.7445 | 0.9176 | 0.0892 |
| unsupervised | 0.7720 | 0.9213 | 0.0933 |
| region_uniform | 0.7844 | 0.9269 | 0.0809 |
| active | 0.6731 | 0.9022 | 0.1110 |
| clearance | 0.6460 | 0.9014 | 0.1121 |
| nonpenetration | 0.6993 | 0.9012 | 0.1133 |
| height | 0.6232 | 0.9022 | 0.1104 |
| height_velocity | 0.5784 | 0.9024 | 0.1101 |
| height_velocity_no_pitch | 0.3499 | 0.9035 | 0.1077 |

The original, supervised and unsupervised regional scores reproduce the
historical 69.9%, 74.4% and 77.2% values. This explicit iid region-uniform
construction gives 78.4%, below the supplied 82.3% reference. The exact
historical region-balanced implementation was not available in the inspected
baseline scripts, so the difference remains unresolved. The 85.5% supervised
joint observation model plus CRF is a historical reference outside the
permitted architecture and was not retrained.

## Physical evidence and hypothesis outcomes

- **Active supports.** Flat heel-plus-pad equality reduced posterior-weighted
  absolute active height by about 0.65 mm on test, while regional macro-F1
  fell from 69.9% to 67.3%. The classification hypothesis was contradicted.
- **Inactive clearance.** Relative clearance did not improve regional
  classification. It can favor a region whose assumed support geometry
  disagrees with measured motion. The model-weighted residual is not
  independent evidence of physical correctness.
- **Nonpenetration.** The shared all-point penalty cancels in state inference,
  as predicted algebraically. The unchanged posterior is verified numerically.
  It cannot resolve state ambiguity by itself.
- **Velocity.** The height-plus-velocity variant reduced posterior-weighted
  sticking speed from 0.0247 to 0.0178 m/s on test, but regional macro-F1 fell
  to 57.8%. State reassignment can account for the improvement. The pivot
  fixture verifies inactive supports are not forced stationary.
- **Pitch.** Removing pitch lowered regional macro-F1 to 35.0%, including
  near-collapse of flat classification. Pitch provides useful discrimination
  under these formulations, despite its correlation with heights.
- **Prior multiplicity.** Equal region mass improved classification over
  uniform states in this sensor evaluation. It does not establish that a
  learned text-conditioned prior needs balancing. The HumanML3D captioned
  validation audit found a positive correct-versus-shuffled text log-partition
  difference of 0.044–0.061 nats per frame across seeds. This is a
  model-relative score, not measured contact accuracy.

On level-ground anterior-loaded test frames, the fixed SMPL tip was more than
20 mm below the assumed ground in 74.9% of frames. Mean tip height was
−32.5 mm, compared with +6.1 mm for the pad. This limits hard toe-tip
nonpenetration assumptions. The audit does not establish whether skeleton
mapping, ground reference or geometry causes the discrepancy.

## Phase II decision

No candidate demonstrated a convincing physical and regional improvement
together in the frozen screen. The small state-weighted residual changes
cannot independently validate state identity, and the revised potentials
substantially worsen regional accuracy. Unsupervised calibration was therefore
not initiated. The optional runner is provided for reproducibility of the
specified protocol if separately justified. No new checkpoints were produced.

## Interpretation and limitations

The three pressure-observable regions cannot distinguish sticking from sliding
or forefoot from toe-tip. Heel-only loading lacks a dedicated state. The
selected-point and revised scores are not normalized models of complete raw
motion. A lower negative log partition is not sufficient evidence of better
physical behavior. The previously supervised joint observation model is
outside this campaign's constraints.

## Evidence and reproduction

- [RESULTS.json](RESULTS.json) contains seed-averaged metrics, per-seed paired
  intervals, and dataset/checkpoint hashes.
- `results/{dev,test}/summary.json` contains per-subject and per-seed metrics,
  confusion matrices, and separate stairs results. `cases.json.gz` retains
  per-window sufficient statistics for paired resampling.
- `results/{dev,test}/physical.json` contains support-point height and speed
  quantiles, pitch statistics and posterior-weighted residuals.
- `results/humanml_prior.json` contains the captioned prior audit.
- `figures/` contains confusion, ablation and geometry plots.
- [FORMULATION.md](FORMULATION.md) specifies the potentials and normalization
  limitations. The existing checkpoints are listed in RESULTS.json.
- Tests passed with `python -m pytest -q research/physical_likelihood_repair/test_likelihood.py`.

From the repository root in the MARDM environment, with an available GPU:

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
python -m research.physical_likelihood_repair.evaluate --split dev --out research/physical_likelihood_repair/results/dev
python -m research.physical_likelihood_repair.evaluate --split test --out research/physical_likelihood_repair/results/test
python -m research.physical_likelihood_repair.physical_audit --split dev --out research/physical_likelihood_repair/results/dev/physical.json
python -m research.physical_likelihood_repair.physical_audit --split test --out research/physical_likelihood_repair/results/test/physical.json
python -m research.physical_likelihood_repair.prior_audit
python -m research.physical_likelihood_repair.plot --split test
python -m research.physical_likelihood_repair.summarize
```

The physical audit assumes a common zero ground plane and reports geometry
only on level ground. Stairs classification metrics are separate. The
checkpoint controls and anatomical cache are inherited from the base branch.
