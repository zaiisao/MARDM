# PhysMARD consolidation

## Status

The existing `research/physmard-consolidated` branch now exposes the requested
training alternatives, shares production likelihood and generation paths with
diagnostics, and restores the authoritative issue inventory. The inherited
native RIC / continuous VLB / constant-variance objective remains the default.
The 31 open scientific issues retain their original IDs and closure criteria.
No expensive training was launched.

**Acceptance remains qualified.** The canonical native checkpoints passed a
bounded GPU smoke test. A compatible CAWD-conditioned PhysMARD P0 checkpoint
was not available for verification. The separate PhysMARD endpoint experiment
and the full historical B6/semantic evaluation stack have not been integrated
as canonical training components. See the limitations below.

## Checklist

- [x] Restore the supplied register, including all 21 historical entries and
  31 open issues. Preserve TE-06 and TE-07.
- [x] Expose constant, PIDM and additive physical variance, full or detached
  measurement gradients, penetration and conditioning-demanding controls.
- [x] Retain the historical additive schedule and PIDM calibration procedure.
- [x] Support native MSE and continuous VLB through the canonical loss.
- [x] Connect CAWD conversion to training, physics decoding and generation
  evaluation, with explicit checkpoint representation binding.
- [x] Reuse production posterior, likelihood and generation functions in
  diagnostic entry points. Restore temporary intervention overrides afterward.
- [x] Run applicable independent, regression and mutation suites.
- [x] Restore actual P0/J3 and native/CAWD AE weights on GPU, generate a complete
  text-conditioned sample with motion-derived posterior contact states and
  take one disposable joint optimizer step.
- [x] Preserve the superseded stationary reference artifacts and restore the
  corrected historical artifacts from 0a95134.
- [x] Expand provenance and provide executable command templates.
- [ ] Verify end-to-end CAWD-conditioned PhysMARD with a compatible P0 and base.
- [ ] Reproduce the complete historical B6 and external semantic evaluator
  pipeline on its original assets.
- [ ] Port the separate PhysMARD endpoint reconstruction objective if it is to
  become a canonical option. Its weighting and geometry corrections are
  documented with their original source in R-18 and R-19.

## Verification

All evidence is under `verification/consolidation/`. The host exposed four
RTX A6000 GPUs. GPU 2 was selected after `nvidia-smi` showed 17 MiB used.
The active Python environment reported PyTorch 2.5.1+cu121 and CUDA available.
The smoke script used `CUDA_VISIBLE_DEVICES=2` and `cuda:0`.

| Check | Result |
|---|---|
| Restored regression, v1 independent and final suite | 176 passed, 0 failed, 0 skipped |
| Frozen v2.1 independent suite | 25 passed, 0 failed, 0 skipped |
| Historical v1 mutation probes | 17 of 17 killed |
| Historical v2.1 mutation probes | 4 of 4 killed |
| P0 and J3 restore | Passed |
| Native and CAWD actual AE decode | Passed, [1, 64, 67] |
| Text generation with reference-motion posterior contacts | Passed, [1, 64, 67] |
| Disposable joint optimizer step | Passed with finite gradients |
| Physical height, pitch and velocity gradient norms | 418.12, 980.20, 1112.74 |
| Synthetic artifact evaluator and calibration CLI help | Passed |

The smoke step recorded A = 1256.5308 and B = -936.6668. Gaussian NLL can
be negative. These values are a smoke observation, not a performance result.
The reference-motion contact states are posterior samples, not independently
annotated ground-truth contacts. The CAWD check covers the real AE and
conversion, not a CAWD-conditioned generator checkpoint.

The combined suite covers direct geometry gradient ownership, valid-length
and padding invariance, native and VLB demanding paths, inverse-probability
reduction, and finite physical losses with all variance choices and
penetration. The historical v1 and v2.1 suites ran unchanged. Pytest was
provided from an isolated temporary package directory because it was absent
from the Qwen environment. Compatible installed dependencies were appended
for the test process. No environment packages were modified.

### Failed and unexercised historical suites

The separate PhysMARD repository's legacy tests were retained under
`research/legacy-physmard-tests/` without changing their expectations.
Two modules failed collection because `models.contact_cvae` and
`continuous_gaussian_log_likelihood` are absent in this architecture.
A run of the final historical suite together with the legacy DDIM and
physics-metric tests produced 17 passed and 4 failed. Two failures expected
a tuple-returning DDPM forward API and two expected a different penetration
API. Those APIs were not substituted into the verified production objective.
The original logs are preserved. These failures prevent a claim of universal
historical compatibility.

The complete B6 teacher, original evaluator dependencies and original
historical panels were not rerun. The shared artifact evaluator ports
geometry and calibration kernels and uses the repository's semantic metric
functions. It does not reproduce B6 posterior inference or every historical
stratified metric. The historical scripts remain available with their
external dependencies. CAWD-conditioned P0 training and the alternative
combinations on real checkpoints remain unverified.

## Implementation and fidelity

`models/PhysMARD.py` implements the historical Gaussian physical variance
alternatives, optional unilateral penetration likelihood and geometry
gradient selection. `models/MARDM.py` owns masking and diffusion context.
Demanding native MSE retains the historical upper-half sampling distribution.
Demanding VLB uses a full-support mixture and inverse-probability weights.
See `CANONICAL_CONFIGURATIONS.md` for commands and implications.

`physmard_contract.py` delegates to the production full-mask, two-call
physics estimator and generation path. Interventions restore overridden
methods after each call. The production posterior uses learned geometry and
temporal path inference. Physical likelihood sums over valid frames before
averaging sequences. The original six-arm loss-isolation experiment remains
historical and is not a validated substitute for production J3.

The fitted additive schedule is copied from the historical training-side
artifact. PIDM calibration uses the original gradient-ratio procedure.
Calibration is checkpoint dependent. No calibration or long training run was
launched during consolidation.

## Provenance

`FIX_PROVENANCE.csv` maps R-01 through R-21 and additional consolidation
items to source commits, canonical locations, verification and limitations.
`BRANCH_COMPATIBILITY_MATRIX.csv` distinguishes integrated options from
historical diagnostics. Source commit IDs identify historical evidence or
the located fix as described in the register. R-18 and R-19 originate in
the separate endpoint experiment and retain partial status here.

The original register's scientific claims and source references remain
intact. No scientific issue is declared resolved by this campaign.
