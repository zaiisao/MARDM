# Frozen state-dependent likelihood audit

## Scope and status

This is an inference/gradient diagnostic. It does not update saved model weights or optimizer state, and it changes no production code. The pilot and native training-path replay use the four-arm raw conditioning checkpoints at updates 1,000 and 2,000. The four-arm model uses the current direct-clean-latent VLB implementation; C and D retain their paired-difference objective in the arm-specific baseline.

The first phase has been implemented in `run.py` and numerically checked on an RTX A6000. The complete eight-checkpoint, six-timestep replay is in progress. Results below will be extended as the matched runs complete.

## Objective definitions

- **P0:** the existing `models.physical_likelihood.physical_nll` output summed without modification.
- **P1:** P0 plus the calibrated AIR-height Gaussian at the AIR pad support landmark.
- **P2:** P0 plus AIR height, non-flat pitch, and SLIDE/FREE zero-centered support-velocity factors, with P0 penetration removed.
- **P3:** P2 plus the existing penetration term.

All factors use the loaded posterior checkpoint's scales and the existing `sqrt(posterior_variance / c_PIDM)` precision convention. The native training replay uses the actual clipped posterior variance for its supplied 50-step training diffusion index. The saved complete-generation analysis uses the established harmonic effective variance `0.01416739659238634`; it is reported separately from native training-time weighting. `c_PIDM=0.0003890523122530724`, from the mature human-rewrite configuration. No coefficients are tuned.

## Provenance

The conditioning checkpoints are `/disk2/janine/mardm_four_arm_contact_conditioning/arm_{A-D}/checkpoint_{1000,2000}.pt`, raw trainable tensors with their original optimizer states. Their shared initialization is SHA-256 `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`. The frozen AE is SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; the frozen posterior is `d3ad55d42fc491ee0ae9a4147f49edbbece3b62d2ac681bb2c0266b59350b434`. Normalization hashes are `b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c` (mean) and `3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704` (std). The actual four-arm model has 50 training diffusion steps; timestep zero uses the library's clipped posterior log variance.

## Sanity checks completed

The loaded posterior scales exactly matched the supplied calibration values. The saved-motion check recovers the stored world joints with maximum absolute error `1.49e-8 m`. A horizontal translation changed minimum support clearance by at most `1.49e-8 m`; a `0.1 m` vertical translation changed it by `0.1 m` within `7.45e-9 m`. Swapping the foot inputs swapped the measured clearances, and the minimum was taken over all three support landmarks. P0's wrapper value matched the production implementation exactly on the sample (`0` absolute difference). P3's decoded-motion gradient was finite and nonzero (L2 norm `93.92` for this sample and generated-motion variance convention).

The standalone pilot at A_1000/timestep 0 is not an aggregate result. On its fixed batch, the AIR-height gradient on the trainable direct projection was `5.93e-5` of the reconstruction gradient; the disposable AdamW update differed from reconstruction-only by `2.68e-5` relative after global clipping. These values will be replaced by checkpoint- and timestep-stratified summaries.

## Reproduction

From the repository root in the MARDM environment:

```bash
python research/frozen-state-likelihood-gradients/run.py --mode sanity --device cuda:0
python research/frozen-state-likelihood-gradients/run.py --mode native --arm A --step 1000 --timesteps 0,1,12,24,40,49 --device cuda:0
```

The native command computes fixed-draw reconstruction and physical gradients and applies only disposable copies of the checkpoint's AdamW state for counterfactual update measurements. It never calls `step()` on the loaded model or saved optimizer.
