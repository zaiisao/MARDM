# Frozen state-dependent likelihood audit

## Scope and status

This is an inference/gradient diagnostic. It does not update saved model weights or optimizer state, and it changes no production code. The pilot and native training-path replay use the four-arm raw conditioning checkpoints at updates 1,000 and 2,000. The four-arm model uses the current direct-clean-latent VLB implementation; C and D retain their paired-difference objective in the arm-specific baseline.

The objective sanity checks, complete eight-checkpoint native fixed-draw replay, and saved-panel motion-space analysis are complete. Full differentiable MAR generation replays are running on the four A6000s; the report will be extended when those finish.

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

## Native training-path replay (fixed batch)

The native replay used the same 16 training examples, contact paths, mask/noise draws, pair assignments and conditioning inputs across P0–P3 for all arms and updates 1,000/2,000. It was a fixed diagnostic draw, not a source-population estimate. Complete per-checkpoint/per-timestep rows are in `results/native_summary.csv`; raw gradient records are in the `native_*_t*.csv` files.

Across the six tested timesteps, median trainable-parameter `||g_P0|| / ||g_arm baseline||` was about 0.088–0.091 for A/B, 0.0068–0.0077 for C, and 0.00037–0.00331 for D. The medians for the AIR-only gradient relative to the arm baseline were 0.0031–0.0038 for A/B, 0.00010–0.000115 for C, and 0.000030–0.000049 for D. These aggregate medians hide strong timestep dependence: AIR/baseline is largest at high noise for A/B, while C/D's paired term keeps the baseline gradient comparatively large.

In the disposable AdamW counterfactual, the median relative update difference caused by AIR alone was 0.12–0.22% for A/B, 0.004–0.005% for C, and 0.001–0.002% for D across the tested timesteps. The full P3 update difference was larger (median 3.5–5.6% for A/B, 0.23% for C, and 0.04–0.09% for D), mostly because P2 also adds non-flat pitch and SLIDE/FREE velocity and changes the penetration accounting. These are hypothetical one-step differences through copied optimizer state; no model or real optimizer was stepped.

The native draw therefore demonstrates connectivity, not useful scale: the AIR term reaches current trainable conditioning parameters, but its incremental AdamW effect is small, particularly for C/D. Across timestep strata, P0 and P1 were usually directionally close to the arm baseline; AIR/baseline cosines and all component values remain available in the CSVs. P2 can change the update more than P1, but includes several added factors and is not evidence that AIR itself solves the execution deficit.

## Saved prescribed-generation panel: decoded-motion direction only

The saved-array analysis reused all 16 plans, all eight seeds and all four arms at both updates. It differentiates the physical objectives with respect to the stored normalized native 67D motion features. It does **not** backpropagate through the AE, denoiser, MAR rollout or generator parameters. It is consequently a decoded-motion direction check, not generator responsiveness.

There were 112 foot/motion rows with prescribed AIR frames per arm/checkpoint. Under P1 descent, the mean-of-AIR-frames minimum-support-clearance directional derivative was positive for 0.946–0.991 of A/B rows and 0.902–0.929 of D rows, but only 0.536–0.589 of C rows. P0 already pointed toward greater mean AIR clearance in 0.964–1.000 of A/B rows and 0.679–0.723 of C rows, because its other contact terms can move the decoded motion. This metric averages each foot's prescribed AIR frames; it is not the requested per-frame near-ground fraction.

P1's addition barely changed total native-motion gradient norm (median `||g_P1||/||g_P0||` was approximately 1.0000005). P2 often weakened the AIR-clearance direction in this local metric, particularly for C/D, while adding zero-centered SLIDE/FREE velocity factors. The direction check therefore supports a missing AIR likelihood factor but does not establish that the complete revised objective is more selective. Per-plan, per-seed and per-foot rows are in `results/saved_{arm}_{step}.csv`.

The saved-panel directional derivatives show strong local preference for reducing STICK support RMS and, on the available SLIDE rows, often reducing SLIDE RMS as well. Those raw derivatives depend on each objective's gradient scale and are not normalized finite-step outcomes. They reinforce the need to inspect the complete parameter path and motion-preservation effects before recommending an objective.

![AIR-height gradient reach by checkpoint and training timestep](results/air_gradient_reach.png)

`results/saved_panel_summary.csv` gives mean/median directional derivatives and fractions by prescribed-state metric. The saved panel has 128 plan-seed motions per arm/checkpoint (256 foot rows); repeated seeds/plans are not independent source motions.

The full 18×50 DDPM gradient-enabled replay is complete for all four update-1,000 arms over the predeclared nine plans and two seeds. Each arm has 18 plan-seed pairs; the maximum native-feature and world-space replay error is exactly zero. `results/generation_{arm}_1000.csv` records P0–P3 and component gradients at the final generated motion, latent and trainable conditioning parameters.

Among the 12 plan-seed pairs containing prescribed AIR frames, the median AIR-gradient norm relative to P0 at the applied conditioning parameters was A `0.29%`, B `0.48%`, C `0.060%`, and D `0.29%`. P1/P0 gradient-norm ratios were effectively `1.0` for every arm. The implied AIR-vs-P0 cosine (from `g_P1=g_P0+g_air` and the three recorded norms) had medians A `-0.036`, B `-0.140`, C `-0.088`, and D `-0.531`; individual cases varied in sign. Thus the signal is connected, but it contributes little to the total parameter-gradient norm and is often partly opposed by P0 in this small deterministic panel. For dual-conditioning B/D, the median AIR/P0 ratios were about `0.47%/0.49%` (direct/MAR) for B and `0.23%/0.23%` for D. Paired-difference arm C had the smallest AIR contribution. These are gradient diagnostics, not trained outcomes or population estimates.

The remaining update-2,000 full-rollout replays are in progress.

## Reproduction

From the repository root in the MARDM environment:

```bash
python research/frozen-state-likelihood-gradients/run.py --mode sanity --device cuda:0
python research/frozen-state-likelihood-gradients/run.py --mode native --arm A --step 1000 --timesteps 0,1,12,24,40,49 --device cuda:0
```

The native command computes fixed-draw reconstruction and physical gradients and applies only disposable copies of the checkpoint's AdamW state for counterfactual update measurements. It never calls `step()` on the loaded model or saved optimizer.
