# Consolidated inference pipeline

**Verdict: FAIL for the end-to-end acceptance criteria.** Frozen terminal correction modestly improves sticking on prior-generated plans without materially suppressing movement. It leaves large excursions and poor contact timing, and sliding transitions can worsen. It is a scoped mitigation, not a validated physical generator.

## Assembly and provenance

The deployable path samples the frozen Arm C contact prior and side-specific SMPL mean geometry from text, samples the direct-only generator with CFG 1, 18 MAR iterations and 50 DDPM steps, then optimizes only each final latent. No recorded root, pose, or posterior is supplied on this path. The archived posterior-plan path is diagnostic only. The same generated latent is used for each paired comparison. The generator, AE, contact modules and text encoder remain frozen.

| Component | Source and compatibility |
|---|---|
| Generator | `research/upstream-aligned-restoration` at `64d1fc2d9a8507959ace9bddcfc28a2f2013329e`, reconstruction control raw step 1000, `/disk1/jaehoon/upstream_reconstruction_control_20261222/step_01000.pt`, SHA256 `4fa4413a5f723e2f61d7cd2f28af5207d79ba1def87e46f92d746febe076c0fb`. Raw parameter names and hash checked. The historical moving subset report gives root 0.432→0.515 m/s, swing 1.112→1.421 m/s, sticking 41.04→24.69 cm/s. These are initialization versus step 1000, not correction gains. |
| Contact | Frozen Arm C and fixed SMPL geometry from the upstream-aligned profile; prior sampled at requested lengths. Seven-state ordering, destination support selection and all transition classes use `models/foot_contact/semantics.py`. The independent feet prior is retained. |
| F2 | `research/arm-e-correction-transfer` at `a18c448745ac5dfe429a57b8c3333b8f68c87d9b`, `experiments/arm_e_correction_transfer/run_latent_feasibility.py` and `experiments/root_detached_physical_supervision/objective.py`. Historical root-detached RIC gradient and independent sticking NLL; adapted to current support semantics and velocity units. Forward evaluation uses full RIC recovery. |
| Other historical corrections | `research/prediction-conditioned-transfer` at `68395414c63039eb14dcb96dd748ad9d39b42c3e`, `experiments/comprehensive_physical_failure_audit/ORACLE_CORRECTION_TRANSFER_REPORT.md`. Fixed-intent smooth correction and constrained interpolation were tested on historical P0 outputs. Their IK/teacher procedure is retained for provenance in `historical.py`, not invoked by the deployable F2 path. |
| Measurements | Production fixed-path Gaussian height, pitch and velocity NLL including normalizers, plus the existing probit penetration NLL at terminal t=0. No fitted scales changed. Existing `PhysMARD.contact_sticking_residual` and `ground_penetration_nll` implement these terms. |

The original F2 report used 24 calibration and 8 held-out source motions. At a 10% target, F2 hit 7/8 with mean root/foot/other responses 0.46/0.76/0.28 mm versus unrestricted F1 4.33/2.59/2.50 mm. This was local latent fitting on AE reference motions. The later constrained historical panel had 320 outputs from 32 sources, 237 nonzero and 27.3% mean support-speed reduction [18.9%, 36.4%]. Neither result establishes transfer to this generator. The requested 95%/82.5% and 1.458→0.095 mm at 25% figures could not be verified in the recovered reports and are not used as reproduced results.

### Terminal selection

For each frozen generated latent, Adam at 0.01 updates a disposable latent only, for at most 200 iterations or until full-forward sticking RMS reaches 75% of its initial value. The first four decoded RIC channels are detached in the gradient path. Sticking uses the fixed path and world-space support velocity. The historical NLL constant is omitted during differentiation because it is fixed.

The candidate segment from original to fitted latent is screened at eight nonzero fractions plus the original. The lowest full fixed-path NLL candidate is selected only if mean episode speed falls, no sticking episode's speed or peak excursion increases, root and noncontact coordinate RMS changes are ≤5 mm, maximum leg-bone change is ≤10 mm, root/swing/body movement changes are ≤10%, and penetration NLL does not increase. Otherwise return the original. This screening and per-episode constraint are a new assembly safeguard, not a previously validated F2 guarantee. These are finite sampled checks, not a global optimum or a guarantee on sliding-state transitions. Root orientation and contact-boundary velocity are measured separately. The full Gaussian score can prefer low velocity in sliding/free states; that statistical preference is a limitation of the retained historical likelihood.

## Matched evaluation

Fixed 48-source panel, 32 moving-caption sources. Prior plans are primary. Posterior paths are archived diagnostics. Each plan uses the same source, seed and generated latent before/after. Source-level paired percentile bootstrap, 10,000 resamples, seed 91019. Metrics omit sources without the relevant event, hence differing n. Confidence intervals describe this panel and one generation draw per source, not seed variability or independent contact truth.

| Prior plan metric | Before | After | Paired change [95% CI] | n |
|---|---:|---:|---:|---:|
| Sticking speed, cm/s | 44.00 | 41.92 | −2.08 [−2.85, −1.38] | 47 |
| Peak excursion, cm | 43.57 | 42.86 | −0.71 [−0.99, −0.46] | 47 |
| RMS excursion, cm | 26.88 | 26.47 | −0.41 [−0.58, −0.26] | 47 |
| Maximum pairwise displacement, cm | 44.16 | 43.36 | −0.81 [−1.09, −0.55] | 47 |
| Endpoint displacement, cm | 41.99 | 41.41 | −0.59 [−0.85, −0.36] | 47 |
| Temporary return, cm | 1.58 | 1.45 | −0.12 [−0.20, −0.05] | 47 |
| Jitter RMS, cm | 1.11 | 1.02 | −0.09 [−0.12, −0.06] | 47 |
| Sliding speed, cm/s | 61.12 | 63.00 | +1.88 [+0.93, +3.03] | 42 |
| Root speed, m/s | 0.4237 | 0.4234 | −0.0002 [−0.0005, ≈0] | 48 |
| Root travel, m | 2.1665 | 2.1648 | −0.0018 [−0.0031, −0.0005] | 48 |
| Swing speed, m/s | 0.8150 | 0.8177 | +0.0027 [−0.0004, +0.0080] | 46 |
| World body speed, m/s | 0.5660 | 0.5649 | −0.0012 [−0.0016, −0.0007] | 48 |
| Penetration, cm | 0.5222 | 0.5215 | −0.0007 [−0.0021, +0.0006] | 48 |
| Penetration frequency | 0.4337 | 0.4333 | −0.0004 [−0.0013, +0.0005] | 48 |
| Contact event F1, 100 ms | 0.0898 | 0.0895 | −0.0004 [−0.0018, +0.0009] | 47 |
| Contact height error, cm | 2.5555 | 2.5491 | −0.0064 [−0.0099, −0.0030] | 47 |
| Pitch error, rad | 0.1811 | 0.1799 | −0.0011 [−0.0018, −0.0005] | 48 |
| Text cosine | 0.5209 | 0.5213 | +0.0004 [−0.0002, +0.0011] | 48 |

Prior moving subset sticking 53.23→51.13 cm/s, Δ −2.10 [−2.99, −1.28], n=31; peak 50.09→49.32 cm, Δ −0.77 [−1.12, −0.46]. Root 0.4770→0.4767 m/s, swing 0.9546→0.9587 m/s and body 0.6483→0.6470 m/s. This is small improvement in coherent movement, not merely a reduction in jitter, with substantial residual gliding.

Archived posterior plans gave 20/48 nonzero corrections, sticking 22.19→20.32 cm/s, Δ −1.86 [−2.83, −1.02], n=46, and peak 16.63→16.13 cm, Δ −0.50 [−0.74, −0.29]. These results require archived plans and are not deployment evidence.

### Collateral and limitations

Prior plans selected 27 corrections, 20 no feasible improvement and one no-sticking no-op. No sticking episode worsened under the guarded metrics. Sliding-state speed increased on 21 sources. On source 004387, inspect `collateral.json` and the video for both feet; on panel index 016, one foot's mean sliding speed rose 4.72→6.99 cm/s while the other fell 38.50→38.31 cm/s. Three prior cases had opposed per-foot changes in the same contact class. Sliding is permitted movement, so higher speed alone is not proof of worse contact semantics. The original score does not enforce its preservation.

Maximum yaw change across both modes was 0.573°, maximum bone change 9.56 mm, and mean boundary support-velocity change RMS 0.0287 m/s (maximum 0.1743). Root-relative movement, trajectory deviation, pose RMS, and per-case distortion are in the paired records; the guard measures root coordinate RMS, not a hard per-frame horizontal bound. Visual examples include no-op failures and are not a perceptual quality study. Prior versus posterior conditioning response changed by +0.0010 [−0.0010,+0.0030] for grounding and +2.25 [+1.44,+3.22] cm/s for sliding direction. This is a plan comparison, not independent contact truth.

Mean correction overhead was 0.136 s/source for prior and 0.118 s/source for posterior, on CUDA:2. Generation timing is recorded per batch of four and must not be added four times. Timings include synchronization and are hardware dependent.

## Reproduction and artifacts

Use the existing MARDM environment from the repository root.

```bash
export PYTHONPATH="$PWD"
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
R=/disk3/jaehoon/consolidated_inference_reproduce
$P -m research.consolidated_inference_pipeline.run --device cuda:2 --out "$R"
$P -m research.consolidated_inference_pipeline.summarize --run "$R"
$P -m research.consolidated_inference_pipeline.supplement --run "$R" --device cuda:2
$P -m research.consolidated_inference_pipeline.collateral --run "$R"
$P -m research.consolidated_inference_pipeline.render --run "$R"
```

`results/` contains the manifest, complete compressed per-source records including candidate screens, paired summaries, bilateral audit and video hashes. The full generated and corrected latent/world arrays, raw cases and videos are on server at `/disk3/jaehoon/consolidated_inference_gaussian_20261223`. Eight indexed videos are in `videos/` with fixed cameras, 20 Hz playback, contact overlays and world toe traces. Selection uses captions for walking/running/turning/stationary, maximum initial speed×duration for sustained sliding, maximum remaining temporary return, contact alternation and a no-op failure. No independent sliding-caption category was available in the panel.

The raw step-1000 checkpoint was explicitly selected after an initial EMA mismatch; the interrupted EMA outputs are retained separately at `/disk3/jaehoon/consolidated_inference_20261223` and excluded. Preliminary smooth-teacher and regularizer-scored F2 runs are retained at `/disk3/jaehoon/consolidated_inference_raw_20261223` and `/disk3/jaehoon/consolidated_inference_f2_20261223`. The final run uses the requested F2 gradient and production Gaussian/probit scoring. The latter replaced regularizer scoring to match the requested likelihood; no threshold tuning was performed. Cached matched raw generations were reused. The initial missing Python shell alias and render argument mismatch were corrected without changing the final evaluation.

CAWD and BWDR remain deferred. Their representations would require compatible encoders, decoders, normalization and generator checkpoint interfaces. No training, new architecture, likelihood fitting, velocity oracle or guided reverse diffusion was used.
