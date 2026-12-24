# Retrospective audit: mature direct-x0 MARDM physics arms

## Question and answer

The historical velocity reductions were not all evidence of lost intended motion. On the saved 1024-prompt panel, the weak physics arm (`z0u_B_r0.1`) lowered root travel and articulation modestly, but the surviving 256-panel physical evaluation shows its root speed and path length moved closer to the recorded validation distribution, while joint-center floor penetration fell by about 76%. That is evidence of useful correction mixed with a small reduction in movement. It should not have been described as unequivocal motion suppression.

The evidence does **not** support accepting every physics weight. At `r=0.3`, the average root travel falls below the validation reference; at `r=1.0`, sustained/root travel, swing speed and joint ROM all fall materially. The best supported retrospective interpretation is: weak physics was a plausible useful generator that should have been retained for evaluation; the stronger arms trade increasingly large movement losses for further geometric correction. Even B retains substantial foot support motion and does not solve sticking.

## Inputs recovered and checkpoint inventory

The direct-x0 artifacts were recovered from `/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/`:

- 48k EMA reference: `dev_generated/xstart_48k_ema/`.
- Mature direct-x0 control and physics arms: `dev_generated/z0u_A_control/`, `z0u_B_r0.1/`, `z0u_C_r0.3/`, `z0u_D_r1.0/`.
- Each arm has an original 256 panel and a saved 768-example extension. The two pieces concatenate exactly to the same 1024 validation panel, including its captions, lengths and order. Duplicate motion IDs are retained as duplicate panel records.
- The matching 67D normalization arrays are `Mean.npy` and `Std.npy` in the HumanML3D data snapshot. World joints were reconstructed with the repository `recover_from_ric` implementation.
- Existing quality and physical evaluation JSONs were retained and extracted alongside the new audit.

The **large Nov 21–22 z0u A/B/C/D training checkpoints themselves were not present in the recovered closeout snapshot**. The saved generated arrays and output profiles are present, so this evaluation uses those actual diffusion samples without retraining or substituting another model. The artifacts identify the control/physics settings but do not preserve per-generation random seeds. Consequently comparisons are matched by validation motion ID/caption, length and row order; seed matching is not claimed.

The historical run description for this priority group is initialization from the mature 48k EMA generator followed by 12k additional updates. This is the requested provenance context, but the missing weights and training logs prevent an independent hash/configuration verification of that history in this recovered snapshot.

The separate S7/PIDM-related items located in that snapshot are:

- S7 direct-x0 reports and 200-case timestep gradient records under `fatcat_import/data/ssd0/jaehoon/physmard_recovery/direct_z0_20261125/results/s7_direct_x0/` and `s7_direct_x0_1200/`.
- Their evaluated 1,200-update direct-x0 base checkpoint is `.../checkpoints/t2m/direct_x0_base_1200/model/stage_001200.tar` (4.69 GB). The report describes a timestep-gradient diagnostic, not a trained Nov 21–22 z0u A/B/C/D generator.
- The S7 300-update analysis/report is present, but a matching 300-update generator checkpoint was not found in the recovered checkpoint inventory.
- Separate direct-x0 1,200-update ablation checkpoints are present under `.../results/ablation_direct_x0_1200/checkpoints/seed3407/` (A reused, C coupled, and E data-only, among other seeds/arms).
- A `PIDM_J3_EMA` generated 256-panel file exists in `evaluation_assets/dev_generated/`, but a matching checkpoint is not included in this recovered snapshot. It is not treated as the mature direct-x0 checkpoint.

## Audit protocol

The new offline script is [mature_pretrained_audit.py](research/intrinsic_physics_overnight/mature_pretrained_audit.py). It decodes saved normalized RIC outputs and the matching validation references, then measures each motion at 20 Hz. Root horizontal velocity is separated into a five-frame moving-average component and its high-frequency residual. Root travel and displacement are measured in world XZ. Articulation and ROM are measured relative to the root. Per-motion paired differences use 5,000 bootstrap resamples of unique motion-ID clusters (seed 3407), preserving repeated rows within a cluster.

For the additional contact analysis, the same paired-reference mask is applied to all arms: reference toe height at or below 8 cm and reference horizontal toe speed at or below 0.20 m/s. This creates consistent evaluation windows but **does not prove phase alignment between a reference clip and a stochastic generated clip**. Those masked contact results are therefore diagnostic, not a definitive generated stance label. The existing 256-panel physical evaluation uses its own inferred support/sticking criteria and is reported separately rather than merged with the new mask.

The side-by-side videos use actual saved diffusion-generated motions, their matched validation reference, common frame count, 20 fps playback, fixed camera/ground plane and connected ankle-to-toe markers. The original noise seed is unavailable, so the videos are synchronized by matched prompt/reference panel row, not claimed to share identical latent noise.

## New 1024-panel physical audit

Means over 1,024 generated examples, followed by the paired validation reference distribution. Root speed and travel use horizontal XZ; sticking and swing use the fixed reference-derived contact mask described above. “Bone RMSE” is the RMSE of each generated bone length against the paired reference bone length; temporal SD is within-clip bone-length variation.

| Arm | Root speed mean (m/s) | Sustained root RMS (m/s) | High-frequency root RMS (m/s) | Root travel (m) | Root displacement (m) | Articulation speed (m/s) | Joint ROM (m) | Planted foot speed (m/s) | Plant interval displacement (m) | Airborne foot speed (m/s) | Airborne toe height (m) | Foot penetration depth mean (mm) | Bone temporal SD (mm) | Root-relative joint RMSE (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 48k EMA | 0.396 | 0.461 | 0.035 | 2.686 | 1.474 | 0.338 | 0.381 | 0.493 | 0.739 | 0.707 | 0.073 | 0.263 | 5.95 | 0.140 |
| A control | 0.332 | 0.388 | 0.030 | 2.253 | 1.177 | 0.304 | 0.354 | 0.418 | 0.626 | 0.593 | 0.060 | 0.243 | 5.39 | 0.139 |
| B r=0.1 | 0.306 | 0.361 | 0.029 | 2.064 | 1.069 | 0.292 | 0.344 | 0.374 | 0.561 | 0.555 | 0.058 | 0.039 | 5.24 | 0.137 |
| C r=0.3 | 0.285 | 0.337 | 0.028 | 1.905 | 0.982 | 0.282 | 0.333 | 0.347 | 0.509 | 0.520 | 0.053 | 0.033 | 5.11 | 0.135 |
| D r=1.0 | 0.248 | 0.297 | 0.025 | 1.643 | 0.862 | 0.258 | 0.312 | 0.300 | 0.428 | 0.445 | 0.046 | 0.019 | 0.131 |
| Validation reference | 0.330 | 0.394 | 0.029 | 2.275 | 0.942 | 0.272 | 0.326 | 0.048 | 0.042 | 1.212 | 0.113 | 0.000 | 0.03 | 0.000 |

The A-to-B paired change is −6.85% sustained root RMS (95% cluster CI −0.0299 to −0.0229 m/s), −3.97% high-frequency root RMS (−0.00157 to −0.00084 m/s), −8.38% root travel (−0.212 to −0.161 m), −3.85% articulation speed and −2.79% mean joint ROM. The paired-reference joint RMSE also falls 1.42% (−0.00281 to −0.00104 m). This is not just removal of high-frequency noise: sustained movement decreases too. But the scale is modest, and the A-control root speed (0.332) and path length (2.253 m) already sit close to the reference means (0.330 and 2.275 m); B remains reasonably close (0.306 and 2.064 m).

B lowers masked planted-foot speed by 10.5% (95% CI −0.0490 to −0.0381 m/s) and mean displacement over qualifying contact intervals by 10.4% (−0.0792 to −0.0526 m). Airborne foot speed falls 6.4% (−0.0489 to −0.0276 m/s). The 3.0% reduction in airborne toe height has a CI spanning zero (−0.00409 to +0.00044 m), so the evidence does not show a clear B-arm loss of lift. These contact-mask outcomes are qualified by possible phase mismatch.

C and D show an increasingly broad reduction. For C, root travel is −15.5%, articulation speed −7.3%, ROM −6.0%, and airborne speed −12.3% versus A; D is −27.1%, −15.2%, −11.9%, and −25.0%. D also reduces high-frequency root RMS by 17.7%, not just sustained motion. C/D therefore have a stronger motion-damping signature than B.

The new audit’s foot-only below-ground depth is small on average and drops sharply (A 0.243 mm; B 0.039 mm; C 0.033 mm; D 0.019 mm). Its frame fraction below y=0 is A 6.82%, B 0.73%, C 0.51%, D 0.30%; this simple ankle/toe floor test is distinct from the geometry-aware source metric below.

![Distribution comparison for sustained and high-frequency root motion, ROM, foot speed, and path length](results/mature_pretrained_audit/physical_metric_distributions.png)

## Existing 256-panel physical evidence

The recovered geometry-aware physical evaluation gives complementary evidence on the original panel. In order A, B, C, D, validation reference:

| Arm | Root horizontal speed (m/s) | Root path length (m/clip) | Root displacement (m/clip) | All-joint speed (m/s) | Foot-joint speed (m/s) | Persistent sticking speed (m/s) | Support speed (m/s) | Joint-center penetration >1 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A control | 0.417 | 2.969 | 1.430 | 0.635 | 0.689 | 0.0386 | 0.303 | 1.56% |
| B r=0.1 | 0.383 | 2.723 | 1.295 | 0.594 | 0.630 | 0.0379 | 0.290 | 0.38% |
| C r=0.3 | 0.357 | 2.539 | 1.202 | 0.567 | 0.587 | 0.0376 | 0.279 | 0.33% |
| D r=1.0 | 0.306 | 2.179 | 1.056 | 0.500 | 0.496 | 0.0363 | 0.257 | 0.22% |
| Validation reference | 0.388 | 2.762 | 1.054 | 0.567 | 0.576 | 0.0191 | 0.101 | 0.00% |

Thus B’s root speed and path are close to the reference and its whole-body/foot speeds remain somewhat higher. The penetration rate falls 75.9% from A to B. Yet the persistent sticking speed changes only 1.9% (0.0386 to 0.0379 m/s) and support speed 4.5% (0.303 to 0.290 m/s); both stay well above the reference. This is the strongest indication that B delivered a useful floor-penetration correction without solving foot slip. C brings mean all-joint speed almost exactly to reference but under-runs reference root speed/path. D is below reference on root speed/path and both joint-speed measures, so its reductions are more plausibly over-damping.

These aggregate differences do not establish that each movement is correct. The source file `historical_physical_profile_256.json` preserves the complete caption-stratified data. Its associated historical paired bootstrap is explicitly panel-sampling uncertainty (247 motion-ID clusters), not a second generation or training seed. New paired intervals in `paired_vs_A.csv` use the 1024 sample panel and 959 unique IDs; they likewise measure panel uncertainty only.

## Reconstruction and generation quality

The 1024 panel summary suggests B preserves reconstruction-oriented motion shape while modestly moving it toward the reference: root-relative joint RMSE is 0.137 m vs 0.139 m for A, and bone-length-against-reference RMSE is 16.47 mm vs 16.51 mm. Average within-motion bone-length SD is 5.24 mm vs 5.39 mm. These are small changes; they do not establish fixed bone lengths. C/D further reduce ROM and articulation, with D the lowest.

Existing text/generation-quality diagnostics are available at both sample partitions (the 768 extension was evaluated separately, so these scores are not a pooled 1024 metric):

| Arm | 256 FID diag | 256 R@1/2/3 | 768 extension FID diag | 768 extension R@1/2/3 |
|---|---:|---|---:|---|
| 48k EMA | 0.810 | .770/.953/.980 | 0.692 | .725/.895/.949 |
| A control | 1.205 | .773/.926/.957 | 1.089 | .695/.880/.944 |
| B r=0.1 | 1.195 | .758/.922/.957 | 1.217 | .710/.889/.954 |
| C r=0.3 | 1.501 | .754/.887/.949 | 1.492 | .719/.880/.944 |
| D r=1.0 | 2.167 | .754/.902/.961 | 2.236 | .702/.878/.943 |

These are development diagnostics (CFG 4.5, DDIM 18, one generated panel per arm), not standard benchmark FID or multi-seed estimates. B is approximately tied with A on the original panel; extension FID is somewhat worse but R-Precision is slightly higher. C/D have worse FID, especially D. Matching distance, diversity and CLIP alignment are in `generation_quality.json`.

## Matched motion videos

Each video shows validation reference, A control and a physics arm in synchronized full-body and foot-detail panels. Foot views explicitly connect ankle ○ to toe ▲. They are actual saved diffusion outputs, not AE reconstructions.

- [B vs A — motion M007353](results/mature_pretrained_audit/animations/B_id_M007353.mp4)
- [B vs A — motion M009433](results/mature_pretrained_audit/animations/B_id_M009433.mp4)
- [C vs A — motion M013763](results/mature_pretrained_audit/animations/C_id_M013763.mp4)
- [D vs A — motion M012187](results/mature_pretrained_audit/animations/D_id_M012187.mp4)

The matching captions and camera/frame settings are recorded in `animations/manifest.json`.

## Conclusion

The key retrospective correction is that the weak arm should not have been rejected solely because its average velocities were lower. Compared with the validation references, B appears to reduce some excess path/joint movement, materially reduce penetration, and make only a modest reduction in swing/root measures. It is not a demonstrated “no-cost” improvement: the measured reductions include sustained movement, and source persistent sticking remains about twice the reference speed. The evidence supports revisiting B as a candidate, not declaring it satisfactory without a controlled generation-seed evaluation and phase-aware contact analysis.

C is mixed: whole-body speed is close to the reference, while root travel and displacement are lower. D shows broad movement damping and lower text FID. No old report should describe all three arms with one “motion suppression” label. The current evidence can distinguish likely weak-arm usefulness from strong-arm damping, but cannot recover the missing historical checkpoint weights/noise seeds or tell whether the residual foot-speed mismatch is caused by contact inference, foot geometry, or phase-misaligned masks.

## Files

- `results/mature_pretrained_audit/per_motion_metrics.csv`: generated and reference per-motion values.
- `results/mature_pretrained_audit/arm_summary.csv`: means, medians and percentiles.
- `results/mature_pretrained_audit/paired_vs_A.csv`: paired cluster bootstrap differences and intervals.
- `results/mature_pretrained_audit/historical_physical_profile_256.json`: extracted geometry-aware source metrics.
- `results/mature_pretrained_audit/generation_quality.json`: saved FID, R-Precision, matching distance, diversity and CLIP profiles.
- `results/mature_pretrained_audit/config.json`: inputs, normalization, panel alignment and metric definitions.
- `results/mature_pretrained_audit/physical_metric_distributions.png` and `animations/`: plots and videos.
