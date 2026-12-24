# Retrospective motion audit: reduced velocity, intended movement and jitter

## Question and evidence boundary

A lower velocity score is not inherently a failure. It can indicate removal of reconstruction noise or unnecessary movement, or it can indicate suppression of intended motion. The evidence below separates root/path speed, direction and displacement, airborne movement, planted-foot stability, high-frequency residuals and jerk where the original reports expose them.

This audit combines two distinct studies already run on frozen outputs:

1. The paired Native, CAWD and Motion67 **autoencoder reconstruction** audit at 1k/2k/5k/10k over 128 primary and 45 secondary clips. Its full methods, absolute metrics, paired source bootstrap intervals, stratifications and limitations are in [`motion67_ae/DETAILED_OFFLINE_REPORT.md`](../motion67_ae/DETAILED_OFFLINE_REPORT.md).
2. The historical Native **MARDM physical-likelihood training** experiment, and the current Intrinsic Motion67 MARDM campaign through its saved 1k panels. Full source reports are [`human-rewrite-gradient-conflict/results/REPORT.md`](../human-rewrite-gradient-conflict/results/REPORT.md) and [`REPORT.md`](REPORT.md).

The requested diffusion-generated-motion decomposition is now available in [`GENERATED_MOTION_AUDIT.md`](GENERATED_MOTION_AUDIT.md). It measures the saved native and intrinsic update-1,000 control/physics world arrays directly and includes synchronized generated A/B videos. That new analysis should be used for claims about whether diffusion-generated velocity reductions are smoothing or motion loss; the AE-only videos later in this file do not answer that question.

There is no matched CAWD MARDM diffusion training arm in these artifacts. CAWD is included in the matched AE audit. Therefore the AE comparison cannot be treated as a CAWD diffusion result, and the physics-training comparison cannot isolate representation effects across three otherwise identical denoisers.

## Autoencoder comparison: Motion67 versus Native and CAWD

At 10k on the primary panel, Motion67's mean horizontal root speed is 0.308 m/s versus 0.308 m/s ground truth; signed speed bias is +0.031 cm/s and reconstructed/ground-truth speed ratio is 1.036. Its root travel is 2.382 m versus 2.381 m ground truth. The evidence does **not** support systematic root slowing or acceleration.

Motion67's 3D root-velocity RMSE is 2.698 cm/s (Native 4.663, CAWD 1.718), and its horizontal RMSE is 3.108 cm/s (Native 4.891, CAWD 1.853). Direction error is 6.668 degrees (Native 10.153, CAWD 4.807); endpoint displacement-vector error is 12.669 cm (Native 16.365, CAWD 7.419). Thus the regression versus CAWD is primarily a temporal/directional and accumulated trajectory-accuracy issue, not a mean speed loss. The paired Motion67-minus-CAWD horizontal RMSE interval is +0.894 to +1.746 cm/s; the direction-error interval is +1.234 to +2.484 degrees.

The evidence for a jitter explanation is mixed. High-frequency root-velocity residual RMS is 1.512 cm/s for Motion67 versus 1.337 for CAWD, with paired difference interval −0.049 to +0.607 cm/s: no clear Motion67-versus-CAWD jitter increase. Motion67 is lower than Native by 0.599 cm/s (paired interval −1.332 to −0.213). So Motion67 removes some Native high-frequency error but does not outperform CAWD on directional fidelity or establish a jitter advantage over CAWD.

All representations use identical GT plant windows. Motion67 improves planted support speed RMS to 0.033 cm/s (Native 0.059, CAWD 0.041), contact-window displacement to 0.776 cm (1.391, 1.011), and planted-foot jitter to 0.927 mm (1.594, 1.119). Against CAWD, paired improvements are 0.008 cm/s in planted RMS speed, 0.234 cm in displacement, and 0.193 mm in jitter, with intervals excluding zero. Those gains are real in this panel but small in absolute physical scale.

There is no corresponding airborne movement reduction: shared GT swing-mask foot speed is 1.463 m/s (CAWD 1.461), GT-height airborne speed is 2.016 m/s (CAWD 2.015), and average lift is 21.92 cm (CAWD 21.05). Root average speed and path length are also retained. This weighs against broad motion suppression in the AE reconstruction comparison. At the same time, Motion67 worsens root-relative joint RMSE (2.046 versus 0.896 cm), bone-length RMSE (7.61 versus 6.04 mm), and bone temporal variation (5.82 versus 4.74 mm) relative to CAWD, with regression concentrated in hips, knees and elbows. Its physical gains are not cost-free: pose/skeletal fidelity and root direction/endpoint accuracy are worse.

The frozen-decoder optimization audit offers supporting but limited evidence: in four selected clips, sticking can be reduced while root travel stays near baseline and airborne speed remains around 2.0–2.1 m/s. Reconstruction and bone errors increase, especially under pure sticking optimization. This is a small local feasibility audit, not proof about generated motion or unseen clips.

## Native MARDM physical training

At update 1,000 in the historical Native experiment, `c_PIDM=0.01` reduced sticking speed by 46.1%, root travel by 43.2%, joint speed by 32.9%, and swing speed by 26.4% versus the reconstruction-only control. Jerk also fell by about 30% (188.84 to 131.57 m/s³), so some high-frequency/abrupt motion was removed. But the simultaneous large root travel and swing reductions mean that the data do not support interpreting the full velocity reduction as desirable jitter cleanup. The c=0.0001 arm at update 1,000 preserved root and swing speeds but did not reduce sticking; this illustrates that preserving movement alone does not establish a useful anti-slip effect. The native physics arms also encountered nonfinite decoder outputs at updates 759 and 1043 in the historical attempts.

These are generated-panel summary metrics from one initialization and eight prompts. Jerk is a broad smoothness proxy, not a direct classifier of unnecessary motion. Neither these summary values nor gradient cosine alone identify which individual movement was semantically intended. Review matched motion clips and prompt-level rows in the historical report/videos.

## Intrinsic Motion67 MARDM through update 1,000

On its expanded 32-prompt panel, `c_PIDM=0.001` reduced sticking by 47.4%, root travel by 32.2%, swing speed by 45.1%, and whole-body speed by 38.7% versus the intrinsic reconstruction-only control. Mean penetration improved by 80.7%. This remains a large coupled movement reduction; because no intrinsic jerk/jitter metric was saved for this panel, the size of its desirable smoothness contribution is unknown.

At `c_PIDM=0.01`, sticking fell 8.6%, root travel 0.4%, swing speed 5.2%, and whole-body speed 1.4%; penetration worsened by 45.2%. This preserves most movement but provides modest sticking improvement and a ground-contact cost. Prompt-level paired intervals and absolute values are in `results/update1000/paired_prompt_differences.csv`.

The control's penetration at update 1,000 is unusually high, so the `c=0.001` penetration reduction should not be generalized as robust grounding improvement. The campaign was interrupted after the 2k control and 1k physics checkpoints. There is no later convergence evidence.

## Synchronized visual comparisons

The four existing 20 fps MP4s show Ground Truth, Native, CAWD and Motion67 in synchronized columns with matched camera/ground plane and a foot close-up. They are linked below; selection values and exact render settings are in the animation manifest.

- [Largest planted-foot stability gain, motion 001401](../motion67_ae/results/offline/animations/largest_planted_speed_gain_001401.mp4)
- [Largest horizontal root-velocity regression, motion 010288](../motion67_ae/results/offline/animations/largest_root_velocity_regression_010288.mp4)
- [Largest skeletal regression, motion 010711](../motion67_ae/results/offline/animations/largest_bone_regression_010711.mp4)
- [Median paired case, motion 000139](../motion67_ae/results/offline/animations/median_paired_case_000139.mp4)

The strongest planted-speed example improves by only 0.0357 cm/s RMS; the largest root-regression example is +24.42 cm/s horizontal RMSE versus CAWD. These videos illustrate selected cases, not population estimates.

## Conclusion

**Observed:** The AE-level Motion67 foot-stability gain is not accompanied by lower average root speed, path length or airborne speed. Its regression versus CAWD instead appears in root direction/temporal accuracy and non-foot skeletal reconstruction. This is consistent with a localized contact improvement rather than global motion suppression, though these metrics cannot label semantic intent. In contrast, the historical Native MARDM `c=0.01` arm and intrinsic MARDM `c=0.001` arm both reduce sticking together with large locomotion/swing reductions. Lower jerk in the Native run suggests some smoothness improvement, but does not account for all the lost movement.

**Not established:** Which prompt-specific movement reductions are semantically undesirable; whether the MARDM arms' speed losses are partly denoising of unnecessary movement; whether intrinsic and native physical training differ causally due representation or optimization, since configurations/checkpoint progress and panels are not a full three-representation matched diffusion study; or whether the AE pose regressions improve generated motion. No matched CAWD diffusion arm or multi-seed comparisons exist.

The sensible interpretation is metric-specific: retain foot-speed/jitter gains as evidence of improved planted stability, while separately judging root direction, displacement, swing, skeletal fidelity and penetration. Do not label a velocity drop alone a failure, and do not call the large coupled MARDM reductions benign jitter cleanup without semantic/prompt-level review.
