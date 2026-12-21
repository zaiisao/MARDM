# Corrected canonical training

## Outcome

Stopped after 50 physics updates. The corrected shared objective reduced fixed-plan sliding, but **did not preserve meaningful movement**. The raw model failed the sustained moving-source root and swing gates at updates 25 and 50. No checkpoint was accepted as a motion-preserving physics improvement. The 100–1,000 physics milestones and reserved confirmation were not run.

## Protocol and provenance

The initial generator was the trained direct-only profile (original step-10,000 EMA plus step-2,000 direct projection), not the suppressed historical physics checkpoint. The AE, Arm C contact model and SMPL geometry stayed frozen. The opt-in shared-prediction objective and length-aware CanonicalAdapter were selected. Reconstruction-only adaptation ran for 100 updates. Its raw moving root and swing speeds were 1.022 and 1.034 times initialization, so the 100-update checkpoint became the physics comparator. No 250-update reconstruction extension was needed.

Physics used fresh AdamW, learning rate 2e-5, betas 0.9/0.99, zero weight decay, clipping at 1 and EMA 0.999. The shared regularizer uses grounded height, flat pitch, sticking velocity and unilateral penetration. It omits sliding/free velocity, fixed airborne height and non-flat pitch targets. This regularizer is not an ELBO. The eight-batch training-mode calibration gave 0.0001436536, within a factor of two of the supplied 0.00012855339414233533; the supplied coefficient was retained. See [calibration](calibration.json), [configuration](config.json), [checkpoint hashes](checkpoints.jsonl), and [training log](results/train_log.jsonl).

Native generation used 48 fixed source plans, CFG 1, 18 MAR iterations, 50 DDPM steps, matched random streams and corrected decoding. Metrics are source means, with 10,000 paired source bootstrap replicates. Moving-caption screening uses 32 sources, with 31 available for swing and 30 for sticking. Contact events compare geometry-derived grounding against prescribed plans and are not independent contact truth. Intervals describe this exposed panel and matched draws, not variation across training runs. See [paired summaries](paired_summary.json) and per-source compressed JSON files under results/.

## Native generation, raw physics 50 versus raw reconstruction 100

| Moving-source metric | Baseline | Physics 50 | Paired change, 95% CI | n |
|---|---:|---:|---:|---:|
| Root speed, m/s | 0.4415 | 0.3235 | -0.1181 [-0.2376, -0.0430] | 32 |
| Root travel, m | 2.1813 | 1.6383 | -0.5430 [-0.8432, -0.3037] | 32 |
| Swing speed, m/s | 1.1498 | 0.9093 | -0.2405 [-0.3917, -0.1118] | 31 |
| Body speed, m/s | 0.5865 | 0.4673 | -0.1192 [-0.2341, -0.0459] | 32 |
| Sticking speed, cm/s | 26.7205 | 14.5583 | -12.1623 [-25.6447, -3.9061] | 30 |
| Episode drift, cm | 16.3949 | 8.1531 | -8.2418 [-18.9073, -1.4400] | 30 |
| Event F1 | 0.2183 | 0.1714 | -0.0469 [-0.0957, -0.0008] | 31 |
| Event error, s | 0.3999 | 0.4045 | +0.0045 [-0.0251, +0.0293] | 31 |
| Penetration, cm | 0.4805 | 0.1951 | -0.2853 [-0.3575, -0.2182] | 32 |
| Text cosine | 0.5623 | 0.5230 | -0.0393 [-0.0853, +0.0016] | 32 |

At physics 25, moving root and swing speed ratios were 0.749 and 0.808. At 50 they were 0.733 and 0.791. Both exceed the 10% reduction warning in the wrong direction at consecutive evaluations. On all 48 sources, raw sticking speed fell from 24.74 to 12.20 cm/s (paired -12.54, CI [-23.90, -4.19], n=46), drift from 16.02 to 7.82 cm, and penetration from 0.582 to 0.238 cm. Event F1 fell from 0.191 to 0.151 (n=38). The raw checkpoint clears the sliding target but fails movement preservation. Reduced sliding accompanies substantial global movement reduction and worse event F1. Improved coordination independent of suppression has not been demonstrated.

EMA at 50 remained near baseline on moving sources, with root and swing ratios 0.975 and 0.974 and sticking ratio 0.976. It neither conceals the raw failure nor meets the 20% sticking target. No EMA promotion was made.

## Proxy and optimizer evidence

Fixed-plan, matched-noise validation batch means at reconstruction 100 and raw physics 50 respectively were reconstruction 0.006744 and 0.006695, height 0.4233 and 0.3564, pitch 0.5256 and 0.3575, velocity 6.7625 and 5.7815, penetration 0.5824 and 0.3459. These are shared-prediction proxy measurements, not full native generation. See results/*_fixed_proxy.json.

At the first physics update the negative native gradient had a positive local derivative for root speed squared (+0.00227), while the negative physical gradient had a negative derivative (-25.50, unweighted). The actual AdamW displacement predicted a local root change of -0.00519 and body-speed-squared change of -0.00484. At update 25 the corresponding actual linear predictions were -0.00124 and -0.00221. At update 50 they were +0.00077 and -0.00691. These are local linearizations on training batches, not measured rollout changes. The physical direction favored lower root speed at all three sampled steps. Native directions were not uniformly protective across metrics and batches. AdamW, clipping and nonlinear generation prevent identifying a unique causal share from these probes. Full norms, cosine, directional probes and actual update norms are in results/train_log.jsonl.

## Physical residual distributions

The plots in figures/ compare fixed-plan generated residuals with frozen observation curves. The standardized stick-velocity SD fell from 10.93 to 6.38 and nominal 95% coverage rose from 0.74 to 0.81. Flat-pitch standardized SD fell from 1.81 to 0.88 and coverage rose from 0.89 to 0.96. Air-height coverage fell from 0.75 to 0.69. These are pooled scalar summaries; velocity components are not independent samples. Per-source summaries and bootstrap intervals are in results/distributions/. The observation likelihood is a virtual measurement model, not a guarantee that generated marginals should equal its curves. No distributions were refitted.

## Artifacts and limitations

The raw/EMA checkpoint pairs and optimizer state are on server storage at /disk1/jaehoon/canonical_corrected_training_20261221. Checkpoints are listed with SHA-256 in checkpoints.jsonl. Representative matched animations are indexed in animations.json when available. Training and evaluation scripts are in this directory. Source-level comparisons are development evidence from one training trajectory. No held-out confirmation was justified after the stopping gate failed. Further training was not launched.
