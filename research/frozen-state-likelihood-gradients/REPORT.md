# Frozen state-dependent likelihood audit

## Findings

The revised AIR-height term supplies the missing *local decoded-motion* signal: on most saved AIR frames, descent under P1 raises both the selected AIR pad and the minimum of the three support-landmark heights. It does not establish a useful generator update. Through the actual 18×50 DDPM/MAR rollout, the AIR-only gradient was small relative to P0 at the trainable conditioning parameters (median 0.29–0.48% at update 1,000 and 0.28–0.39% at update 2,000 for A/B; substantially smaller for C/D), and its direction was often opposed to P0. The frozen-model experiment therefore demonstrates connectivity and a correct local AIR signal, but not improved physical execution after training.

P2/P3 are not uniformly more selective. Their zero-centered SLIDE and FREE velocity factors can contribute new motion pressure, while P2 often weakens the AIR-clearance direction seen under P1. In the saved panel, root-travel descent derivatives were negative on 91–94% of rows at update 2,000 for all arms, and P0 already favored lower STICK RMS on every row. The likelihood additions should not be recommended as a training change from these diagnostics alone.

| Question | Evidence classification | Result |
|---|---|---|
| Missing AIR likelihood factor? | Demonstrated | P0 has no calibrated positive AIR-height residual; P1 adds it at the state-selected pad. |
| Does AIR supervision raise the whole support? | Supported but incomplete | On saved generated motions, P1 descent raises mean minimum support clearance on 95%, 96%, 54%, 90% of AIR-foot rows for A/B/C/D at update 2,000; it raises pad height on 95%, 96%, 54%, 89%. This is a local derivative, not a finite update. |
| Does it reach the generator? | Demonstrated, with small scale | Full differentiable sampler gradients reach trained conditioning parameters. At the generated-motion endpoint, AIR/P0 median norm ratios are 0.39%, 0.39%, 0.080%, 0.28% for A/B/C/D at update 2,000. |
| Is AIR aligned with P0? | Supported but incomplete | Median AIR/P0 cosine is −0.40, −0.33, −0.11, −0.092 at update 2,000 (12 AIR-containing plan/seed pairs; wide per-case variation). |
| Do non-flat pitch and SLIDE/FREE factors help? | Inconclusive | P2/P3 add those factors, but their total decoded-motion directions mix components and are not consistently more AIR-selective. P2's zero-centered SLIDE/FREE distributions also penalize motion by definition. |
| Does penetration help? | Inconclusive | P3 differs from P2 as expected and often increases the AIR-clearance direction; it also retains the old penetration correction. No motion-quality finite-step result was measured. |
| Does dual conditioning or paired supervision rescue AIR influence? | Contradicted for this gradient-scale claim | B's AIR gradient is not larger than A's in a stable way; C/D have smaller relative gradients. This is not a test of retraining with P1–P3. |
| Do clipping/AdamW erase AIR? | No, but they keep the effect small | In disposable native-step replays, AIR alone changed the hypothetical AdamW update by a median 0.12–0.22% for A/B and 0.001–0.005% for C/D. |
| Was harmful motion suppression established? | Inconclusive | The local direction often favors less root travel and less STICK movement; there is no optimizer step or trained P1–P3 outcome here. |

## Objective definitions and weighting

- **P0:** exact current `models.physical_likelihood.physical_nll` value and gradient.
- **P1:** P0 plus calibrated Gaussian AIR height at the observation model's state-selected pad, with `air_height_mean` and `air_height_sd`.
- **P2:** P0 with its penetration term removed, plus AIR height, non-flat pitch, and zero-centered SLIDE/FREE horizontal support velocity. STICK continues to use the current factor.
- **P3:** P2 plus the existing penetration term.

The support height used by the AIR likelihood is the selected pad height. The evaluation clearance is independently the minimum Y coordinate among heel, pad and toe tip. No AIR height term was evaluated as a minimum-landmark substitute. There is no vertical-velocity term, nonzero slide target, clearance hinge or added coefficient.

Calibrated scales loaded from the frozen posterior matched the recorded values exactly: AIR mean/SD `0.1267211437/0.0780551732 m`, contact height SD `0.0202876180 m`, flat pitch SD `0.0940244198 rad`, non-flat pitch mean/SD `−0.5634639263/0.3225632300 rad`, and STICK/SLIDE/FREE horizontal speed SDs `0.0326435044/0.2092227787/0.6380796432 m/s`. `c_PIDM=0.0003890523122530724`. Native training replays use each selected diffusion timestep's clipped posterior variance. Completed-generation replays use the previously established effective variance `0.01416739659238634`; this is kept separate from native training weighting. These residual comparisons do not reproduce an exact full ELBO.

## Provenance and fixed conditions

The eight evaluated raw adapter checkpoints were `/disk2/janine/mardm_four_arm_contact_conditioning/arm_{A-D}/checkpoint_{1000,2000}.pt`. Their hashes are in `provenance.json`; shared initialization SHA-256 is `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`. Frozen AE SHA-256 is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; posterior SHA-256 is `d3ad55d42fc491ee0ae9a4147f49edbbece3b62d2ac681bb2c0266b59350b434`. Mean/std hashes are recorded in `provenance.json`. Checkpoints loaded only the exact expected trainable adapter tensors; all other missing keys correspond to intentionally frozen shared weights, and no unexpected keys were accepted. Saved optimizer moments were present for all eight checkpoints.

The native replay used the same 16 source examples, contact paths, text, masks, noise, paired examples and timesteps `0, 1, 12, 24, 40, 49` across objectives and arms. C/D retained their original paired-difference baseline; A/B used reconstruction-only baseline. P0–P3 gradients were computed independently without stale `.grad` accumulation. AdamW counterfactuals used disposable copies of saved moments, groups, weight decay, bias correction, learning rate and global clipping; no checkpoint or optimizer state was stepped or saved.

The full-generation replay covered nine predeclared plans (`01_stand`, early/late left/right lifts, left/right slide, left-first alternating support, left-first walk) and seeds `2026122901`, `2026122902` for every checkpoint. It used the native 18-round MAR and 50-step stochastic DDPM sampler, CFG=1, temperature=1, with activation checkpointing. Paired replay matched the stored normalized native motion and world motion exactly: maximum absolute discrepancy was `0` for all 144 plan/seed/checkpoint replays. The separate saved-array analysis covered all 16 plans, all eight seeds, and every arm/update (128 motions and 256 foot rows per arm/update).

## Numerical checks

All reported saved native motion normalized/denormalized recovery checks and support geometry checks passed. Horizontal translation changed minimum support clearance by at most `1.49e−8 m`; adding `0.1 m` vertically changed it by `0.1 m` within `7.45e−9 m`; left/right swapping and three-landmark minimum checks passed. P0 matched production `physical_nll` in value and gradient exactly on the sanity sample. Padding contributed zero non-flat-pitch gradient. A decoded 67D P3 directional finite difference had relative error `8.45e−5`.

The final sanity sample's decoded-motion P3 gradient norm was `87.83` and finite/nonzero. Its value is sample-specific, not an aggregate.

For the frozen AE latent-input directional finite difference, autograd connectivity was finite and nonzero (latent gradient L2 `70.66`), but central-difference estimates did not converge: relative errors ranged from 1.3–1.5% at epsilons 0.01/0.003 to 31% at 0.001 and worse at smaller values. This check is therefore **not verified by finite differences**; likely numerical sensitivity/decoder precision prevents a reliable small-step comparison in this sample. It is not used to claim quantitative AE gradient fidelity. The full rollout replay's autograd graph remained connected and finite for each objective.

At the AIR residual's selected pad, the synthetic height gradient is upward below the calibrated AIR mean and reverses above it (`−20.80` at the floor, `+8.21` at mean+0.05 m under the chosen signed residual). Same horizontal velocity residual gives SLIDE/STICK precision ratio `0.02434` and FREE/STICK ratio `0.00262`. These are consequences of the supplied SDs, not tunable findings.

## Native training-path gradients and disposable AdamW updates

Across the six timestep strata, median `||g_P0|| / ||g_arm baseline||` was about 0.088–0.091 for A/B, 0.0068–0.0077 for C, and 0.00037–0.00331 for D. Median AIR-only gradient relative to the arm baseline was:

| Arm | Update 1,000 | Update 2,000 |
|---|---:|---:|
| A | 0.356% | 0.377% |
| B | 0.314% | 0.367% |
| C | 0.0099% | 0.0115% |
| D | 0.0049% | 0.0030% |

The median relative difference in hypothetical AdamW parameter update caused by AIR alone was A `0.216%/0.203%`, B `0.123%/0.153%`, C `0.0045%/0.0045%`, and D `0.0015%/0.0013%` at updates 1,000/2,000. For complete P3 versus the arm baseline, corresponding median update differences were A `5.72%/5.41%`, B `3.55%/4.24%`, C `0.234%/0.228%`, D `0.092%/0.038%`. Those P3 differences combine AIR, pitch, velocity and penetration-accounting changes; they must not be attributed to AIR alone. Results vary strongly by timestep, especially between low and high noise; the per-timestep records are authoritative. Gradient clipping did not universally erase AIR, but the optimizer-aware effects remain small for C/D.

At the trainable-parameter level, median `||g_P1−g_P0||/||g_P0||` across the six timesteps was A `2.78%/2.94%`, B `2.81%/3.19%`, C `1.36%/1.43%`, D `1.77%/2.50%` at updates 1,000/2,000. The corresponding P2−P0 ratios were A `24.0%/24.5%`, B `25.3%/27.6%`, C `10.2%/10.1%`, D `22.7%/38.0%`; P3−P0 ratios were A `18.7%/19.3%`, B `19.3%/22.5%`, C `9.78%/9.67%`, D `19.3%/32.2%`. These are gradient-difference magnitudes, not directional evidence. The native fixed draw has only 16 training sources and one fixed stochastic realization; it is not a population confidence interval or a replicate across training seeds. Timestep zero uses the library's clipped posterior variance branch, with no zero-variance KL extrapolation.

The native fixed draw has only 16 training sources and one fixed stochastic realization. It is a controlled path replay, not a population confidence interval or a replicate across training seeds. At timestep zero the library's clipped posterior variance branch was used; no zero-variance KL extrapolation was introduced.

## Saved generated-motion directions

The AIR directional derivative was measured both for selected pad height and minimum three-landmark clearance over prescribed AIR frames. At update 2,000, positive descent derivatives (height rises) occurred for minimum clearance / pad height on:

| Arm | Minimum clearance | Selected pad height |
|---|---:|---:|
| A | P0 96.4%, P1 94.6%, P2 99.1%, P3 99.1% | P0 97.3%, P1 94.6%, P2 92.0%, P3 93.8% |
| B | P0 100%, P1 96.4%, P2 99.1%, P3 99.1% | P0 97.3%, P1 96.4%, P2 90.2%, P3 94.6% |
| C | P0 72.3%, P1 53.6%, P2 72.3%, P3 73.2% | P0 71.4%, P1 54.5%, P2 43.8%, P3 44.6% |
| D | P0 95.5%, P1 90.2%, P2 95.5%, P3 97.3% | P0 93.8%, P1 89.3%, P2 84.8%, P3 89.3% |

There were 112 AIR-foot rows per arm/update. These are paired plan/seed/foot observations of local raw-gradient directional derivatives, not independent source motions. P0 already points toward increasing AIR clearance on most rows, primarily because the full current objective includes other contact and penetration effects. The added P1 term does not guarantee a larger total-objective clearance derivative: P1 can oppose P0, most visibly for C. More positive derivatives under P2/P3 do not establish better executed lifts.

For update 2,000, P0/P1/P2/P3 descent lowered STICK support RMS on 100% of rows in all arms; P0 already does this, and the additional factors changed median derivative only modestly. SLIDE support RMS increased under P2 on 37.5%, 33.3%, 70.8%, and 54.2% of available A/B/C/D rows, respectively. Thus the complete objective does not produce a uniform sliding response; its gradient combines state-specific velocity, height, pitch and penetration factors. Root-travel descent derivatives were negative on 93.8%, 91.4%, 93.0%, and 90.6% of rows for A/B/C/D under P0 (nearly unchanged for P1–P3). This is a local preference around existing outputs, not proof that a finite update would suppress locomotion.

At update 1,000, full-rollout conditioning-parameter median AIR/P0 norm ratios were A `0.288%`, B `0.478%`, C `0.060%`, D `0.287%`; at update 2,000 they were A `0.392%`, B `0.385%`, C `0.080%`, D `0.280%`. Median AIR/P0 cosine at update 2,000 was A `−0.396`, B `−0.335`, C `−0.107`, D `−0.092`; at update 1,000 it was A `−0.036`, B `−0.140`, C `−0.088`, D `−0.531`. This shift and the wide quartiles argue against a single stable alignment claim. AIR/P0 is based on 12 AIR-containing plan/seed pairs (the stand cases have no AIR). There are two seeds and one checkpoint per arm/update; no source-bootstrap inference is warranted.

## Interpretation and limits

1. **Missing AIR supervision is real:** P0 has no calibrated AIR target. P1 has the right state-specific local term and finite gradient.
2. **Gradient reach is not usability:** the AIR term reaches adapter parameters through the complete sampled MAR/DDPM rollout, but is a small addition and often partly opposed to P0. Native AdamW replays preserve only a small AIR-only increment, particularly for paired-supervision arms C/D.
3. **Full revised residual is not automatically selective:** P2/P3 add plausible calibrated factors, but their zero-centered SLIDE/FREE terms necessarily favor less horizontal motion for those classes. Mixed total gradients sometimes increase SLIDE RMS; root-travel directions are commonly negative already under P0.
4. **Arm comparison is diagnostic, not a retraining result:** C has lower relative AIR gradient and inconsistent AIR-clearance direction, while D has an AIR gradient more visible than C in the generated replay. This does not show that dual conditioning is superior or that any objective would improve physical execution after training.
5. **No generator outcome was updated:** all optimizer results are disposable hypothetical next-step calculations. There are no P1/P2/P3-trained checkpoints, no finite parameter perturbation evaluation, and no post-update contact or quality metrics.
6. **Remaining limitation:** the generated-motion replay records gradients for the actually trainable conditioning tensors, decoded motion, and latent input. Shared frozen diffusion/MAR backbone gradient decompositions are available in the native training-path replay, but were not separately materialized for each expensive full-generation condition. AE latent finite-difference validation was inconclusive as noted above.

The evidence supports a small, controlled follow-up only if separately authorized: compare a single revised objective under an explicitly controlled training experiment with matched controls and quality/contact evaluation. This audit alone does not justify choosing P1 versus P2/P3, a coefficient change, or launching that experiment. In particular, AIR-height's correct local derivative is necessary but not sufficient to resolve the large observed execution deficit.

## Reproduction

Run from repository root in the MARDM environment. All commands are diagnostics; no training update occurs.

```bash
python research/frozen-state-likelihood-gradients/run.py --mode sanity --device cuda:0
python research/frozen-state-likelihood-gradients/run.py --mode native --arm A --step 1000 --timesteps 0,1,12,24,40,49 --device cuda:0
python research/frozen-state-likelihood-gradients/run.py --mode saved --arm A --step 1000 --device cuda:0
python research/frozen-state-likelihood-gradients/run.py --mode generation --arm A --step 1000 --plans 01_stand,02_lift_left_early,03_lift_right_early,04_lift_left_late,05_lift_right_late,08_slide_left,09_slide_right,06_alternate_left_first,15_walk_left_first --seeds 2026122901,2026122902 --device cuda:0
```

Replace A/1000 with each of the eight arm/update pairs for the complete replay. `generation_summary.csv`, `native_summary.csv`, and `saved_panel_summary.csv` are compact summaries; per-condition CSVs preserve the individual records.
