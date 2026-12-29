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

## Frozen AdamW AIR-precision sweep (December 30)

The non-flat pitch masking defect was confirmed in the pre-fix native summary: `other_pitch_physics_grad_norm` was exactly zero in all 48 checkpoint/timestep rows. `foot_measurements` now receives the valid-frame mask, leaving P0's production flat-only path unchanged. Sanity checks show exact P0 value/gradient parity, exact P1 parity, zero padded-frame gradient, finite/nonzero non-flat pitch gradient on valid nondegenerate frames, finite-difference relative error `5.38e-5`, correct flat pitch gradients, and zero gradient for a genuine zero residual. Degenerate vertical geometry remains rejected. Correcting pitch changed P2/P3 trainable-gradient norms by median `+1.17%/+1.13%` versus the 0f6947f summary, with maximum relative norm changes `3.30%/3.38%`; P0/P1 norm differences stayed below `0.11%` (numerical replay variation). This is a norm comparison, not a claim that all gradient-vector components changed by those percentages.

Loaded AIR parameters were `mu=0.1267211437 m`, `sigma=0.0780551732 m`; contact-height SD was `0.0202876180 m`. Thus the equal-SD multiplier is `14.8027111`. For nonzero k, the reported SD is `sigma/sqrt(k)`; k=0 omits AIR. Gaussian NLLs include the changed normalization constant. Only generator-side AIR precision changes. That variance reduction is a changed probabilistic assumption, not a recalibration of observed AIR variability.

The full original native grid is 8 checkpoints × 6 timesteps × 3 families × 8 multipliers, each using an independent shadow AdamW update from the actual saved state. It uses original per-group settings and moments, preserves `None`-gradient semantics, and clips the combined gradient once. Repeated identical shadow inputs produced identical updates; saved optimizer fingerprints remained unchanged and original parameters changed by exactly zero. P1/k=1 and F1/k=0 identities were within `8.24e-5` relative gradient error; explicit k=10 AIR scaling error was `0.00143` absolute at the largest observed scale. The actual clipping multiplier was around `7.6e-4` because gradients are large relative to the global norm threshold, but remained nearly constant across k. The incremental k=10 update is therefore small after clipping and AdamW.

The independently accumulated P3−P2 minus penetration-gradient identity has maximum absolute residual norm `0.0165` and maximum relative residual `0.00482` of the penetration-gradient norm (median relative residual `0.00149`), consistent with float32 accumulation-order error; it was not suppressed or rounded away.

On the original 48-row panel, F1's one-step AdamW response made the original unscaled AIR objective decrease in 35/48 rows at k=0, 36/48 at k=1 and k=4, and 39/48 at k=10, equal-SD, 25 and 32; k=100 reached 40/48. Median predicted AIR-objective changes were `−3.15e-4` at k=0, `−4.59e-4` at k=10 and `−1.11e-3` at k=100. Increasing k improved this first-order AIR response monotonically in all 48 original rows, but did not make every row favorable. The median relative AdamW update difference from the same family at k=0 was `0.057%` at k=10, `0.084%` at equal-SD and `0.567%` at k=100. This shows that preconditioning/momentum can change the raw-gradient crossover: for B_2000/t40, raw F1 crossover was `30.73×` while the actual AdamW update already reduced AIR loss at k=1; at t49 raw was `7.03×` while k=0 was favorable. Across the original grid there were six cases where k=0 AdamW was favorable despite a positive raw crossover, and two cases where the raw crossover was negative but no tested AdamW multiplier was favorable.

The independent B_2000 F1 cosine checks against reconstruction at k=(1,4,10,25,100) were t12 `(0.999,0.999,0.998,0.997,0.976)`, t24 `(0.993,0.993,0.991,0.982,0.890)`, t40 `(0.992,0.991,0.988,0.978,0.852)`, and t49 `(0.903,0.897,0.881,0.829,0.463)`, matching the supplied rounded references. Raw-gradient crossover at t40/t49 was `30.73×/7.03×`, versus the supplied `30.72×/7.13×`; remaining differences are rounding and direct evaluation from saved tensors.

At k=10, F1/F2/F3 each improved AIR loss in 39/48 cases. Their median AIR changes were `−4.592e-4/−4.629e-4/−4.632e-4`; median incremental reconstruction changes relative to that family at k=0 were all about `+1.56e-4`. Reconstruction's total first-order change was positive in 10/48 rows for all three families, already the same count at k=0; there is no newly measurable count increase at k=10 under this binary sign summary. At k=100 the median incremental reconstruction change versus k=0 rose to `+6.28e-3`. At k=10 the total STICK, SLIDE and FREE component changes were positive in 16, 18 and 12/48 rows for F1 (F2/F3 were 16,18,11). These are first-order objective changes; the modest incremental AIR update is not a guarantee that executed contact motion improves.

The B_2000 prescribed-motion check can be reconstructed exactly from saved-array component-gradient linearity. Positive mean minimum-clearance derivatives for F1 occurred in `112/112, 108/112, 106/112, 106/112, 106/112, 104/112, 104/112, 104/112` rows at k=`0,1,4,10,14.8027,25,32,100`, reproducing the independent reference counts. Median derivative rises with k, while the fraction of positive motions falls; magnitude and success fraction are different summaries. This is a decoded-motion raw-gradient result, not a parameter-space AdamW perturbation.

Two additional deterministic matched batches (seeds 1 and 2) were run for A/B at both updates, plus one independent mixed-timestep batch for all eight checkpoints (seed 3, elementwise uniform draws from the 50-step schedule, fixed across families/multipliers). For the original batches, F1 k=10 improved AIR loss in 39/48 rows; mixed batches had 7/8 checkpoints favorable at each tested k, including k=0. On A/B, the mean k=10 AIR response over six strata changed sign across batch seeds for A1000, A2000, B1000 and B2000; examples include A1000 `−0.00151, +0.00109, −0.00042` and B2000 `−0.00331, +0.00194, −0.00163` for seeds 0/1/2. A single variance cannot be called robust from these three batches. Homogeneous-timestep updates were not averaged to form the mixed update; mixed rows use their own sampled time vector and optimizer replay.

The current evidence answers the decision questions narrowly:

- AIR precision strengthens its own parameter-space first-order objective response monotonically on the original panel, but AdamW and clipping make the incremental displacement small. The k=10 median update difference from k=0 is 0.057%; clipping does not eliminate the effect but strongly limits scale.
- AIR minimum-clearance derivatives improve in magnitude on the prescribed saved-array panel, with fewer positive rows at higher k. Actual finite parameter-update clearance, ankle/toe/lowest-landmark movement, threshold crossings, root/articulation changes, and post-update STICK/SLIDE motion were not evaluated. The expensive generation replay verified exact unperturbed replay and gradients, but did not yet apply native AdamW deltas under matched inference RNG. Therefore this sweep cannot answer whether finite AIR clearance improves, whether the foot rises versus rotates, or whether locomotion/jitter/skeletal distortion worsens.
- No single variance is supported across noise levels or batches. The timestep-stratified first-order AIR outcomes differ, and the extra A/B batches reverse signs. There is also no robust checkpoint-1000 versus checkpoint-2000 ordering. B versus A and D versus C comparisons do not establish a stable conditioning or paired-supervision advantage. F2/F3 are nearly indistinguishable from F1 in k=10 one-step AIR/reconstruction counts here; this does not establish revised residual superiority.
- No arbitrary degradation threshold was imposed. Under a strict sign count, reconstruction-harm cases remain 10/48 from k=0 through k=32 and k=100; the continuous median incremental reconstruction response grows from zero at k=0 to `+1.56e-4` at k=10 and `+6.28e-3` at k=100. These observations do not define a universal onset multiplier.
- The evidence supports at most a small controlled training decision experiment after the finite-update physical-motion response is measured; it does not justify changing calibrated variance or choosing k=10 now. The minimum intervention supported by these measurements is only the confirmed pitch bug fix. The calibrated sigma describes empirical variability, and a smaller generator sigma changes the likelihood assumption.

Compact sweep outputs are `variance_sweep.csv.gz`, `variance_sweep_summary.csv`, and `variance_crossover.csv`. `variance_tradeoff.png` plots the median AIR response and incremental reconstruction/STICK/SLIDE changes. The per-condition native CSVs preserve the full sweep rows. The unscaled component predictions use the same fixed reference gradients for every k.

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

## Finite AdamW motion perturbation — initial control milestone

The finite-update inference path now exports only disposable parameter displacements from the existing native mixed-timestep replay, maps them by the actual optimizer parameter order, applies each displacement to a temporary in-memory model, and restores the saved raw parameters exactly after each candidate. No checkpoint or optimizer state is modified. A pilot of B_2000 / standing / seed 2026122901 reproduced the archived native features and world joints exactly (maximum and mean absolute difference 0); parameter restoration error was 0. The saved exact replay rows are in `results/finite_update_replay_check.csv`.

The first walking decomposition uses the existing two fixed seeds for both walking plans. Under the untouched B_2000 checkpoint, per foot, the 300 persistent STICK edges comprised 181 grounded, 10 elevated, and 109 penetrating edges on the left, and 258 grounded, 6 elevated, and 36 penetrating edges on the right. These use the corrected minimum of the three support-point Y coordinates and the established 0.020287618041038513 m tolerance. The remaining 80 edges per foot were 56 persistent AIR and 24 mixed-boundary edges. In the STICK speed sum, grounded edges contributed 26.3% (left) / 37.7% (right) of each foot's all-edge speed sum; elevated STICK edges contributed 10.4% / 6.1%, and penetrating STICK edges 9.7% / 3.4%. This identifies substantial timing/grounding contamination in the raw walking STICK-speed aggregate while also leaving appreciable movement on geometrically grounded edges. Per-plan, per-seed sums and squared-speed sums are in `results/finite_update_walking_decomposition.csv`.

Reproduction (from repository root, MARDM environment):

```bash
python research/frozen-state-likelihood-gradients/run.py --mode native --arm B --step 2000 --mixed-timestep --batch-seed 3 --delta-dir /tmp/physmard-finite-deltas --device cuda:0
python research/frozen-state-likelihood-gradients/run.py --mode finite --arm B --step 2000 --delta-file /tmp/physmard-finite-deltas/B_2000_batch3.pt --candidates untouched,baseline,k0,k1,k4,k10,k_equal_sd,k25,k32,k100 --finite-out /tmp/physmard-finite-update --device cuda:0
```

This was the initial control milestone; the completed matched perturbed-panel comparisons follow below.

### Complete B_2000 panel, mixed-batch replicate 3 (intermediate result)

This is the first full B_2000 16-plan × 8-seed panel. It contains 128 matched generations per candidate, using the raw checkpoint `9dfd71bf0ecc820dc528f1be867a6963341b083a12fed7d69fa8fa5c4dad975b`. The untouched replay and explicit zero-displacement replay each match archived native features and world joints exactly across all 128 motions (max/mean absolute difference 0); temporary parameter restoration is also exact. This section records the first completed gradient-batch replicate. It is superseded as an aggregate estimate by the three-batch analysis in the final section below.

| Candidate | AIR min-clearance mean | AIR frames above 2.03 cm | STICK support RMS | SLIDE support mean | Root path length |
|---|---:|---:|---:|---:|---:|
| Untouched | 3.922 mm | 13.90% | 39.939 cm/s | 28.973 cm/s | 67.882 cm |
| Baseline update | 4.746 mm | 15.12% | 40.279 cm/s | 29.213 cm/s | 68.169 cm |
| F1 k=0 | 4.743 mm | 15.12% | 40.276 cm/s | 29.210 cm/s | 68.164 cm |
| F1 k=1 | 4.744 mm | 15.07% | 40.276 cm/s | 29.210 cm/s | 68.164 cm |
| F1 k=10 | 4.747 mm | 15.07% | 40.277 cm/s | 29.210 cm/s | 68.166 cm |
| F1 k=32 | 4.751 mm | 15.07% | 40.278 cm/s | 29.214 cm/s | 68.169 cm |
| F1 k=100 | 4.763 mm | 15.18% | 40.285 cm/s | 29.220 cm/s | 68.179 cm |

The corrected AIR metric is the minimum Y over heel, pad and toe-tip. At k=100, the selected AIR pad mean was 28.926 mm, but whole-foot minimum clearance was only 4.763 mm and just 15.18% of prescribed AIR frames exceeded the 20.2876 mm grounding tolerance. Thus the small pad-height increase did not lift the whole foot for most frames. Relative target-minus-opposite clearance on unilateral AIR/opposite-STICK windows was 16.053 mm at k=100; the opposite foot remained geometrically grounded in 70.1% of those frames. Neither value indicates reliable execution.

Paired k=100 minus k=0 differences over plan-seed conditions (source unit = plan × seed; 20,000 bootstrap draws) were: minimum whole-foot AIR clearance `+19.2 μm` (95% CI `+11.2 to +29.7 μm`, 72 pairs); fraction above tolerance `+0.043 percentage points` (CI `0 to +0.130`, 72); target-minus-opposite clearance `+6.6 μm` (CI `−1.3 to +16.7 μm`, 64); STICK RMS `+0.0069 cm/s` (CI `+0.0051 to +0.0088`, 128); SLIDE mean speed `+0.0106 cm/s` (CI `+0.0068 to +0.0145`, 24); root path length `+0.0147 cm` (CI `+0.0107 to +0.0192`, 128). These changes are numerically detectable in this fixed panel but physically very small; the velocity changes are in the wrong direction for improved sticking and do not preserve sliding more selectively.

Matched left/right height comparisons show that the frozen checkpoint already favors the instructed side modestly: early-lift own-minus-alternative minimum clearance averaged 9.0 mm left and 8.9 mm right over eight seeds; late lift medians were 7.9 mm left and 9.6 mm right. One late-left outlier inflates its mean to 37.0 mm. k=100 changed these effects by less than about 0.5 mm in the mean and did not establish an AIR-specific improvement beyond k=0. This side response is present before the hypothetical AIR update.

Compact per-foot rows, paired effects, lift-side comparisons and all walking edge sums/squared-speed sums are in `results/finite_update_per_motion.csv.gz`, `results/finite_update_paired_effects.csv`, `results/finite_update_lift_laterality.csv`, and `results/finite_update_walking_decomposition.csv`. The full motion arrays remain under `/tmp/physmard-full-B-b3-*` on the server.

### B_2000 mixed-batch replicate 1 (completed follow-up)

Batch 1 covers the same 16 plans × 8 seeds. Its standalone measurements are retained for traceability; see the final three-batch aggregation below. Its untouched replay has zero native-feature and world-joint discrepancy against the archived panel, and the temporary parameter restore error is zero. The complete per-foot and walking-edge records are in `results/finite_update_B2000_batch1_per_motion.csv.gz` and `results/finite_update_B2000_batch1_walking_decomposition.csv.gz`; its candidate summary is in `results/finite_update_B2000_batch1_summary.csv`.

The k=100 minus k=0 direction differs from batch 3. In batch 1, minimum whole-foot AIR clearance changed by `−8.5 μm` (plan-seed paired source bootstrap 95% CI `−16.2 to −2.3 μm`; 72 paired plan-seed conditions), while the share above the 2.0288 cm tolerance did not change. STICK RMS changed by `−0.00364 cm/s` (CI `−0.00504 to −0.00234`, 128 pairs), SLIDE speed by `−0.00424 cm/s` (CI `−0.00666 to −0.00203`, 24 pairs), root path by `−0.00778 cm` (CI `−0.01026 to −0.00544`, 128 pairs), and root-relative joint speed by `−0.00133 cm/s` (CI `−0.00168 to −0.00097`, 128 pairs). These are very small changes and the clearance direction is opposite to batch 3. This cross-batch sign difference is evidence against a stable, useful one-step lift response; the estimates remain conditional on one saved checkpoint and this fixed plan/seed panel.

### Final B_2000 and matched-checkpoint finite generation results

The three B_2000 mixed-timestep batches are complete. Each candidate used the full 16-plan × 8-seed panel (128 generations); the saved per-foot table contains 8,448 rows across three batches and 11 candidates. Untouched and explicit-zero candidates reproduce the archived native features and world joints exactly in every batch, and parameter restoration has zero error. `finite_update_B2000_all_batches_per_motion.csv.gz` and `finite_update_B2000_all_batches_walking_decomposition.csv.gz` retain the measurements; candidate summaries and paired intervals are in `finite_update_summary.csv` and `finite_update_paired_effects.csv`.

The k=100 minus k=0 minimum whole-foot AIR-clearance effects were `−8.5 μm` in batch 1, `+3.0 μm` in batch 2, and `+19.2 μm` in batch 3. Averaging the three matched-batch effects within each plan-seed condition gives `+4.7 μm` (72 plan-seed conditions; paired bootstrap 95% CI `+2.6 to +7.0 μm`). This small average hides a sign change across training batches. The fraction of AIR frames above the `0.020287618041038513 m` grounding tolerance changed by `+0.014 percentage points` (CI `0 to +0.043 pp`) after averaging batches; it was unchanged in batches 1 and 2 and increased by only `0.043 pp` in batch 3. The paired target-minus-opposite clearance change was `+1.4 μm` (64 pairs; CI `−0.9 to +3.8 μm`). Thus the full foot does not show a robust, meaningful lift response.

At k=100 versus k=0, the averaged-batch paired changes were also small: STICK support RMS `+0.00148 cm/s` (128 pairs; CI `+0.00083 to +0.00215`), SLIDE support speed `+0.00219 cm/s` (24; CI `+0.00048 to +0.00400`), root travel `+0.00347 cm` (128; CI `+0.00214 to +0.00499`), and root-relative joint speed `+0.000328 cm/s` (128; CI `+0.000115 to +0.000542`). These changes do not indicate more selective contact behavior: the STICK and SLIDE speeds both rise slightly, and the root travels slightly farther. They are far smaller than the existing motion variation and remain one-step counterfactuals, not evidence about convergence under training.

The untampered B_2000 full-panel mean AIR minimum clearance was `6.52 mm`; the baseline AdamW update without physics gave `6.95 mm`, while k=0 gave `6.95 mm`. The strongest candidate, k=100, gave `6.95 mm`. The baseline movement from untouched therefore comes from the baseline training-gradient/momentum update, not from added AIR supervision. The mean AIR clearance is a per-frame minimum over heel, pad and toe; the selected pad can be substantially higher while the rest of the foot remains near the ground. The observed k=100 change is not enough to establish whole-foot clearance.

For the two walking plans, pooling the three B_2000 update batches, untouched STICK edges classified geometrically as grounded had `40.34 cm/s` mean support speed and `95.97 cm/s` RMS; penetrating STICK edges had `12.80 cm/s` mean and `27.98 cm/s` RMS; elevated STICK edges had `303.92 cm/s` mean and `315.96 cm/s` RMS. AIR edges were `166.61 cm/s` mean and `235.39 cm/s` RMS; mixed-boundary edges were `85.17 cm/s` mean and `152.41 cm/s` RMS. This confirms that the raw walking STICK aggregate mixes true grounded movement with mistimed/elevated and penetrating intervals. At k=100 versus k=0, these decomposed edge speeds changed only at sub-millimetre-per-second scale. See the compact edge sums in the walking CSV; frames and edges are not treated as independent statistical replicates.

Matched subsets were also replayed for A/B/C/D at updates 1,000 and 2,000 (12 plans × the first two fixed seeds; same candidate set). The unchanged outputs replayed exactly, and candidate restores were exact. Across these small subsets, k=100 minus k=0 whole-foot AIR-clearance means ranged from `−3.0 μm` (A_2000) to `+40.6 μm` (D_2000); no checkpoint changed the share above the grounding tolerance. Intervals were broad for several checkpoints, and the unusually large responses in C occur on its already collapsed motion and are not evidence of useful quality. These small subsets do not support a stable arm-specific effect or an advantage for dual conditioning or paired supervision. Per-checkpoint means/medians are in `finite_update_secondary_summary.csv`, paired intervals in `finite_update_secondary_effects.csv`, and per-motion/walking rows in the matching compressed files.

The numerical floor is zero on repeated unchanged and zero-displacement inference. The one-step AIR effects are measurable in some paired summaries, but are not consistent across independent batch gradients and do not move enough frames across the grounding threshold. The secondary 256-motion semantic evaluation was not run: the primary full-panel result is already below a physically meaningful scale, and the existing temporary-update diagnostic has no validated uncertainty protocol for FID-scale changes. No training, real optimizer step, checkpoint write, or inference-time physical correction occurred. One native diagnostic export process was terminated after reporting an OOM; its already-written payload was verified complete and only disposable deltas were used. Full generation replays completed without OOM.

**Decision.** The earlier frozen sweep's monotone first-order AIR-loss improvement remains a mathematical result, but it does not translate into a robust generated-foot lift after one actual AdamW counterfactual. The k=100 motion effects are tiny, batch-sensitive, and not selective across STICK, SLIDE and root movement. This does not rule out a multi-update training effect, but it does not justify selecting a stronger AIR precision or claiming a physical benefit from these one-step data. A controlled training experiment would be needed to test cumulative effects; this diagnostic alone does not recommend a multiplier.
