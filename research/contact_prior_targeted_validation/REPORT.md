# Targeted contact prior validation

**TARGETED REPAIR.** Do not freeze the prior for unrestricted integration yet.
The prior responds to broad actions, but instructed-side changes produce little
change in exact grounding marginals. Physical-category fragmentation and
bilateral timing also warrant attention. These are model-relative findings;
no downstream motion benefit or degradation was measured here. No model
architecture, likelihood, or checkpoint was changed. No continuation was run.

## Method

Config A, deterministic SMPL mean, original categorical prior, seeds
3407–3409, Stage I and II. Checkpoints and SHA-256 hashes are in
[the training manifest](../region_balanced_contact_training/training_manifest.json);
the cached data and checkpoints live under
`/disk3/jaehoon/region_balanced_contact_20261221/`.
Validation contains 128 motion entries, 119 canonical IDs after mirror
grouping. The training comparison uses the first 64 cached motion entries.
The base manifest records the 512 training entries and validation IDs.
Both feet are evaluated at 20 Hz with valid-length boundaries. Each
source uses 16 matched draws per foot from the exact prior and temporally
smoothed posterior. Posterior paths use Stage I or II's own posterior in
the duration comparison. The two snapshots differ in their posterior.
Bootstrap intervals resample canonical IDs 2,000 times, averaging seeds
and mirrored entries within ID. Intervals condition on the fitted seeds.

## Laterality localization

Five actions, two paraphrases per action, matched left/right prompts,
120 frames, fixed geometry and matched sampling uniforms. Trace includes
CLIP, projection, combined conditioning, Transformer hidden states,
initial probabilities, transition probabilities, exact marginals and
sampled paths. See [laterality.json](laterality.json).

Stage II mean CLIP same-foot RMS difference is 0.0785, projection RMS
0.0857 and hidden RMS 0.1682. Scales differ across layers, so these
numbers cannot establish information loss. Mean initial, transition-row
and exact-marginal TV are 0.0273, 0.0319 and 0.0339 respectively.
Instructed-minus-contralateral grounding contrast, averaged across mirrored
prompts, is −0.0012 for balance, −0.0034 for raising, −0.0098 for stepping,
−0.0024 for hopping and −0.0011 for kicking. The contrast is a signed
grounding difference, not an event-timing score. For balance/hop the
named leg is generally the support leg; raising/kicking names the moving
leg, and stepping is phase dependent. Exact marginals already show weak
side differentiation, so sampling alone cannot explain the result.
The trace does not isolate which network layer causally causes it.

The full HumanML3D training ID scan found 1,459 canonical sources with
explicit side plus foot/leg wording across captions, including 110 with
a conservative support phrase and 237 with a moving-leg phrase. All had a
mirror ID; 2,006/2,071 explicit captions matched the swapped wording
exactly. The first 12 eligible paired motions had 2.96–11.16 mm coordinate
reflection RMSE (median 3.52 mm). This checks a small subset, not every
mirror. Only two cached training first-captions matched the conservative
support rule, and none in the validation first-caption subset. Three
training and three validation examples matched the moving rule. On these
few clips the Stage I posterior's instructed-minus-other grounding
averaged approximately +0.64 for support and −0.22 for moving training
examples, and −0.12 for moving validation examples. Whole-clip averages
can obscure phase-specific behavior. This establishes some target signal
in the selected examples, not sufficient coverage or a causal account
of the learned failure. See [caption_source_audit.json](caption_source_audit.json),
[caption_audit.json](caption_audit.json) and
[posterior_side_targets.json](posterior_side_targets.json).

## Temporal coherence

Stage II source-balanced means, prior / posterior:

| Resolution | Transitions/s | Episodes ≤2 frames |
|---|---:|---:|
| Seven states | 2.244 / 2.439 | see duration_audit.json |
| Stick/slide/air | 1.871 / 2.009 | see duration_audit.json |
| Ground/air | 0.567 / 0.555 | 0.119 / 0.055 |

The ground short-episode difference is +0.064 [0.050, 0.078].
The ground switching difference is +0.012 [−0.075, 0.097]/s.
For physical categories the source-balanced short-episode difference is
+0.079 [0.049, 0.110], despite similar transition rates. Pooled episode
quantiles and source-balanced statistics differ because short episodes
receive more weight in pooled counts. Pooled ground duration quantiles
(10/50/90%) are 2/12/72 frames for prior and 3/15/68 for posterior.
Pooled physical quantiles are 1/2/26 versus 1/3/23. Thus support-region
ambiguity alone does not explain the short-episode discrepancy.
The posterior is a model reference, not independent contact truth.

Unilateral occupancy is 0.208 versus 0.172; the simple simultaneous
alternating-switch statistic is 0.017 versus 0.011/s. The prior samples
feet independently conditional on text and geometry, limiting its ability
to represent residual bilateral dependence. These statistics do not
establish accurate walking phase or jump landing timing. Controlled
prompts show broad differences, for example mean grounding 0.970 standing,
0.735 walking and 0.616 repeated jumping. Stop and single-jump timing
remain weakly established. [Timeline](bilateral_timelines.png) uses seed
3407, Stage II, first matched draw for every listed prompt.
[controlled_temporal.json](controlled_temporal.json) includes event
summaries across all seeds. [duration_audit.json](duration_audit.json)
contains pooled histograms and paired intervals. The raw per-source
statistics and duration histograms are in
[source_results.json.gz](source_results.json.gz).

## Training sufficiency

Against the same Stage I teacher, train64 sequence KL decreases from
0.2502 to 0.2331 nats/frame, while validation increases from 0.2531 to
0.2570. Validation initial KL increases 0.9724 to 1.0267 nats/sequence;
transition KL decreases 25.9715 to 25.7857. The latter dominates sequence
error. Validation text advantage increases 0.082 to 0.107 nats/frame,
paired +0.025 [0.015, 0.036]. Marginal TV changes 0.568 to 0.538.
These are different metrics and do not establish convergence.
Stage I has 400 joint updates and Stage II 150 distillation updates.
The saved logs contain sparse minibatch losses, without intermediate
validation checkpoints or optimizer states. Stage II does not improve
held-out sequence KL, and available evidence does not establish that
more optimization would fix the side or temporal target problem.
The conditional 600-update continuation was therefore not justified.
[convergence.json](convergence.json) and
[convergence_cases.json.gz](convergence_cases.json.gz) retain the fixed-teacher
comparison. Existing training logs are adjacent to server checkpoints.

## Readiness

| Capability | Assessment | Scope |
|---|---|---|
| Deterministic geometry | Provisionally acceptable | Fixed SMPL mean by construction |
| Posterior grounding | Provisionally acceptable | Independent loading evidence in previous report; binary only |
| Posterior sticking/sliding | Insufficient evidence | Independent pressure labels do not distinguish these |
| Prior grounding | Provisionally acceptable | Broad action responsiveness; not event truth |
| Prior sticking/sliding | Insufficient evidence | Physical-category discrepancies against model reference |
| Prior temporal coherence | Confirmed failure | Short episodes persist after physical and binary collapse relative to teacher |
| Prior bilateral coordination | Insufficient evidence | Independent-foot factorization and model-relative discrepancies |
| Prior laterality | Confirmed failure | Weak exact output response on controlled prompts |
| Training sufficiency | Insufficient evidence | No held-out intermediate optimization trajectory |

The next integration decision should account for the observed temporal
and laterality limitations. No claim is made that repairing these will
improve generated motion. Exact chain inference was reused without
retesting its mathematics. No diffusion integration or UnderPressure
supervision was performed.

## Reproduction

From repository root in the MARDM environment, set
`PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`.
Run `python -m research.contact_prior_targeted_validation.MODULE` for
`diagnose`, `captions`, `convergence`, `timelines`, `summarize` and
`duration_audit` in that order. CUDA GPU 0 was used for model evaluation.
The source scan uses the existing HumanML3D train IDs and captions.
