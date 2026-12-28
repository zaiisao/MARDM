# Counterfactual c_PIDM optimizer-step audit

## Result

At the common update-0 initialization, reducing `c_PIDM` weakened a broad
movement-suppressing update; it did not reveal a coefficient range that
selectively improved contact behavior. Across three independent training
batches and generation-noise realizations, the sticking-foot reduction was
accompanied by lower root travel, airborne foot speed, and root-relative joint
speed. The localized contact-plan intervention response changed by about
`1e-4 m/s` or less after one update, with intervals generally including zero.
This supports H2 (unfavorable direction) and H3 (substantial optimizer
interaction) more than H1 (a lower coefficient yields selective benefit).

This is a local, one-update efficacy screen, not a training result. Every
candidate update was discarded after evaluation. No model checkpoint was
modified.

## Method and integrity checks

- Branch: `research/mar-diffgen-physics-100`. Each run's exact source commit is
  included in its `gradient_optimizer.json`; the final direct-scaling
  verification used `0b9e705a6bfe39ee9efcdc33eabff021ae66943c`.
- Initialization and optimizer checkpoint: update 0, SHA-256
  `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`.
- Tested multipliers: `0, .001, .003, .01, .03, .1, .3, 1` times
  `c0=0.0003890523122530724`.
- At each checkpoint the reconstruction gradient and the generated-motion
  physics gradient were each computed once. The coefficient sweep recombined
  the saved gradients, then restored the original model, AdamW and scheduler
  state before each temporary update.
- At update 0, the multiplier-0 candidate reproduced the reconstruction-only
  update. Multiplier 1 matched the real Arm C step-1 batch, timestep and
  physics-microbatch identities and pre-clip norm exactly (`109164.25`, relative
  error `0`). The source batch hash is recorded in the JSON.
- A direct differentiation check at `0.1*c0` gave global relative error
  `0.0008723` (0.0872%) against `0.1*g(c0)`. The maximum per-parameter relative
  error was 0.910 because that statistic divides by tiny individual gradients;
  the global norm-weighted comparison is the meaningful aggregate check.
- Frozen AE and contact models received no parameter gradients. Checkpoint and
  panel hashes are recorded in the compact JSON artifacts.
- Update 0 used three independent training batch/noise realizations, each
  evaluated on the same nine prompts with matched generation random numbers.
  Source bootstrap intervals are within each nine-prompt replicate; the three
  replicates are shown separately, not pooled as if prompts were independent
  repetitions. Updates 10/25/50/100 use one batch/noise realization each.
- The localized intervention used 32 selected source motions and two common
  generation seeds. Bootstrap units are source motions. The prescribed plan
  was changed only on the selected foot and episode.

## Gradient and AdamW behavior at initialization

At `c0`, the physics gradient norm was `108,317`, versus `17,211` for
reconstruction (ratio `6.29`). Their cosine was `-0.0300`. The combined
gradient was rotated `82.65°` from reconstruction alone. By group, the
physics/reconstruction norm ratios were 9.00 for the contact embedding, 6.21
for the diffusion MLP, 9.35 for the MAR transformer and 8.75 for the pose
embedding.

Global gradient clipping reduced the multiplier-1 gradient by a factor of
`9.16e-6`; reconstruction-only was clipped by `5.81e-5`. Despite this, the
AdamW update norms were similar (`0.3323` with physics and `0.3299` with
reconstruction only), while the update cosine fell to `0.1185`, relative
update difference reached `1.333`, and 44.2% of parameter update signs
differed. The physical coefficient therefore does not map linearly to
parameter-update magnitude: clipping and AdamW substantially alter its effect.

## Motion response to one temporary update

Changes below compare each candidate with the reconstruction-only optimizer
update from the *same* checkpoint, batch and noise. Values are means over the
nine-prompt panel; the listed ranges are the three independent update-0
replicate means, not a pooled confidence interval.

| Multiplier | Sticking speed change (cm/s) | Root travel change (m) | Airborne ankle/toe speed change (m/s) | Root-relative joint speed change (m/s) |
|---:|---:|---:|---:|---:|
| `.01` | −0.73 to −3.20 | −0.053 to −0.141 | −0.020 to −0.103 | −0.0033 to −0.0155 |
| `.1` | −3.50 to −9.61 | −0.285 to −0.670 | −0.168 to −0.510 | −0.0223 to −0.0764 |
| `1` | −11.89 to −15.49 | −0.630 to −1.035 | −0.387 to −0.867 | −0.0797 to −0.111 |

The direction was consistent across all three update-0 replicates: increasing
the coefficient reduced intended planted-foot movement, but also reduced
airborne movement and locomotion. For example, at multiplier `.01`, the
sticking-speed reductions were modest and the root/airborne/articulation
reductions were also already measurable. At multiplier `1`, there was no
selective trade-off: every listed motion measure fell substantially.

The effect depended strongly on checkpoint state. At multiplier `1`, the
one-step paired changes versus reconstruction-only at updates 10, 25, 50 and
100 were, respectively:

| Checkpoint | Sticking speed (cm/s) | Root travel (m) | Airborne foot speed (m/s) | Root-relative joint speed (m/s) |
|---:|---:|---:|---:|---:|
| 10 | −0.599 | −0.0522 | −0.0347 | −0.0042 |
| 25 | −0.0758 | −0.0068 | −0.0052 | −0.0002 |
| 50 | −0.0871 | −0.0082 | −0.0073 | −0.0006 |
| 100 | −0.0007 | +0.0001 | approximately 0 | approximately 0 |

The nine-prompt paired bootstrap intervals are in
`results/cpidm_counterfactual/candidate_vs_reconstruction_update.csv`.
At updates 25–100, the isolated one-update sensitivity was small, especially
at update 100; this does not establish that additional training with another
coefficient would remain small.

## Contact intervention

The two-seed localized panel did not show a reliable improvement in
counterfactual responsiveness from a single physics-gradient update. For the
multiplier-1 candidate relative to the reconstruction-only update, the
slide-to-stick target-foot support speed response changed by
`+0.0000346 m/s` (13 source motions; 95% CI `[-0.000189, +0.000224]`). The
stick-to-slide response changed by `−0.0000136 m/s` (19 sources; CI
`[-0.0000950, +0.0000555]`). These effects are small and uncertain. The full
source-bootstrap output, including ankle/toe, opposite-foot and root measures,
is in `u0000_rep0/localized_intervention_candidate_comparisons.csv`.

## Context from the already completed Arm C training

The separate 100-update Arm C experiment is not part of the counterfactual
one-step update. Its matched update-100 256-motion evaluation helps show the
trained outcome at `c0`:

- Raw C FID was `60.43`, versus `1.60` for reconstruction-only A and `1.80` for
  intermediate-physics B. Raw C diversity was `4.43` versus `8.94`/`8.88`;
  R-Precision top-1 was `.129` versus `.336`/`.313`.
- On the matched prescribed-contact panel, raw C reduced foot speed versus A
  by 87.5% during STICK, 89.6% during SLIDE, and 92.9% during AIR. Thus the raw
  reduction was broad, not selective to sticking.
- EMA C retained much more generation quality (FID `2.10`, versus `1.17` for A
  EMA and `1.18` for B EMA), but its foot speed was still lower than A EMA by
  15.2% in STICK, 13.3% in SLIDE and 11.5% in AIR. These observations are from
  trained checkpoints, not hypothetical coefficient updates.

The exact raw/EMA quality values and paired prescribed-foot differences are in
`results/arm_c_quality100/quality_metrics.csv` and `per_foot_compact.csv`.

## Interpretation and recommendation

- **H1, excessive precision:** lowering `c_PIDM` reduces the scale of the
  movement loss, but the one-step sweep did not find a coefficient that
  meaningfully reduces sticking speed while preserving airborne/root/joint
  motion or improving contact-plan responsiveness. This does not rule out a
  different outcome after sustained training.
- **H2, unfavorable direction:** supported at update 0. Candidate coefficients
  move sticking, airborne, root and articulation metrics in the same
  suppressive direction. The localized response provides no evidence of a
  selective benefit after one update.
- **H3, optimizer interaction:** supported. A 6.29x gradient-norm ratio,
  clipping, AdamW normalization and sign changes make the raw coefficient
  effect a poor proxy for actual update size. The AdamW update norm remains
  nearly fixed while its direction changes substantially.

No coefficient is recommended for a follow-up training run based on this
diagnostic alone. The evidence favors investigating the physical likelihood's
direction and its interaction with contact-state targets before repeating
training with a smaller coefficient. Limitations: only one optimizer step per
hypothetical candidate, nine prompts for the motion sweep, and one realization
per later checkpoint. The results do not establish long-run convergence,
quality, or whether a longer low-coefficient run could learn selective
contact response.

## Artifacts

- `cpidm_counterfactual_step.py`: one-gradient-per-objective coefficient
  recombination and restored temporary AdamW updates.
- `summarize_cpidm_counterfactual.py`: compact CSV/plot generation from saved
  outputs and the existing per-foot evaluator.
- `results/cpidm_counterfactual/candidate_vs_reconstruction_update.csv` and
  `one_step_motion_tradeoff.png`.
- `results/cpidm_counterfactual/direct_gradient_check/`: direct scaling and
  exact update-0 stream verification.
- `results/arm_c_quality100/`: compact 256-motion quality metrics and paired
  raw/EMA per-foot tables. Full generated panels remain on the server.
- Large checkpoints and motion arrays remain on the server under
  `/disk2/janine/mardm_diffgen_physics_100/`.
