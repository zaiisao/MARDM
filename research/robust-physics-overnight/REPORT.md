# PhysMARD robust-physics replay

## Decision

The update-zero Student's t replay did not show a selective contact benefit
over a Gaussian physics gradient matched to the Student gradient norm. Both
temporary updates reduced STICK, SLIDE, AIR, root travel, and articulation
relative to the reconstruction-only step. T and M were close in generated
motion, and neither improved localized contact responsiveness reliably. I did
not start a continuation run because the predeclared Stage 2 gate was not met.

The evidence is about one AdamW step from the common update-zero state, not
long-run training. It does not establish equivalence between T and M or rule
out a later benefit. The intervals below are paired bootstrap intervals, not
equivalence bounds.

## Setup and implementation

- Research branch: `research/robust-physics-overnight`, forked from
  `research/mar-diffgen-physics-100` at `459be2d40e1f75f6031d1c64b8278ec28ca122f2`.
- Update-zero raw Arm C checkpoint:
  `/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt`, SHA-256
  `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`.
- Exact full sampler: 18 MAR rounds × 50 stochastic DDPM steps, trimmed nested
  masks and activation checkpointing. AE, contact posterior and deployment
  prior remain frozen. All candidate weights and optimizer state are restored
  before each temporary update; no candidate checkpoint is saved.
- Three matched update-zero training batches/noise realizations and the
  existing two generation seeds were used. The deployment-prior nine-prompt
  panel and posterior-plan 32-source panel were evaluated separately.
- Candidate definitions: R = reconstruction only; G = original Gaussian
  physics; M = Gaussian physics scaled by the per-replay ratio
  `||g_T|| / ||g_G||`; T = `nu=3` bivariate Student's t sticking velocity plus
  the unchanged Gaussian height, flat-pitch, and penetration terms.
- For horizontal support velocity `v`,
  `sigma_eff = stick_speed_sd * sqrt(effective_variance / c_PIDM)`,
  `q = ||v||² / sigma_eff²`, and the Student motion-dependent term is
  `2.5 * log1p(q / 5)`. It is applied only on valid persistent prescribed
  STICK edges. Motion-independent Student normalization constants are omitted;
  absolute Gaussian and Student NLL values are not compared.
- The optional likelihood hook is in `models/physical_likelihood.py` and
  `research/human-rewrite-gradient-conflict/run.py`. The replay extends the
  existing `research/mar-differentiable-feasibility/cpidm_counterfactual_step.py`.
  No production training loop was launched or checkpoint changed.

The first-update replay matched the saved Arm C step-1 batch hash, timestep
hash, physics microbatch indices, and preclip norm exactly on replicate 0:
`109164.25` in both the recorded run and replay (relative error 0). The frozen
AE and contact modules had no parameter gradients. Non-velocity physical terms
were bit-identical between Gaussian and Student passes.

## Gradient and optimizer results

The norm-matching multipliers were `0.14294`, `0.31259`, and `0.08274`
(median `0.14294`). Student full-generator physics-gradient norms were 8.3%,
31.3%, and 14.3% of their matched Gaussian norms. T was not just a scalar copy
of G: the T/G gradient cosines were 0.908, 0.682, and 0.773.

| Candidate | Mean combined preclip norm | Mean clip scale | Mean AdamW update norm |
|---|---:|---:|---:|
| R | 25,279 | 4.3e-5 | 0.3296 |
| G | 99,871 | 1.1e-5 | 0.3322 |
| M | 28,467 | 3.7e-5 | 0.3322 |
| T | 28,604 | 3.7e-5 | 0.3323 |

Across the three replays, the T-versus-M AdamW update cosine was 0.848, 0.803,
and 0.802; relative update differences were 0.551–0.630, with 8.3–10.8% of
parameter-update signs differing. Thus AdamW does not make the two parameter
updates identical even though their update norms are nearly the same. That
optimizer-level difference did not yield a reliable selective motion effect on
the panels below. Group-level gradient and update values are in
[`stage1_gradient_optimizer.csv`](results/stage1_gradient_optimizer.csv).

## Motion and contact results

Values are source- or prompt-level means after averaging the three replay
realizations within each unit. Bootstrap resampling uses 20,000 percentile
draws. Feet are evaluated independently under fixed prescribed masks; no
generated-height filter is applied to the primary prescribed-state results.

### T relative to the one-step reconstruction-only control R

| Metric | R | T | Paired change (95% CI) | Sources/prompts |
|---|---:|---:|---:|---:|
| STICK horizontal support speed (m/s) | 0.401 | 0.263 | −0.138 [−0.195, −0.090] (−34.5%) | 32 sources |
| SLIDE horizontal support speed (m/s) | 0.889 | 0.601 | −0.289 [−0.480, −0.124] (−32.5%) | 19 sources |
| AIR horizontal foot speed (m/s) | 0.522 | 0.404 | −0.119 [−0.169, −0.075] (−22.7%) | 22 sources |
| Root travel (m) | 2.110 | 1.584 | −0.526 [−0.818, −0.268] (−24.9%) | 9 prompts |
| Root-relative joint speed (m/s) | 0.257 | 0.202 | −0.055 [−0.079, −0.031] (−21.3%) | 9 prompts |
| Airborne ankle/toe speed (m/s) | 1.152 | 0.792 | −0.361 [−0.602, −0.129] (−31.3%) | 7 prompts |

The stronger Gaussian G step also reduced movement broadly: STICK support
speed −48.6%, SLIDE −56.4%, AIR horizontal foot speed −38.3%, and root travel
−40.0% versus R. The norm-matched Gaussian M step reduced those state speeds
by 36.3%, 35.3%, and 22.6%, and root travel by 24.5%.

### T relative to norm-matched Gaussian M

| Metric | M | T | Paired change (95% CI) | Units |
|---|---:|---:|---:|---|
| STICK support speed | 0.256 | 0.263 | +0.0072 [−0.0028, +0.0185] | m/s; +2.8%, 32 sources |
| SLIDE support speed | 0.576 | 0.601 | +0.0249 [−0.0067, +0.0588] | m/s; +4.3%, 19 sources |
| AIR horizontal foot speed | 0.404 | 0.404 | −0.0003 [−0.0681, +0.0534] | m/s; −0.1%, 22 sources |
| Root travel | 1.592 | 1.584 | −0.008 [−0.104, +0.100] | m; 9 prompts |
| Root-relative joint speed | 0.198 | 0.202 | +0.0036 [−0.0021, +0.0093] | m/s; 9 prompts |
| Airborne ankle/toe speed | 0.746 | 0.792 | +0.045 [−0.033, +0.140] | m/s; 7 prompts |

T therefore did not show selective STICK improvement over M. The small positive
STICK and SLIDE differences favor more movement under T, but their intervals
include zero and AIR movement is unchanged within the interval. The key
practical comparison is that both M and T substantially slow all prescribed
states relative to R.

### Localized contact interventions

Each source has one selected episode and two common generation seeds; source is
the bootstrap unit. `response_delta` is localized-plan minus original-plan
target support speed during the intervention interior.

| Requested edit | M response (95% CI), m/s | T response (95% CI), m/s | T−M (95% CI), m/s | Sources |
|---|---:|---:|---:|---:|
| STICK → SLIDE | +0.000304 [−0.000161, +0.001050] | +0.000037 [−0.000018, +0.000101] | −0.000267 [−0.001036, +0.000209] | 19 |
| SLIDE → STICK | +0.000011 [−0.000055, +0.000086] | −0.000064 [−0.000154, +0.000017] | −0.000075 [−0.000226, +0.000053] | 13 |

Neither candidate produces a reliably measurable target response after one
update, and T does not improve it. These numbers are changes in prescribed-plan
responsiveness, not proof that generated feet contacted the ground.

See [`stage1_tradeoff.png`](results/stage1_tradeoff.png),
[`stage1_perfoot_paired.csv`](results/stage1_perfoot_paired.csv),
[`stage1_prompt_paired.csv`](results/stage1_prompt_paired.csv), and
[`stage1_interventions_paired.csv`](results/stage1_interventions_paired.csv)
for the compact tables and full metric list.

## Interpretation and next action

The results support a limited first-step conclusion: replacing only the
Gaussian sticking-velocity term with a curvature-matched `nu=3` Student term
reduces its full-generator gradient norm, but the resulting optimizer step
does not preserve movement better than a Gaussian gradient matched to that
norm. Both still reduce movement across STICK, SLIDE, AIR, root travel, and
articulation relative to reconstruction-only. The AdamW update vectors differ
substantially, so raw gradient norm is not a sufficient account of optimizer
behavior; however, those differences did not yield meaningful contact
selectivity in this evaluation.

This is not evidence that Student's t is mathematically invalid or could never
help after training. It is evidence against spending a matched 100-update
continuation on the present `nu=3` setting without a new hypothesis. The
predeclared continuation gate was credible selective improvement over M; it
was not met. The handoff-requested velocity-only versus non-velocity component
replay is being completed before the final report is frozen.

## Reproduction and limits

Initial matched replay command (three commands ran concurrently on A6000s 0–2):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. $MARDM_PYTHON \
  research/mar-differentiable-feasibility/cpidm_counterfactual_step.py \
  --checkpoint-dir /disk2/janine/mardm_diffgen_physics_100/C \
  --updates 0 --replicate 0 --student-replay --device cuda:0 \
  --out /disk2/janine/physmard_robust_physics/stage1/rep0
```

The remaining replay indices substitute `1` and `2` in the command and output
path. The separate gradient audit reran those commands with `--skip-motion`
after adding direct T/G gradient cosine and T/M AdamW comparisons. The component
replay uses `--student-replay --component-replay` and the same checkpoint,
indices, and seeds.

Compact numerical outputs are committed; generated world arrays and logs stay
on the research server under `/disk2/janine/physmard_robust_physics/`. This
diagnostic uses only three training-batch realizations, nine deployment prompts
and the existing 32-source posterior-plan panel. It does not measure FID or
long-run text alignment and is not a training-quality result.
