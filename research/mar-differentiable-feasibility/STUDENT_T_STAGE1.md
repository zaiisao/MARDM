# Stage 1: Student's t replay method

## Question

Does a robust bivariate Student's t sticking-velocity likelihood change the
full-generator optimizer step in a way that preserves movement better than
the original Gaussian likelihood or a Gaussian gradient with matched norm?

## Fixed setup

- Isolated branch: `research/robust-physics-overnight`, based on
  `research/mar-diffgen-physics-100` at `459be2d`.
- Initialization: update-0 raw Arm C checkpoint
  `/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt`, SHA-256
  `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`.
- Existing Arm C update-zero optimizer, reconstruction batch, posterior
  contact conditioning, AE, deployment prior, normalization and full 18 MAR by
  50 DDPM rollout are retained.
- Physical coefficient and effective variance are unchanged. The only
  likelihood change is the prescribed sticking velocity term.
- The three independent replay realizations use the existing replicate 0/1/2
  training batches and seeds. Each uses the two existing contact-intervention
  generation seeds.

## Likelihood

Let `v` be the two-dimensional horizontal world-space support velocity on a
valid persistent prescribed-sticking edge. Let
`sigma_eff = stick_speed_sd * sqrt(effective_variance / c_PIDM)` and
`q = ||v||^2 / sigma_eff^2`. The Gaussian motion-dependent term is `q/2`.
The Student's t term is

```text
L_T(v) = (nu + 2) / 2 * log1p(q / (nu + 2)),  nu = 3.
```

The two velocity dimensions are treated as one bivariate observation. The
original Gaussian normalizing constant is omitted only from the Student term;
it is independent of generated motion. Absolute Gaussian and Student losses
are therefore not compared. Height, flat pitch and penetration remain the
same Gaussian terms with the same scales and masks.

## Temporary candidates

- `R`: reconstruction gradient only.
- `G`: reconstruction plus the original Gaussian physics gradient.
- `M`: reconstruction plus Gaussian physics scaled by
  `alpha = ||g_T|| / ||g_G||`, computed separately for each replay. This matches
  the complete trainable-generator physics gradient norm before clipping and
  AdamW.
- `T`: reconstruction plus the Student's t physics gradient at the original
  coefficient.

The Gaussian and Student passes replay the same examples, geometry, states,
MAR masks and DDPM noise from the same explicit sampler seed. The non-velocity
component outputs must be bit-identical. Each candidate reloads the same
update-zero model, optimizer and scheduler states before exactly one temporary
optimizer step. No candidate checkpoint is saved.

## Validation and outputs

The code verifies the update-0 checkpoint hash, the G replay against the
recorded Arm C step-1 batch/timestep/microbatch and pre-clip norm, exact
equality of unchanged physical components, nonzero finite physical gradients,
frozen AE/contact modules and the Gaussian norm-match identity.

Each candidate is evaluated with the existing matched nine-prompt deployment
prior panel and the existing 32-source prescribed-contact/intervention panel.
`per_foot_prescribed.py` supplies per-foot persistent STICK/SLIDE/AIR measures
and ground-truth observed-height reference distributions. Full generated NPZs
and source-level tables stay on the server; compact paired summaries and
confidence intervals are pushed.

## Launch commands

Run from the repository root in the MARDM environment. Each command uses a
different A6000 and writes to its own server directory:

```bash
for r in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$r PYTHONPATH=. \
    /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
    research/mar-differentiable-feasibility/cpidm_counterfactual_step.py \
    --checkpoint-dir /disk2/janine/mardm_diffgen_physics_100/C \
    --updates 0 --replicate $r --student-replay --device cuda:0 \
    --out /disk2/janine/physmard_robust_physics/stage1/rep$r
done
```

The three commands are started concurrently, not as a serial shell loop.
