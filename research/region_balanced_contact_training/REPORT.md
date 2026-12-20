# Region-balanced contact training

## Outcome

Neither balanced initialization nor factorized coordinates passed the full
promotion criteria. Both retained nearly the same independent pressure-region
scores as A, and improved correct-caption advantage against a common reference
after distillation. Both worsened sequence KL to that common reference.
Their own-posterior agreement is not evidence of improved prediction.
The baseline remains the recommended configuration. No MARDM training or
integration was performed.

## Design

All arms use Config C deterministic SMPL means, the original nine-parameter
physical observation likelihood and exact seven-state chain. The same 512
HumanML3D training motions, three seeds (3407–3409), 400 joint unsupervised
updates and 150 frozen-posterior distillation updates are used. Stage I uses
negative log partition per foot, AdamW at 0.001, batch 16 and gradient clipping
at 5. Stage II uses exact marginal cross entropy, Adam at 0.0005, batch 16
and clipping at 1. The 128 validation motions are source-disjoint from the
selected training motions after mirror canonicalization.

A is the original categorical prior. B initializes each row to equal regional
mass and then learns freely. C uses regional and within-region logits with
the same seven outputs. All arms share backbone initialization and random
minibatch streams. See [FORMULATION.md](FORMULATION.md) for normalization and
the reparameterization argument. A retains the original random heads, while
B/C start with zero head weights. A pilot with unmatched C backbone
initialization was archived and excluded; the final C was rerun with matched
backbone weights.

## Independent pressure evaluation

Level-ground S8–S10, means across three seeds. Uniform-state and region-uniform
priors are diagnostics using the learned likelihood. UnderPressure has no
captions, so neither is a learned text-prior evaluation. The subject partitions
are preserved and no pressure labels enter training or parameter selection.

| Arm / diagnostic | Regional F1 | Loading F1 | Balanced accuracy | Brier | NLL |
|---|---:|---:|---:|---:|---:|
| A / uniform7 | 0.7425 | 0.9264 | 0.7907 | 0.0807 | 0.2808 |
| A / region_uniform | 0.8328 | 0.9467 | 0.8631 | 0.0560 | 0.2136 |
| B / uniform7 | 0.7401 | 0.9263 | 0.7903 | 0.0809 | 0.2811 |
| B / region_uniform | 0.8323 | 0.9466 | 0.8627 | 0.0562 | 0.2137 |
| C / uniform7 | 0.7402 | 0.9264 | 0.7905 | 0.0808 | 0.2806 |
| C / region_uniform | 0.8325 | 0.9466 | 0.8629 | 0.0560 | 0.2134 |

B and C do not improve the uniform-state diagnostic. Region balancing at
evaluation improves all arms, but is not evidence that a learned prior
should enforce equal mass. The pressure labels identify loading and three
regions, not seven-state sticking/sliding truth. The per-seed paired intervals,
subject confusion matrices, timing errors, occupancy and transitions are in
[pressure_results.json](pressure_results.json). Stairs are reported separately.

The retarget maps Xsens Y-up coordinates using subject leg lengths and
HumanML3D target foot lengths, retaining the source ground origin without
framewise floor subtraction. [retarget_manifest.json](retarget_manifest.json)
records the scales. This is a foot-level retarget, with a common zero-plane
assumption on level ground. It does not recover independent anatomical
ground truth or model local stair elevations.

## Caption-conditioned prior

Means over held-out HumanML3D feet and three seeds after distillation.
The common reference is A Stage I for the same seed. KL is in nats per frame
except initial and transition contributions, which are nats per sequence.
Positive text advantage means lower cross entropy with the correct caption.

| Arm | Common KL(q‖p) | Initial KL | Transition KL | Own KL(q‖p) | Text advantage |
|---|---:|---:|---:|---:|---:|
| A | 0.257 | 1.027 | 25.786 | 0.253 | 0.098 |
| B | 0.479 | 1.040 | 50.321 | 0.263 | 0.142 |
| C | 0.606 | 1.064 | 64.261 | 0.267 | 0.162 |

B/C improve caption discrimination, with C strongest on this measure.
Neither improves agreement with the common posterior. Their slightly lower
own KL is not sufficient for promotion. The reference favors A by design,
so it is not independent truth. [prior_results.json](prior_results.json)
includes both KL directions, marginal divergence, sequence decomposition,
sampled state/transition frequencies, bilateral coordination and duration
quantiles. [posterior_comparison.json](posterior_comparison.json) compares
posterior occupancy, entropy, switching and KL against A. There is no clear
global posterior collapse in grounded occupancy, though C changes the
posterior and source-level differences remain.

The sampled prior and posterior can match average switching while differing
in episode duration and bilateral coordination. These are model-relative
plausibility checks, not independently annotated sequence correctness.
[prompt_results.json](prompt_results.json) contains matched random samples
for standing, walking, stopping, jumping/landing and unilateral prompts.
The left/right prompts show weak laterality discrimination. Early/late
grounding responses are reported rather than interpreted as validated
execution of the instructions.

## Synthetic sanity

| Arm | Clean accuracy | 5 mm noise accuracy | Clean grounded accuracy | Clean stick/slide accuracy on grounded predictions |
|---|---:|---:|---:|---:|
| A | 0.667 | 0.415 | 1.000 | 1.000 |
| B | 0.714 | 0.463 | 1.000 | 1.000 |
| C | 0.713 | 0.413 | 1.000 | 0.999 |

Fixtures derive support angles and align active points using the actual SMPL
geometry, with nonpenetration checked. Transition boundaries are excluded.
Neighboring support regions can be confused even when grounding is correct.
The synthetic prior receives a fixed zero text embedding, so these results
do not establish prompt-conditioned behavior. Confusion matrices and
conditional denominators are retained in [synthetic_results.json](synthetic_results.json).

## Reproduction and artifacts

[SUMMARY.json](SUMMARY.json) contains aggregate metrics. The compressed
pressure and prior cases retain per-window or per-foot evidence.
[training_manifest.json](training_manifest.json) records source IDs,
checkpoint hashes, logs and configurations. The 18 Stage I/II checkpoints
are stored under `/disk3/jaehoon/region_balanced_contact_20261221/`.
The excluded initialization pilot is in its `pre_matched_init/` subdirectory.
No production model was changed.

Run from the repository root in the MARDM environment with a CUDA GPU.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
python -m pytest -q research/region_balanced_contact_training/test_prior.py
python -m research.region_balanced_contact_training.train
python -m research.region_balanced_contact_training.retarget
python -m research.region_balanced_contact_training.eval_pressure
python -m research.region_balanced_contact_training.eval_prior
python -m research.region_balanced_contact_training.synthetic
python -m research.region_balanced_contact_training.posterior_compare
python -m research.region_balanced_contact_training.manifest
python -m research.region_balanced_contact_training.paired_prior
python -m research.region_balanced_contact_training.summarize
```

Training resumes by reusing existing stage checkpoints. To reproduce from
scratch, use a fresh output directory by changing `STORE` in `train.py`.
No diffusion integration was attempted.

## Paired prior uncertainty

After distillation, paired differences versus A use 2,000 source bootstrap draws, averaging seeds within each source.

- B − A, reference_sequence_kl: +0.222 [+0.184, +0.266] nats/frame.
- B − A, text_advantage: +0.044 [+0.011, +0.081] nats/frame.
- C − A, reference_sequence_kl: +0.349 [+0.292, +0.411] nats/frame.
- C − A, text_advantage: +0.064 [+0.027, +0.105] nats/frame.

The intervals condition on three fitted seeds. Seed 3407 accounts for much of the aggregate caption gain and common-reference KL regression. See [paired_prior_results.json](paired_prior_results.json) for individual seed differences.
