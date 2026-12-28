# Differentiable MAR generation feasibility

## Result summary

The nested-mask sampler optimization matches the production MAR result to
single-digit micro-unit latent error when it uses the same outer/inner sampler
and replayed noise. The exact full 18×50 unroll is computationally feasible
for a microbatch on an A6000, but is far too slow for ordinary batch-64
training. A shortened 18×16 DDIM sampler runs about 3.1× faster than 18×50
DDIM and tracks aggregate motion metrics closely on this panel, but its
physical gradient is only moderately aligned with the full DDIM gradient
(cosine 0.785 over four motions); it is poorly aligned with the full DDPM
gradient (cosine 0.139). Therefore 18×16 DDIM is a useful diagnostic
approximation, not a validated substitute for the production DDPM training
gradient. No training or optimizer updates were run.

## Environment and artifacts

Measurements used an NVIDIA RTX A6000 (GPU 2), the MARDM project environment,
and the actual historical optimizer recovery update-2000 checkpoints:

| Artifact | SHA-256 |
|---|---|
| B physics raw | `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` |
| A reconstruction raw | `edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787` |

The frozen AE, canonical AE-aligned normalizer, posterior and deployment prior
were loaded from the paths recorded in [`PREFLIGHT.md`](PREFLIGHT.md). The
32-motion panel uses the same saved posterior contact paths, geometry, lengths,
and text conditions for every sampler. Generated arrays remain on the server
and are git-ignored. The likelihood comparison uses a common fixed unit
variance (`posterior_variance = c_pidm = 1`); this is a feasibility convention,
not a proposal for training-time weighting. Component likelihood values are
reported alongside unweighted motion measurements.

## Sampler parity and gradient connectivity

On a real 196-frame validation motion, the trimmed differentiable sampler
matches the native production outer loop after replaying each retained token's
inner noise. At 4 MAR × 4 DDIM the maximum latent discrepancy was `3.34e-6`,
and maximum decoded normalized-RIC discrepancy was `7.94e-4`. Absolute
physical component differences were 0.0097 (height), 0.000084 (pitch), 1.1465
(velocity), and 0.0028 (penetration), with component magnitudes 58–12,858;
the largest relative component difference was below `9e-5`.

Against an untrimmed differentiable reference at 4×4, the full-generator
gradient relative error was `1.27e-3`, cosine `0.9999992`. Group relative
errors were `1.39e-3` for DiffMLP, `9.47e-4` for `physical_embed`, and
`8.37e-4` for the MAR transformer; group cosines were at least `0.9999990`.
All gradients were finite. Frozen AE and contact modules had no parameter
gradients. A loss on only the last retained outer prediction reached the
first retained prediction with nonzero gradient norm `0.604`.

Full 18×50 DDIM and DDPM each matched native production generation on the
same real checkpoint, with maximum latent differences `3.34e-6` and `5.25e-6`,
respectively. Their decoded discrepancies were approximately `1.53e-3` and
`1.43e-3`. Full-reference gradient comparisons used four matched real
motions. For 18×16 DDIM versus full 18×50 DDIM, cosine was 0.785 for all
generator parameters, 0.769 for DiffMLP, 0.894 for `physical_embed`, and
0.894 for the MAR transformer; full-generator relative gradient error was
0.672. For 18×16 DDIM versus full 18×50 DDPM, cosines were 0.139, 0.140,
0.272, and 0.126 for those groups; relative errors were 1.67, 1.63, 1.93,
and 2.18. DDIM and DDPM have different stochastic updates, and these short
four-motion gradient estimates are noisy. Still, the measurements do not
support treating shortened DDIM gradients as equivalent to the native DDPM
gradient.

The additional 18×4 DDIM versus full 18×50 DDIM four-motion gradient
comparison had cosines 0.340 (generator), 0.327 (DiffMLP), 0.471
(`physical_embed`), and 0.408 (MAR transformer), with full-generator relative
error 0.957. This is poorer alignment than 18×16 and reinforces that
four-step inner sampling is not a reliable gradient proxy.

## Runtime and GPU memory

Three warmed, synchronized single-motion timed repetitions per configuration
were run after parity warmups. All rows used trimmed nested masks and activation
checkpointing at 196 frames; the timed sampler includes backward. Peak memory
is allocated / reserved.

| Sampler | Median forward | Median backward | Total | Motions/s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| 4×4 DDIM | 0.536 s | 0.292 s | 0.829 s | 1.207 | 2,528 / 2,796 |
| 8×4 DDIM | 0.787 s | 0.537 s | 1.324 s | 0.755 | 2,475 / 2,740 |
| 18×4 DDIM | 1.438 s | 1.100 s | 2.537 s | 0.394 | 2,482 / 2,750 |
| 18×8 DDIM | 2.632 s | 2.133 s | 4.758 s | 0.210 | 2,505 / 2,778 |
| 18×16 DDIM | 4.934 s | 4.413 s | 9.347 s | 0.107 | 2,557 / 2,830 |
| 18×50 DDIM | 14.963 s | 14.157 s | 29.123 s | 0.034 | 2,791 / 3,072 |
| 18×50 DDPM | 14.373 s | 13.811 s | 28.183 s | 0.035 | 2,790 / 3,072 |

The trimmed schedule reduced network work from approximately 557 token
predictions to the 49 retained predictions for one 49-token motion. For the
32 varied-length panel the summed retained token count is 1,078 per outer
schedule. Runtime details and repetitions are in
[`results/runtime_medians.csv`](results/runtime_medians.csv) and
[`results/runtime_memory.csv`](results/runtime_memory.csv).

The existing training runner was also exercised with batch 64, real training
examples, materialized AdamW state and resident EMA model, frozen AE/contact
models, but no optimizer step or EMA update. A combined reconstruction and
physics forward/backward took 3.620 s (17.68 motions/s), peak 13,375 MiB
allocated / 14,260 MiB reserved. A separate reconstruction backward followed
by physics backward took 5.506 s (11.62 motions/s), peak 14,465 / 15,498 MiB.
The two procedures agreed on sampled parameter gradients to relative error
`3.5e-4`–`4.9e-4`. Extrapolated split-backward wall times are 9.2 minutes for
100 steps, 1.53 hours for 1,000, 3.06 hours for 2,000, and 15.30 hours for
10,000, ignoring evaluation and checkpoint I/O. These are linear extrapolations,
not measured training times. Baseline record:
[`results/training_baseline.json`](results/training_baseline.json).

Batch scaling for 18×16 DDIM, trimmed and checkpointed, was feasible through
batch 8 on GPU 2. Batch 1 is the three-run median above; batches 2/4/8 are
single measurements. Batch 4 is the same four-motion gradient diagnostic
panel; batches 2 and 8 use separate real rows.

| Batch | Total forward/backward | Motions/s | Peak allocated / reserved |
|---:|---:|---:|---:|
| 1 | 9.347 s (median, 3 runs) | 0.107 | 2,557 / 2,830 MiB |
| 2 | 9.315 s | 0.215 | 2,727 / 2,952 MiB |
| 4 | 9.124 s | 0.438 | 2,557 / 2,830 MiB |
| 8 | 9.748 s | 0.821 | 3,695 / 4,058 MiB |

## Sampler fidelity on 32 matched motions

Each candidate was compared to full 18×50 DDIM with paired source-motion
bootstrap confidence intervals (5,000 resamples, 32 source motions; rows with
unavailable prescribed sliding/airborne states have fewer sources). The table
shows candidate/reference means and paired percent change. Full detailed
measurements, confidence intervals and per-motion values are in
[`results/sampler_fidelity.csv`](results/sampler_fidelity.csv) and
[`results/sampler_fidelity_per_motion.csv`](results/sampler_fidelity_per_motion.csv).

| Metric | Full 18×50 DDIM | 18×4 DDIM | 18×8 DDIM | 18×16 DDIM |
|---|---:|---:|---:|---:|
| Sticking support speed (m/s) | 0.471 | 0.396 (−16.0%) | 0.432 (−8.4%) | 0.451 (−4.3%) |
| Sliding support speed (m/s) | 0.743 | 0.684 (−8.0%) | 0.721 (−3.0%) | 0.702 (−5.5%) |
| Airborne ankle/toe speed (m/s) | 0.664 | 0.551 (−17.1%) | 0.610 (−8.2%) | 0.645 (−2.9%) |
| Root horizontal travel (m) | 2.178 | 1.718 (−21.1%) | 1.536 (−29.5%) | 2.100 (−3.6%) |
| Whole-body joint speed (m/s) | 0.460 | 0.365 (−20.6%) | 0.339 (−26.4%) | 0.444 (−3.6%) |
| Root-relative joint speed (m/s) | 0.249 | 0.183 (−26.6%) | 0.169 (−32.2%) | 0.234 (−5.9%) |
| Root-relative joint ROM (m) | 0.290 | 0.214 (−26.2%) | 0.186 (−35.7%) | 0.277 (−4.5%) |
| Maximum ground penetration (m) | 0.0175 | 0.0130 (−25.8%) | 0.0155 (−11.5%) | 0.0165 (−5.7%) |

The 18×16 column gives a broad small reduction in movement, not a change
isolated to sticking feet. Its paired CIs exclude zero for sticking support
speed (−0.0295 to −0.0106 m/s), sliding support speed (−0.0604 to −0.0239),
airborne foot speed (−0.0320 to −0.0065), root travel (−0.1135 to −0.0467 m),
whole-body joint speed, root-relative joint speed and ROM. The 18×4 and 8×4
samplers also reduce airborne movement, articulation and root travel, so their
lower support speed is not selective. This is sampler approximation behavior
and does not establish anything about physics training or representation
quality.

Full DDIM and full DDPM are not identical. On these 32 sources, mean sticking
support speed is 0.471 m/s under DDIM and 0.371 under DDPM (paired difference
CI 0.004–0.218 m/s); root travel is 2.178 versus 2.157 m (difference CI
−0.454–0.531 m); root-relative ROM is 0.290 versus 0.249 m (difference CI
0.004–0.085 m). The inference sampler mode affects physical outputs and must
be held fixed in follow-up comparisons.

## Existing generation-quality results

The existing 256-motion quality evaluations were read from the recovery
experiment; no generation was repeated for this check. They use seed 58021,
CFG 1, 18 MAR iterations and 50 DDPM steps.

| Arm, raw update 2000 | FID ↓ | R-Prec. top1 / top2 / top3 ↑ | Matching distance ↓ | CLIP ↑ | Diversity |
|---|---:|---:|---:|---:|---:|
| A reconstruction-only | 0.9811 | 0.3008 / 0.4766 / 0.5938 | 4.3029 | 0.52775 | 8.9132 |
| B physics | 1.3579 | 0.3047 / 0.4492 / 0.5586 | 4.3824 | 0.52432 | 8.9005 |

The fixed-panel update-2000 EMA quality JSONs were unavailable for this
comparison. These values are recorded in the source experiment and are not a
quality estimate for shortened samplers.

## Interpretation and recommendation

The optimized nested-mask unroll is numerically faithful to the same sampler
when its stochastic inputs are replayed. GPU memory is not the main barrier:
the full sampler fits comfortably at batch one, but its 28–29 second
forward/backward makes a batch-64 differentiable-generation objective
impractical without a different compute strategy. A batch-64 training-objective
baseline is feasible at about 3.6 seconds/update (combined graph), but that is
not full generated-motion differentiation.

18×16 DDIM is the least expensive tested setting whose aggregate motion
measurements remain close to full DDIM (roughly 3–6% on movement metrics), at
about 9.35 seconds per single-motion forward/backward. Yet gradient alignment
to full DDIM is moderate and to full DDPM is poor on the four-motion diagnostic.
Recommendation: use 18×16 DDIM only for exploratory gradient diagnostics; do
not claim it represents the native DDPM physical gradient. A controlled
training experiment would need either substantially more compute or an
explicitly reviewed approximation to the generated-motion objective. No
approximation or new objective was implemented here.

## Reproduction commands

From repository root in the MARDM environment (actual paths and IDs may need
to be adapted to the server checkout):

```sh
PYTHONPATH=. python research/mar-differentiable-feasibility/mar_probe.py \
  --device cuda:2 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt \
  --weights raw --outer 18 --inner 16 --batch 1 --method ddim \
  --contact-source posterior --trim --checkpoint-activations

PYTHONPATH=. python research/mar-differentiable-feasibility/mar_probe.py \
  --device cuda:2 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt \
  --weights raw --outer 18 --inner 16 --batch 4 --method ddim \
  --indices 161 162 163 164 --trim --checkpoint-activations \
  --gradient-reference-method ddim
```

The runtime and fidelity CSVs plus JSON records preserve the exact measured
configuration. Large generated NPZs and checkpoint tensors are not committed.
