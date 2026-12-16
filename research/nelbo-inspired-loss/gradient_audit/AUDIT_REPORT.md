# NELBO-inspired objective gradient audit

## Protocol

Ran the attached audit on GPU 0 (NVIDIA RTX A6000), using the MARDM Python environment. Each configuration has 4 batches × 7 fixed timesteps = 28 records. Seed 2026121601, batch size 4, timesteps 0, 4, 9, 19, 29, 39, 49. Captions and valid lengths match exactly across all four outputs. No optimizer steps were run.

Common initialization: S2-B base + P0 EMA + P3 checkpoint + AE. The trained configurations load each branch's raw J3 step-1000 delta/posterior. Checkpoint identities follow `research/nelbo-inspired-loss/results/run_manifest.json` and the old J3 manifest.

| Checkpoint | SHA-256 |
|---|---|
| S2-B base | `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57` |
| P0 EMA initializer | `7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5` |
| P3 posterior | `25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7` |
| AE | `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79` |
| Old J3 raw step 1000 | `ce046cbc71fde0fdff42ec75d70351298617e8ee23aaaedfdf192926cfdfbbf8` |
| NELBO J3 raw step 1000 | `d255fb4bf91f14fa7d6472d16d14444e0e3a301dde8e2b59a61c5153fca69763` |

## Aggregate gradient norms

Values are mean Euclidean gradient norms over all batch/timestep records. `B / -C` is the mean per-record norm ratio for geometry-posterior parameters; `B / A` is the ratio of mean norms for generator parameters. Norms across different parameter groups should not be directly compared.

| Configuration | Geometry B | Geometry −C | Geometry B/−C | Generator A | Generator B | Generator B/A | Generator cos(A,B) | Geometry cos(B,−C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old_common_init | 3.01e-08 | 257 | 1.27e-10 | 0.00988 | 0.0018 | 0.182 | -0.0366 | -0.103 |
| nelbo_common_init | 0.849 | 515 | 0.00181 | 7.43e+04 | 2.05e+04 | 0.276 | -0.0366 | -0.103 |
| old_j3_raw_1000 | 5.37e-08 | 344 | 1.59e-10 | 0.0108 | 0.00715 | 0.665 | 0.121 | 0.139 |
| nelbo_j3_raw_1000 | 0.12 | 726 | 0.000176 | 1.43e+05 | 2.37e+03 | 0.0166 | 0.0172 | 0.00932 |

## Timestep dependence

Generator `B/A` is a ratio of mean norms at each timestep. Geometry `B/−C` is likewise a ratio of mean geometry-posterior norms. Cosines are averaged across the four batches.

| t | Old common gen B/A | NELBO common gen B/A | Old J3 gen B/A | NELBO J3 gen B/A | NELBO common geometry B/−C | NELBO J3 geometry B/−C | NELBO common gen cos(A,B) | NELBO J3 gen cos(A,B) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.04 | 0.0066 | 7.22 | 0.0032 | 5.8e-05 | 0.000177 | -0.0336 | 0.112 |
| 4 | 0.729 | 0.295 | 2.02 | 0.183 | 0.000126 | 0.000377 | -0.0408 | 0.0519 |
| 9 | 0.232 | 2.03 | 0.679 | 0.811 | 0.000298 | 0.000248 | -0.0568 | 0.00952 |
| 19 | 0.0996 | 17.6 | 0.177 | 2.49 | 0.00082 | 0.000103 | -0.0522 | -0.0323 |
| 29 | 0.0665 | 80.1 | 0.0569 | 4.87 | 0.00172 | 7.99e-05 | -0.0339 | -0.0106 |
| 39 | 0.0369 | 290 | 0.014 | 10.4 | 0.00351 | 8.41e-05 | -0.0145 | -0.00621 |
| 49 | 0.00596 | 6.8e+03 | 0.00126 | 225 | 0.00501 | 9.09e-05 | -0.0243 | -0.00345 |

## Findings

- **B-to-geometry-posterior signal is restored by removing `c_PIDM`/inverse-variance suppression.** At common initialization, geometry B rises from about `3.0e-8` on 06-physmard to `0.85` on the NELBO branch (about 28 million-fold). After J3 step 1000 it is about `5.4e-8` versus `0.12` (about 2.2 million-fold). So the former effectively absent B gradient is no longer absent.
- **B remains much smaller than −C for the geometry posterior.** On NELBO common initialization, mean B/−C is about `1.8e-3`; after J3 step 1000 it is about `1.8e-4`. −C still has roughly 550× and 5,800× the B norm, respectively. The exact ratio is timestep-dependent and highest at later t in the common-init run.
- **Generator A and B are comparable only over part of the timestep range.** At NELBO common initialization, B/A rises from `0.0066` at t=0 to `0.29` at t=4 and `2.0` at t=9, then greatly exceeds A at later timesteps. After J3 training it is `0.0032`, `0.18`, `0.81`, `2.5`, and continues rising through `225` at t=49. Thus the aggregate is not uniformly balanced; high-timestep A gradients become much smaller than B.
- **No strong consistent A/B directional conflict appears for the generator.** Mean generator cosine is near zero on the NELBO branch (about `−0.037` at common init and `0.017` after J3); timestep means also stay close to zero. This indicates mostly weak alignment/near-orthogonality in the aggregate, with mild sign changes rather than systematic opposition. Geometry-posterior A/B cosine is also near zero on average.
- **Interpretation caveat:** The 06-physmard compatibility fallback mirrors its original training reductions, which average contact likelihood and KL across flattened feet; the NELBO helper sums the two feet per sequence before averaging. Consequently, old-versus-new −C/D magnitudes and ratios are not strictly apples-to-apples. The large B suppression difference remains clear, but absolute −C comparisons should be read within each branch. A and B also have different objective units/scaling by construction.

## Files and compatibility note

- `audit_nelbo_gradients.py`: attached script with two narrowly scoped 06-physmard compatibility paths (old helper implementation and old P0 loader metadata lookup); no objective or model code was changed.
- `old_common_init.jsonl`, `nelbo_common_init.jsonl`, `old_j3_raw_1000.jsonl`, `nelbo_j3_raw_1000.jsonl`: full per-batch, per-timestep diagnostics.
- `aggregate.json`: machine-readable aggregate and per-timestep summaries.
- Branch identities: old `06-physmard` at `0614f35a414992062a3ea3b43a12d2554de028e0`; NELBO checkout at `871dcd1` before this audit commit.
