# Frozen validation-batch self-projection (preliminary)

The independent validation batch (replicate 3, 64 sources) has completed a disposable projection replay. This is a **self-projection** result: its constraints were built from these same validation examples. It is not held-out evidence and is not combined with the previously pushed training-built held-out updates.

## Replay and solver checks

- Checkpoint SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`; update 2,000, epoch 6, offset 5,440.
- Device: NVIDIA RTX A6000.
- 250 source × foot × family × frozen speed-category constraints; projection subset: final DiffMLP layer, 7,344,128 parameters. Contributions from parameters outside the subset were held fixed.
- Full-update solver: reported success; 110 active constraints, maximum primal violation `8.91e-9`, stationarity residual `5.12e-19`, zero zero-gradient constraints.
- Increment-only solver reported `success=false` despite a small maximum violation (`4.47e-8`) and stationarity residual (`2.73e-21`). Treat that solver status as unresolved pending examination of its termination criteria.
- Model weights and optimizer state restored exactly. All finite-displacement predictions were finite.

## Actual same-batch speed-error changes

Negative values reduce absolute speed error; positive values increase it. These are block-weighted descriptive values, not independent-frame confidence intervals.

| Family and frozen category | Ordinary error change (cm/s) | Constrained-full (cm/s) | Fraction improved: ordinary → constrained |
|---|---:|---:|---:|
| AIR underpredicted | -0.129 | -0.060 | 76.1% → 67.6% |
| AIR overpredicted | +0.085 | +0.014 | 30.5% → 45.2% |
| SLIDE underpredicted | -0.032 | -0.033 | 59.4% → 58.9% |
| SLIDE overpredicted | +0.027 | -0.017 | 39.8% → 51.9% |

The constrained full proposal retained essentially the same global displacement norm (`0.070771` versus `0.070760`) and had cosine `0.999772` with the ordinary proposal. Thus, on this self-projected batch, the direction changed without materially shrinking the global step. The result shows a trade-off: less worsening on overpredicted AIR, but weaker correction of underpredicted AIR. It does not establish transfer to independent examples.

The constrained incremental-C2 candidate was nearly indistinguishable from ordinary (`0.070760` displacement norm, cosine `1.000000`); this batch does not show a material effect from constraining only the marginal C2 displacement.

## Scope

This is one batch-level diagnostic only. The three training batches remain in progress. The final-layer subset and grouped constraints are narrower than the requested full-generator individual-block projection. No training or persistent optimizer update was performed.
