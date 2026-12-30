# Population-level C2 gradient interference trace

## Milestone 1 — eligibility and finite-outcome consistency

This initial milestone uses only the saved mixed-timestep replay summaries. It does not yet make a causal gradient attribution claim. The causal replay across the four batches is in progress.

### Exact consistency check

Eligibility was reconstructed by joining the `mixed`, rho=.25 source-level directional rows to the C2 source movement summaries. A source/state family is retained when the count of overpredicted blocks agrees across the two records and every applicable overpredicted block has a C2 speed-scale derivative requesting deceleration. The original summaries do not expose a separate degeneracy count for just the overpredicted subset; zero-speed degenerate blocks cannot be overpredicted, so this limitation does not include selected fast blocks.

| Split | State | Precision | Eligible sources | Already-fast sources that accelerate more than B |
|---|---|---:|---:|---:|
| Train, pooled three batches | AIR | 1x | 64 | 46 |
| Train, pooled three batches | AIR | 4x | 64 | 54 |
| Train, pooled three batches | AIR | 16x | 64 | 58 |
| Train, pooled three batches | AIR | 64x | 64 | 57 |
| Train, pooled three batches | SLIDE | 1x | 98 | 58 |
| Train, pooled three batches | SLIDE | 4x | 98 | 59 |
| Train, pooled three batches | SLIDE | 16x | 98 | 60 |
| Train, pooled three batches | SLIDE | 64x | 98 | 65 |
| Validation | AIR | 64x | 25 | 21 |
| Validation | SLIDE | 64x | 29 | 17 |

The requested counts reproduce exactly. Among eligible overpredicted source/family cases where B would not accelerate, C2 64x changes the outcome to acceleration for 15/21 AIR cases and 17/43 SLIDE cases in training. These are actual one-step movement outcomes, not parameter-gradient causal attribution.

Per-replicate training counts and all tested precisions are in `results/population_reversal_trace/eligibility_and_outcomes.csv`. The reproduction command is:

```bash
/disk4/anaconda3/envs/MARDM/bin/python research/frozen-velocity-counterbalance/reproduce_population_counts.py
```

### Scope and next step

The four mixed batches remain the target population: three train batches and one separate validation batch, each 64 sources with the original four diffusion replicas. Saved motion artifacts retain per-block movement records, but the original experiment did not save full parameter-gradient tensors. The next milestone therefore requires frozen native forward/backward replay on the existing batches. No training or persistent optimizer update is performed.
