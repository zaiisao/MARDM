# Direct geometry-gradient restoration audit

## Method

Ran G0/G1/G2 at the common P0/P3 initialization and the existing NELBO J3 raw step-1000 checkpoint. Each used the same four HumanML3D train batches, seed `2026121601`, batch size 4, and timesteps 0, 4, 9, 19, 29, 39, 49. Batch captions, valid lengths, sampled geometries, and FFBS contact paths were verified identical across arms. RNG reset and timestep interception matched diffusion/estimator draws. No optimizer updates were performed. The two checkpoints were audited in parallel on RTX A6000 GPUs 0 and 2.

G0 re-applies the prior residual-only `geometry.detach()` through an audit wrapper. G1 uses the requested implementation with that detach removed. G2 detaches generated motion at the physical likelihood boundary while retaining differentiable geometry. Physical tolerances, contact states, architecture and all other logic are unchanged.

## Gradient decomposition

Norms are means over 28 batch/timestep records. Direct and indirect are geometry-posterior B gradients from G2 and G0.

| Checkpoint | G0 indirect B | G2 direct B | G1 full B | G1/G0 increase | Direct/indirect cosine | Max relative sum error | Max relative forward delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| common_init | 0.8486 | 537.5 | 537.6 | 633.5× | -0.2654 | 1.477e-07 | 4.104e-07 |
| nelbo_j3_raw_1000 | 0.1203 | 594.4 | 594.4 | 4941× | -0.179 | 1.236e-07 | 3.094e-07 |

G1 geometry-posterior B equals G0 plus G2 at every record within relative tolerance `1e-5`. A, B, −C and D forward terms match across arms within relative tolerance `1e-6`. All gradients and values are finite. The direct term dominates by several orders of magnitude; the indirect term is small and can partially oppose it.

| t | Init G0 B | Init G2 B | Init G1 B | J3-1000 G0 B | J3-1000 G2 B | J3-1000 G1 B |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.02986 | 463.4 | 463.4 | 0.1285 | 449.8 | 449.8 |
| 4 | 0.0648 | 405.6 | 405.6 | 0.2738 | 522 | 521.9 |
| 9 | 0.1532 | 475.6 | 475.5 | 0.1801 | 591 | 591 |
| 19 | 0.4219 | 652.6 | 652.4 | 0.07482 | 634.1 | 634.1 |
| 29 | 0.8861 | 807.7 | 807.7 | 0.05798 | 639.9 | 639.9 |
| 39 | 1.808 | 696.6 | 697.2 | 0.06103 | 644.4 | 644.4 |
| 49 | 2.577 | 260.8 | 261.4 | 0.06595 | 679.5 | 679.5 |

## Artifacts

- `audit_geometry_gradient_decomposition.py`: reproducible audit with A/B/−C/D norms and pairwise cosines by parameter group, individual geometry-posterior B parameter norms, and decomposition checks.
- `geometry_grad_common.jsonl`, `geometry_grad_nelbo_j3_1000.jsonl`: all 56 records.
- `geometry_gradient_aggregate.json`: aggregate and per-timestep results.
- `models/PhysMARD.py`: the only production behavior change is removal of the specified geometry detach.
