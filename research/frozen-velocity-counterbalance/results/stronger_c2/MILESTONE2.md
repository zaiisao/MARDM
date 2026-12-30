# Stronger C2 — mixed-timestep milestone

All three matched 64-source training batches and the separate 64-source validation batch completed for the native mixed-timestep condition. The exact B and C2 1x AdamW displacements and predicted-clean changes reproduce the earlier saved replay; model weights and optimizer moments restore exactly after every disposable step. All likelihood, gradient, displacement, and post-update motion checks were finite. Precision-gradient identities had zero maximum absolute error.

## Training-batch optimizer replay

Batch-level means across three training batches. Bracketed intervals are 95% t intervals over the three batches.

| C2 precision | Preclip norm | Clip factor | AdamW displacement | Update-vector difference vs B | Cosine vs B | Actual reconstruction Δ | Actual STICK Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 33,171 | 3.05e-5 | 0.06771 | 1.00% [0.47, 1.52] | 0.99995 | -151.84 | -0.0387 [-0.1170, 0.0396] |
| 4x | 33,173 | 3.05e-5 | 0.06779 | 3.87% [1.97, 5.78] | 0.99928 | -151.80 | -0.0387 [-0.1154, 0.0380] |
| 16x | 33,229 | 3.05e-5 | 0.06839 | 13.60% [8.18, 19.02] | 0.99123 | -151.45 | -0.0299 [-0.0997, 0.0399] |
| 64x | 34,156 | 2.96e-5 | 0.07221 | 38.65% [27.45, 49.85] | 0.93456 | -145.17 | -0.0024 [-0.0549, 0.0501] |

The actual STICK objective decreased on average at all four precisions in this mixed replay, but the batch intervals include zero. At 64x, its mean decrease was much smaller than at 1x. The actual reconstruction objective also decreased in these one-step measurements; the decrease was attenuated at 64x. These local changes are not long-run quality estimates.

## Predicted-clean change relative to B

Paired batch-level mean changes. Velocities are cm/s, root travel and clearance are cm, jitter is m/s².

| Precision | AIR speed | SLIDE speed | STICK speed | Root travel | Whole-body speed | Jitter | Minimum whole-foot AIR clearance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | +0.0080 [0.0050, 0.0111] | +0.0003 [-0.0050, 0.0056] | +0.00035 [0.00005, 0.00065] | +0.0114 [0.0052, 0.0176] | +0.0017 [0.0007, 0.0027] | +3.84e-6 [1.52e-6, 6.17e-6] | +0.00026 [-0.00011, 0.00064] |
| 4x | +0.0276 [0.0134, 0.0417] | +0.0021 [-0.0032, 0.0075] | +0.00103 [0.00017, 0.00188] | +0.0422 [0.0160, 0.0685] | +0.0062 [0.0024, 0.0100] | +1.37e-5 [6.24e-6, 2.11e-5] | +0.00089 [-0.00048, 0.00227] |
| 16x | +0.1028 [0.0482, 0.1574] | +0.0115 [-0.0120, 0.0349] | +0.00435 [-0.00019, 0.00888] | +0.160 [0.068, 0.251] | +0.0237 [0.0107, 0.0366] | +5.52e-5 [3.24e-5, 7.80e-5] | +0.00381 [-0.00035, 0.00797] |
| 64x | +0.353 [0.150, 0.557] | +0.0382 [-0.0576, 0.1341] | +0.0147 [-0.00065, 0.0300] | +0.547 [0.234, 0.861] | +0.0811 [0.0363, 0.1259] | +1.89e-4 [1.16e-4, 2.62e-4] | +0.0131 [-0.00265, 0.0288] |

Larger precision measurably shifts the AdamW update and increases several movement metrics, but the fixed-matched mixed-step effects remain small in absolute units. The strongest clear movement change is a small AIR horizontal speed increase; whole-foot clearance and SLIDE speed intervals include zero. Jitter, root travel, whole-body speed, and slight STICK speed also increase with precision.

## Reference-relative strata

Source-level paired bootstrap, measured relative to B. Counts are eligible sources with the corresponding fixed pre-update stratum. Positive `speed error reduction change` means C2 reduced error more than B; negative means it worsened that stratum.

| Precision | State / stratum | Sources | Speed-error reduction change vs B (m/s, 95% CI) | Net-displacement-error reduction change (m) |
|---:|---|---:|---:|---:|
| 1x | AIR underpredicted | 127 | +0.000125 [0.000094, 0.000162] | +0.000020 |
| 1x | AIR overpredicted | 123 | -0.000082 [-0.000113, -0.000053] | +0.000000 |
| 1x | SLIDE underpredicted | 112 | +0.000029 [-0.000020, 0.000079] | +0.000001 |
| 1x | SLIDE overpredicted | 112 | -0.000009 [-0.000043, 0.000027] | ~0 |
| 4x | AIR underpredicted | 127 | +0.000440 [0.000347, 0.000562] | +0.000072 |
| 4x | AIR overpredicted | 123 | -0.000223 [-0.000281, -0.000171] | -0.000015 |
| 4x | SLIDE underpredicted | 112 | +0.000018 [-0.000037, 0.000072] | -0.000001 |
| 4x | SLIDE overpredicted | 112 | -0.000047 [-0.000093, -0.000001] | -0.000002 |
| 16x | AIR underpredicted | 127 | +0.001645 [0.001291, 0.002094] | +0.000269 |
| 16x | AIR overpredicted | 123 | -0.000728 [-0.000907, -0.000569] | -0.000051 |
| 16x | SLIDE underpredicted | 112 | +0.000213 [0.000126, 0.000312] | +0.000005 |
| 16x | SLIDE overpredicted | 112 | -0.000140 [-0.000235, -0.000043] | -0.000006 |
| 64x | AIR underpredicted | 127 | +0.005571 [0.004390, 0.007050] | +0.000903 |
| 64x | AIR overpredicted | 123 | -0.002457 [-0.003051, -0.001922] | -0.000181 |
| 64x | SLIDE underpredicted | 112 | +0.000685 [0.000472, 0.000932] | +0.000024 |
| 64x | SLIDE overpredicted | 112 | -0.000459 [-0.000777, -0.000152] | -0.000015 |

This shows the amplitude target’s directional tradeoff directly: stronger C2 improves underpredicted AIR and SLIDE speed error, while worsening overpredicted speed error. These source intervals pool source-level observations across three batch-specific optimizer updates; they do not represent independent training seeds. The high-level optimizer intervals above use the three batches as the replicate unit.

Fixed-timestep and held-out-batch replay is still running. Do not treat this mixed-only milestone as the final precision recommendation.
