# Progress: first frozen replay

The first 64-source mixed-timestep training replay completed on an NVIDIA RTX A6000 using raw checkpoint weights (SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`). The run verified exact model and AdamW-state restoration. The selected parameter subset was exactly `DiffMLPs.net.final_layer.linear.weight` and `.bias` (918,016 parameters); selected ordinary displacement norm R was 0.0041666065.

The five objective groups had 50,452 STICK edges (64 sources), 3,149 AIR overspeed edges (44 sources), 3,164 AIR underspeed edges (46 sources), 480 SLIDE overspeed edges (34 sources), and 345 SLIDE underspeed edges (28 sources). The normalized Gram condition number was 4.25 and effective rank 4.22. The regularized solve residual was 1.79e-15 and all five predicted derivatives at R were approximately -4.542e-4.

For this replay, finite objective changes (post minus pre) were:

| Arm | STICK | AIR fast | AIR slow | SLIDE fast | SLIDE slow |
|---|---:|---:|---:|---:|---:|
| Ordinary AdamW | +2.42e-6 | +4.31e-4 | -1.479e-3 | +1.592e-4 | -1.335e-4 |
| Arithmetic average | -2.923e-5 | -1.821e-3 | -1.822e-3 | -5.356e-3 | -4.063e-3 |
| Joint, retain outside AdamW | -4.165e-4 | -5.303e-5 | -1.886e-3 | -9.093e-5 | -6.730e-4 |
| Joint, selected layer only | -4.205e-4 | -4.186e-4 | -4.162e-4 | -3.857e-4 | -4.683e-4 |

These are group objective changes, not individual target success rates. The symmetric finite-difference checks showed noticeable disagreement for some objectives at the tested small displacements; the compact CSV retains both epsilon levels and will be discussed before drawing conclusions.

The exact compact replay metadata, group-gradient summaries, and finite-difference values are in `results/train_r0/`. This is an interim milestone; held-out and target-level paired analysis remain in progress.
