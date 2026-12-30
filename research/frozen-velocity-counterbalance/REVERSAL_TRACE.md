# Frozen C2 velocity reversal trace: motion 9581

## Direct answer

The target AIR block itself asks for deceleration at every differentiable representation tested. The first measured sign reversal is **when the target block is summed with the other C2 blocks in the native repeated batch**: at t=12, the full C2 gradient has an accelerative directional contribution on this target speed, despite the target block contributing a decelerative one. Under the full B objective, that batch-level reversal is offset through 4x precision, but the raw combined objective flips to acceleration at 16x. Historical AdamW's first-order target-speed effect also flips at 16x. The full disposable 64x AdamW update then increases target speed by 0.655 cm/s, while B decreases it by 0.611 cm/s.

This is a cross-example gradient aggregation effect first. It is not a reversal inside the one-edge C2 likelihood, and it is not first caused by clipping or AdamW. The C2 blocks from other batch examples, especially underpredicted AIR examples, dominate the sum. Finite-step nonlinearities make the small-alpha response nonmonotonic, but do not explain the full-step direction.

## Exact target and reproduction

The checkpoint SHA-256 is `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`. The matched training batch hash is `de21178b408327916dedc33b24f857c708295a73fd70cd0369c2d55088f6f786`; source 9581 is batch item 43, replicate 1. The replay used the original batch and replica layout, conditioning, masks, sampled contact paths, geometry, noise, model RNG, optimizer state, normalizer and frozen AE. It ran on an NVIDIA RTX A6000. Checkpoint and batch provenance are in `results/reversal_trace/final/target_reproduction.json` and `server_artifact_manifest.json`.

The identified observation is the **right foot**, AIR state 0, edge 34→35, PAD support point, one edge. Both frames map to latent token 8, and that token is masked. Predicted world XZ velocity is `(0.758263, -0.087074)` m/s (76.3246 cm/s); reference is `(0.581720, 0.039199)` m/s (58.3040 cm/s). Thus it is genuinely over-speed before the update. Both prediction and reference use the same destination-state support selection. Motion is denormalized once before world-coordinate recovery.

The target block reproduces the reported values: B 75.7136 cm/s and C2 64x 76.9797 cm/s (increment +1.2661 cm/s versus B). The full precision trajectory is B 75.7136, C2 1x 75.7800, 4x 75.9937, 16x 76.6553, 64x 76.9797 cm/s, from 76.3246 cm/s at the checkpoint.

At t=12, calibrated `stick_speed_sd` is 0.03264350 m/s. With the existing posterior-variance convention, `tau_base=0.24872646` m/s and `tau_eff(64x)=0.03109081` m/s; variance is 0.0009666383 m²/s². The native repeated-batch reduction denominator is 256 (4 diffusion replicas × 64 sources). The one-edge target loss uses this same denominator.

## Local mathematics

For a singleton block, coherent amplitude is `||v||` and centered variation is identically zero. Its C2 residual is exactly the speed-magnitude Gaussian residual, `(||v||-||v_ref||)^2/(2 tau_eff²)`, up to the Gaussian normalization constant and native `/256` reduction. There is no second variation gradient or undefined norm contribution for this block.

Including `/256` and 64x precision, the XZ velocity derivative is `(0.72347027, -0.08307885)`. PyTorch autograd gives `(0.72347033, -0.08307886)`; central finite difference gives `(0.72347033, -0.08307886)`. The maximum component discrepancy is below 6e-8. The directional derivative of speed under negative target-loss gradient is `-0.72822487` (m/s per unit step), so isolated descent slows the foot. Across horizontal support velocity, world support positions, decoded representation, predicted-clean latent and the captured DiffMLP output, the target-loss/speed gradient dot product remains nonpositive. The isolated target block's parameter-space contribution is also decelerative.

This agrees with the identity `grad_u L = positive_scalar * grad_u speed` for this over-speed singleton. A decoder Jacobian cannot reverse this same-observable infinitesimal identity.

## Where the C2 sign changes

Here `D=-dot(grad(speed), grad(component))`: negative means minimizing the component locally slows the target; positive means it accelerates it. Values are for the target speed in the native parameter space, at 64x C2 precision. See the CSV for all parameter-group splits.

| C2 partition | D (m/s per unit gradient pairing) | Direction on target |
|---|---:|---|
| A. Target block | -154.125 | Decelerates |
| B. Other blocks, same foot and replica | +33.701 | Accelerates |
| C. Opposite foot, same replica | +13.170 | Accelerates |
| D. Same source, other diffusion replicas | +245.100 | Accelerates |
| E. Other sources in batch | +1627.296 | Accelerates |
| A+B+C+D+E, full C2 | +1765.121 | Accelerates |

The partition sum is +1765.142, differing from the directly computed full C2 by 0.021 (about 0.0012%), consistent with floating-point/reduction order. Most of the positive contribution comes from other sources. By movement stratum, other underpredicted AIR blocks contribute +4092.0 (accelerative on this target); overpredicted AIR contributes -1234.9; underpredicted SLIDE +12.0; overpredicted SLIDE -535.2; near-stationary blocks -414.8. These are contributions to this target's speed gradient, not standalone judgments of whether those examples improve.

For original B components, the same D convention gives reconstruction -281.807, grounded height -1.098, pitch +0.197, STICK velocity -68.455, penetration -0.0058, AIR height -0.0258; complete B is -351.158 (decelerative). The component sum is -351.195, with a 0.037 numerical/reduction residual. The complete B+C2 direction is therefore still decelerative at 1x (-323.578) and 4x (-240.838), but becomes accelerative at 16x (+90.123) and 64x (+1413.964). So the precision-dependent sign change is already present in the raw combined objective at 16x, before clipping and optimizer preconditioning.

The target block's D by nonoverlapping trainable parameter groups is MAR transformer -7.793, contact projection -0.645, other DiffMLP -113.696 and remaining parameters -31.990: every group is locally decelerative. For full C2 64x, the grouped values are MAR +185.121, contact projection +36.070, other DiffMLP +1235.870 and remaining +308.060. The largest aggregate contribution is the non-contact DiffMLP group. This attributes where the summed gradient projects onto the target-speed gradient; it does not establish that those parameters exclusively control that motion coordinate.

| Loss component | D on target speed | Main parameter-group contribution | Direction |
|---|---:|---|---|
| Isolated target C2 block (64x) | -154.125 | DiffMLP other -113.696 | Slows |
| Complete C2 (64x) | +1765.121 | DiffMLP other +1235.870 | Accelerates |
| Reconstruction | -281.807 | — | Slows |
| STICK velocity | -68.455 | — | Slows |
| Grounded height | -1.098 | — | Slows |
| AIR height | -0.026 | — | Slows |
| Pitch | +0.197 | — | Accelerates slightly |
| Penetration | -0.006 | — | Slows slightly |
| Complete B | -351.158 | — | Slows |
| B + C2 1x | -323.578 | — | Slows |
| B + C2 4x | -240.838 | — | Slows |
| B + C2 16x | +90.123 | — | Accelerates |
| B + C2 64x | +1413.964 | — | Accelerates |

## Optimizer and finite-step trace

`dot(grad(speed), delta_theta)` is the first-order predicted speed change in m/s; negative slows. “Incremental” is the same quantity for C2 update minus B update.

| Direction | B predicted change | C2 1x | C2 4x | C2 16x | C2 64x |
|---|---:|---:|---:|---:|---:|
| Raw negative gradient × LR | -0.007023 | -0.006472 | -0.004818 | +0.001799 | +0.028266 |
| Globally clipped gradient | -5.90e-6 | -5.38e-6 | -3.67e-6 | +7.65e-7 | +3.53e-6 |
| Fresh-state AdamW | -0.023054 | -0.019080 | -0.007948 | +0.010726 | +0.024347 |
| Historical AdamW | -0.005884 | -0.004951 | -0.002256 | +0.003458 | +0.006824 |
| Incremental historical AdamW vs B | — | +0.000933 | +0.003628 | +0.009342 | +0.012708 |

Thus neither clipping nor historical AdamW creates the first reversal: the raw combined objective has already flipped by 16x. Clipping multiplies each total gradient by a positive scalar and preserves its sign. AdamW changes magnitudes/directions in parameter space but keeps the 16x and 64x target-speed tangent accelerative here. The historical first moment changes B from -0.0060849 with first moment removed to -0.0058841, and C2-64 from +0.0067324 to +0.0068240; it is not the cause of the sign flip. Removing the second moment yields very large, incomparable displacement norms (8.47 and 9.65 versus about 0.10) and reverses these tangent signs; this is a sensitivity diagnostic, not a plausible training update.

The actual same-input finite evaluation is nonlinear at small interpolation values:

| alpha | B target speed (cm/s) | C2-64 target speed (cm/s) | C2-64 minus B (cm/s) |
|---:|---:|---:|---:|
| 0 | 76.3246 | 76.3246 | 0.0000 |
| .001 | 76.3204 | 76.3559 | +0.0355 |
| .01 | 76.3342 | 76.2978 | -0.0364 |
| .02 | 76.2326 | 76.3118 | +0.0792 |
| .05 | 76.2484 | 76.2888 | +0.0405 |
| .1 | 76.2631 | 76.3882 | +0.1251 |
| .5 | 75.9256 | 76.6419 | +0.7163 |
| 1 | 75.7136 | 76.9797 | +1.2661 |

At alpha 1, the measured change from checkpoint is -0.6110 cm/s for B and +0.6551 cm/s for C2-64. The differential is +1.2661 cm/s. At small alpha it is nonmonotonic, so the exact first finite alpha at which the measured difference becomes persistently positive is not established by these points; the first-order C2-minus-B tangent is positive. This separates the gradient-level cause from finite-step curvature.

The original replay's reported full parameter displacement norms are B 0.095345, C2 1x 0.095460, 4x 0.095809, 16x 0.095081 and 64x 0.093915. The attribution extension, which preserves absent (`None`) gradients when restoring AdamW state, measures norms about 5.6% larger (B 0.100699; C2-64 0.098829). It matches the checkpoint digest, preclip gradient norms, update cosine (0.550804), optimizer restoration check, and the actual target speed at alpha 1 exactly. The global norm/update-vector discrepancy remains unresolved; the existing replay values are retained as the original global summary, and the target-speed conclusions rely on matched scalar evaluation and directional derivatives, which reproduce. Full diagnostics are in `optimizer_interpolation.csv`.

## Same-source replication

These are two additional cases from source 9581 and the same matched batch, not independent-source replications.

| Case | Reference | Checkpoint | B | C2-64 | C2-64 − B | Target-block D / full C2 D |
|---|---:|---:|---:|---:|---:|---:|
| AIR, t=24, right foot (cm/s) | 58.3040 | 66.0691 | 65.8630 | 67.3889 | +1.5259 | -34.770 / +2700.219 |
| SLIDE, t=40, left foot (cm/s) | 15.6301 | 26.5091 | 25.2877 | 26.6883 | +1.4006 | -16.545 / +388.931 |

Both singleton target losses request deceleration, while the full batch C2 contribution points toward acceleration. At t=24 B+C2's raw sign changes at 4x; at t=40 it changes at 16x. These checks support the same mechanism in these saved cases only. No independent source IDs or mixed-timestep example were run, so no population claim follows.

## Conclusion and scope

For motion 9581 at t=12, an already-too-fast foot begins receiving a net acceleration request **at the C2 batch sum**, because other C2 observations—principally underpredicted AIR blocks from other sources—have parameter gradients that project as acceleration on this target. The isolated target likelihood is mathematically correct. The original B gradient counteracts the aggregate effect through 4x, but not 16x. Clipping is not the first reversal; historical AdamW retains the reversal; the full finite update confirms the actual speed increase. Small-alpha finite effects are nonlinear and not monotone.

No training, persistent optimizer update, checkpoint change, production likelihood change or model change was made. Model weights and optimizer state were restored/verified. The remaining limitation is the roughly 5.6% full displacement norm discrepancy between the independently instrumented optimizer replay and the original replay summary; it does not change the reproduced target speed endpoints or signs, but warrants caution when interpreting global displacement magnitude.
