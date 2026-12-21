# Reconstruction and motion suppression

## Findings

The evidence supports several mechanisms acting together. Native reconstruction distinguishes root-only suppression on average, but its cost is modest and depends strongly on the timestep and prediction pathway. The physical terms do not all favor the same change. Full-mask prediction already loses movement at step 250, and native generation loses more. These tests do not establish a single causal explanation of the training trajectory.

## Protocol

The pinned base is `fa2c2e53acedab2a2be3b5ab39e74efe6b429caa`. See [protocol.json](protocol.json) and [manifest.json](manifest.json) for checkpoint, panel, data and atlas hashes. All five generator variants use the same frozen AE, geometry, posterior and prior. No optimizer steps or persistent weight updates were made. The 48-source fixed-plan panel is the canonical generation panel. Directional parameter tests use four sources, three timesteps and two controlled native masking ratios. Physical proxy masking remains full. Models are in evaluation mode, so dropout differs from training.

The grid scales horizontal root displacement for all joints and scales root-relative ankle displacement in XYZ, with toe translation and two-link knee IK. Initial poses and frame counts are preserved. Unreachable targets and bone deviations above 5 mm are flagged. At (0,0), horizontal root and relative foot displacements vanish, while other joints can still move. Many such poses are unreachable. The root-only slice at β=1 preserves bone lengths. Motion-space inversion retains the original heading trajectory and uses the existing RIC normalization.

Three quantities differ. Direct physical NLL evaluates the perturbed world joints. Encoded physical NLL evaluates their frozen AE encode/decode. The native prediction intervention captures the actual masked-token xstart predictions and targets from the production native loss, then adds the encoded displacement to the predictions, holding targets, conditioning, noise and masks fixed. The code checks the captured MSE against the production loss. This is a controlled prediction perturbation, not a new forward pass on perturbed training examples. The plotted combined surface sums that native intervention and direct motion NLL at λ=8.147538346047993e−8. Away from the anchor it is not an attainable joint parameter trajectory. The model-centered grids start from decoded full-mask physical-proxy predictions, re-encoded for interventions.

## Root-only landscape

On recorded motion, β=1. Differences are paired against (1,1), n=48. The native column is the controlled prediction intervention described above.

| Root speed reduction | Native MSE increase | 95% source CI |
|---|---:|---|
| 25% | 0.000440 | 0.000266–0.000667 |
| 50% | 0.001367 | 0.000859–0.002002 |
| 75% | 0.002815 | 0.001785–0.004074 |
| 100% | 0.004820 | 0.003056–0.006967 |

The recorded anchor native MSE averaged 0.00929. Thus root-only suppression is detectable, with a relatively shallow cost near the anchor. The analogous 50% reduction costs only about 0.00022 around step-250 raw proxy predictions. The aggregate combined surface has its minimum at (1,1) for all six grids among cells valid for every source. Individual source minima with α<1 occur for 2/48 at initial proxy, 5/48 at step-100 raw and 4/48 at step-250 raw. These are grid minima, not proof of global optimality. At (0,0), 30/48 recorded sources and 43/48 step-250 raw sources have a flagged geometric violation.

The direct physical NLL is not monotonic in root scaling because changing root translation changes world support velocity. Physical terms and contact transitions are separate in the saved grids. Surface and contour plots are in `figures/`. Black crosses flag invalid cells, red marks the original, orange the stationary-foot/root limit, and magenta the grid minimum. Cyan indicates a local objective descent projected off the body-speed gradient. The constant-root and constant-relative slices are α=1 and β=1. Per-source contour atlases are listed in the manifest.

## Directional evidence

The parameter diagnostic computes actual native and production proxy gradients, plus separate height, pitch, STICK, SLIDE and FREE NLL gradients. It traces world, decoded motion and predicted latent gradients and groups output layer, direct contact projection and remaining parameters. The native loss has no decoded-world graph; its parameter derivative is measured directly and its world-space derivative uses the frozen-encoder prediction intervention. Root and relative velocity coordinates are explicitly traced in `support_trace_results/`. World directions translate the whole body for root reduction and use knee IK for relative-foot reduction. The coordination direction projects sticking descent off root, relative and body movement-energy gradients. The neutral-sticking direction projects off sticking and movement gradients. These local directions need not remain on the anatomical manifold at finite size.

For t=25, full native mask, four sources, the predicted root-speed² change per unit negative parameter gradient at initialization is +0.08365 for native MSE. The λ-weighted contributions are +0.01267 STICK, −0.00303 FREE, −0.00023 SLIDE, −0.00005 height and −0.00012 pitch. At step-250 raw they are +0.20165 native, +0.00274 STICK, −0.00081 FREE, +0.00004 SLIDE, +0.000001 height and −0.000017 pitch. The local STICK direction therefore does not universally favor root suppression. It does reduce relative movement in these probes. At initialization the native relative-energy change is negative at t=5 and positive at t=25 and 45. See `direction_summary.json`, individual directional records and `figures/directional_*.png` for all timesteps, masks and uncertainty.

AdamW is not equivalent to a scaled SGD step. For the controlled t=25 full-mask batch, the hypothetical next AdamW root-energy change at initialization averaged +0.0628 (CI +0.0104 to +0.1420), versus +0.00000186 for same-lr unpreconditioned SGD. At step 250 these were +0.0205 and +0.00000407. The calculation uses saved moments, clipping and bias correction without updating weights. It is a hypothetical next step for this diagnostic batch. The actual saved raw checkpoint displacements from 0→100 and 100→250 have local root-energy projections −0.180 and −0.095 at t=25. Disposable 1% interval perturbations gave −0.182 and −0.092. These are cumulative directions, not recovered individual optimizer steps. Four sources and fixed noise cannot explain the complete stochastic trajectory.

## Local latent feasibility

At latent RMS 0.001, the projected movement-neutral physical direction lowered decoded physical NLL on 48/48 sources, mean −73.49 (CI −94.93 to −56.36). Root speed² changed +0.000005 (CI −0.000021 to +0.000028), relative speed² +0.000087 (CI +0.000030 to +0.000141), and sticking speed² −0.001146 (CI −0.001462 to −0.000869). The controlled native prediction MSE increased 0.00000423. The combined intervention decreased on 32/48 sources, mean −0.00000175. This establishes a small local trade-off, not a complete generated-motion solution. At RMS 0.01 and 0.05 the same direction generally overshot and raised NLL. Unconstrained root reduction at RMS 0.001 lowered root speed² by 0.01053 but improved physical NLL on only 28/48. See `local_and_world_summary.json` and the per-source latent probes.

## Teacher forcing versus native generation

At t=25, full native mask, the step-250 raw versus initialization root-speed change is −0.0210 m/s (CI −0.0336 to −0.0122) for native teacher forcing, −0.0813 (−0.1067 to −0.0591) for one-step full-mask xstart, and −0.1541 (−0.1949 to −0.1167) for the two-call physical proxy. The native teacher MSE is 0.01227 versus 0.01229 on this controlled panel. The original training uses variable masks and timesteps, so these values differ from the previously logged batch MSE.

| Path, t=25 where applicable | Initial root m/s | 250 raw root m/s | Initial swing m/s | 250 raw swing m/s |
|---|---:|---:|---:|---:|
| Native teacher, full mask | 0.332 | 0.311 | 1.855 | 1.779 |
| Full-mask xstart | 0.291 | 0.210 | 1.594 | 1.262 |
| Physical proxy | 0.297 | 0.143 | 1.623 | 0.872 |
| Native MAR | 0.368 | 0.149 | 1.053 | 0.653 |

The native teacher path decodes the first sampled prediction for each masked token and leaves unmasked tokens at reference values. It is a diagnostic reconstruction, not a generated sequence. The full-mask and proxy share forward noise; the proxy uses the actual two-call DDIM estimator. The native MAR rollouts reproduce the archived seeds and plans. Swing metrics omit sources without prescribed airborne transitions. The conditions differ in more than one respect, so the table cannot uniquely partition causal error among masking, reverse diffusion and MAR context.

## Answers to the research questions

1. **Does latent MSE distinguish movement?** Yes locally on average. The root-only cost increases with suppression, but is small in absolute feature-mean units near the anchor. The cost is even shallower around suppressed model predictions. This does not establish a universal velocity threshold.
2. **What does root reduction cost?** The root-only table reports the four paired costs. Changing both axes to zero is a different intervention and often geometrically invalid.
3. **Does the combined loss prefer suppression?** The aggregate valid grid minimum is the original point in every tested grid. A few source-specific minima have reduced root movement. The constructed surface cannot prove a reachable joint-training optimum.
4. **Does a preserving physical direction exist?** The local latent probe found lower physical NLL on 48/48 sources while approximately preserving root energy and slightly increasing relative energy. It also reduced sticking energy. This is a local result, not a complete native-generation solution.
5. **Does reconstruction prefer that direction?** The controlled native MSE increased slightly. At RMS 0.001 the combined intervention improved on 32/48 sources. At 0.01 and 0.05 the same linear direction overshot. The native prediction intervention is distinct from changing the full training batch.
6. **Does sticking alone drive suppression?** The local parameter gradient for STICK tends to increase root energy and reduce relative energy. FREE, SLIDE, height and pitch have distinct effects. In velocity coordinates, root and relative motion can cancel, so a smaller relative velocity need not improve sticking.
7. **Do height and pitch contribute?** Their parameter-gradient effects on root and relative energy were generally smaller than STICK at t=25 in this subset, and varied with checkpoint and timestep. They are not identically zero.
8. **Are coordination directions weaker?** The projected world-space coordination direction reduces sticking by construction at first order while holding three movement-energy derivatives near zero. It is not a constrained parameter-space update. The latent probe demonstrates local accessibility, but these measurements do not establish that the optimizer can consistently select it.
9. **Does timestep matter?** Yes. At initialization native relative-energy change under negative gradient is −0.0163 at t=5, +0.0453 at t=25 and +0.3707 at t=45. These are unit-gradient predictions on four sources, not population effect sizes. See all masks and times in the directional summary.
10. **Does AdamW change the balance?** Yes, its preconditioning and saved momentum produce very different hypothetical step magnitudes and directions from raw SGD. The actual cumulative checkpoint displacement points toward lower root energy in the proxy. Neither comparison recovers the exact per-update historical gradients.
11. **When does suppression appear?** Native teacher forcing changes modestly at t=25. It is already substantial in the full-mask physical proxy by step 250, and native rollout movement is also reduced. An inference-only explanation is insufficient.
12. **Can reconstruction serve as the velocity tiebreaker?** It can oppose root reduction in some conditions, and the local movement-neutral latent direction can improve the combined intervention. It is not a reliable guarantee under the current stochastic objective, masking and optimizer.
13. **Which hypotheses remain?** A missing physical gradient and an absolute lack of representable local corrections are contradicted within these probes. A unique attribution to AE geometry, a single likelihood term, parameter capacity or optimizer history remains unresolved.

## Historical context and limitations

The velocity-gated study found no clear advantage over full and attenuated likelihood, so removing SLIDE/FREE terms alone is not established as a fix. The physical continuation and root-detached studies showed that gradient access and reduced sliding do not ensure coordination. CAWD improved specific representation errors but did not remove training-related suppression. Direct contact conditioning and component-repair results separate signal responsiveness from native physical execution. The latent oracle demonstrated feasible corrections under its own constraints. These studies use differing checkpoints and metrics and are not pooled here.

Relevant historical records include `research/velocity-gated-physics-training/EXECUTIVE_SUMMARY.md` on its research branch, `research/cawd_ae/REPORT.md` on `research/cawd-continuous-anchor-ae`, `experiments/root_detached_physical_supervision/EXECUTIVE_SUMMARY.md` on `research/root-detached-physical-supervision`, and `research/component_repair_loop/FINAL_REPORT.md` on its research branch. The immediately preceding canonical run is documented in `research/canonical_physics_continuation/REPORT.md`.

All intervals use 10,000 source-level bootstrap draws. Repeated timesteps and masks are not independent sources. Directional results have only four sources and are exploratory. Physical NLL is a virtual observation density and can be negative. No independent training seeds, new loss, architecture, or persistent optimizer updates were used. Results are conditional on the selected panel and fixed plans.

## Native rollout physical likelihood and numerical checks

The matched correct-plan native rollout was replayed for all 48 sources per checkpoint. The following are mean sequence-summed physical NLLs, using the production likelihood and fixed plans. These are virtual observation densities, not probabilities of complete motions.

| Checkpoint | Height | Pitch | Velocity |
|---|---:|---:|---:|
| Initialization raw | 542.60 | 119.62 | 24,167.12 |
| Step 100 raw | 185.51 | −17.27 | 8,800.97 |
| Step 100 EMA | 461.40 | 84.68 | 21,429.61 |
| Step 250 raw | −198.28 | −82.14 | 3,666.31 |
| Step 250 EMA | 343.02 | 39.55 | 17,670.77 |

The lower raw-checkpoint NLL accompanies reduced movement. Per-checkpoint confidence intervals and rollout parity are in `results/validation_summary.json`. Replay root-speed differences were below the 0.0001 m/s check threshold for every source.

Physical directional finite differences at step size 0.0001 had a 95th-percentile error of 2.20e−8 after normalization by 1 + absolute analytic derivative. Native intervention finite differences at step size 0.00001 had a 95th-percentile absolute error of 4.36e−8. These checks validate the local derivatives for the tested probes, not extrapolation to finite training trajectories.
