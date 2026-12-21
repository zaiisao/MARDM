# Canonical objective correction

## Outcome

The shared-prediction implementation, length-aware encoding and contact-prior inference are verified. The frozen checkpoints and historical objectives remain available. This campaign performed no training. The corrected objective is a generation regularizer, not a manuscript ELBO. Its scientific effectiveness in native generation remains untested.

## Corrections

* The selected joint objective now decodes exactly the same clean latent used for reconstruction. It uses one sequence timestep and the same context, noise and contact plan. The default historical profile still selects the separate-prediction NLL. The corrected profile is selected by load_canonical_profile or configure_canonical_objective in physmard_direct_profile.py.
* Grounded height, flat pitch, sticking velocity and unilateral penetration are generation-side penalties. Airborne height, non-flat pitch and SLIDE/FREE velocity no longer pull toward statistical means. The original frozen contact likelihood, all seven states and all 49 transition classes remain intact.
* Each sequence is normalized by valid support before the batch mean. The denominator includes non-violations and non-applicable states. Reconstruction is normalized by valid tokens and channels, so masked fraction still affects the contribution. Details and equations are in EQUATION_TO_CODE_AUDIT.md.
* AE encoding now has a length-aware path. Contact-prior calls use individual-length groups in posterior and deployment inference, including Stage II distillation evaluation. CanonicalAdapter uses the corrected encoder and source/crop/seed keyed paths. Historical Adapter mode remains available for old experiments.

## Numerical evidence

The matched 48-source panel uses a 7 by 7 displacement grid, recorded motion and initialization, 100 and 250 raw/EMA predictions. Each grid perturbs horizontal root displacement and root-relative foot displacement with knee IK. Invalid or unreachable geometry is flagged. The shared and historical objectives use matched inputs, but have different physical units and coefficients, so their numerical totals are not directly comparable. Historical physical estimates are independently sampled. The historical reconstruction intervention holds its original noisy input and target fixed. Source-level results and paired bootstrap intervals are in results/summary.json and results/landscapes.

Reducing root displacement by 50% at fixed relative displacement increased shared reconstruction by 0.002140 (95% source bootstrap CI 0.001377–0.003124) around recorded motion, and 0.000622 (0.000393–0.000878) around step-250 raw predictions. Each estimate uses 48 sources. The correction therefore supplies a measurable local opposition to root suppression, with a smaller penalty around the suppressed checkpoint. The recorded displacement is encoded as a latent delta and added to the matched model prediction before scoring reconstruction. These are controlled prediction interventions, not observed training steps.

The minimum aggregate corrected combined grid cell among cells valid for every source was alpha=1.25, beta=1 for recorded, step-100 raw and step-250 raw. It was alpha=1, beta=1 for initialization and both EMA checkpoints. A coarse grid over constructed displacements cannot establish a globally optimal or reachable training solution. The per-source PDF atlases and invalid-cell flags are listed in atlas_manifest.json.

At RMS 0.001, a latent physical descent direction projected off root, relative-foot and body speed-squared gradients reduced the corrected physical penalty on 48/48 sources. Mean change was −4.5515 (CI −5.1448 to −3.9607). Reconstruction changed −0.00001837 (CI −0.00002152 to −0.00001511). Root speed² changed +0.0000129 (CI −0.0000029 to +0.0000293), relative-foot speed² +0.0000618 and body speed² +0.0000406. This is approximate local feasibility in latent space. It does not show that a parameter update or native MAR rollout can realize the direction. At RMS 0.01, 46/48 improved and movement changed more.

At t=25 and full mask, reconstruction descent increased root speed² on 3/4 sources at initialization and 4/4 at step 250 raw. The physical gradient had heterogeneous effects. The four-source directional probes span t=5,25,45 and half/full masks. Their uncertainty is large. With historical saved AdamW moments, the hypothetical next corrected-objective step changed root speed² by +0.0530 at initialization (CI −0.0660 to +0.2131) and +0.0692 at step 250 raw (CI +0.0159 to +0.1488). The corresponding clipped SGD estimates were +0.00000413 and +0.00001183. These are linear predictions on four fixed sources, with historical optimizer states, not actual corrected-objective training. See results/adam_probe.json, results/world_trace.json and directional_gradients.png.

## Calibration

Eight train-only length-stratified batches of 16 use training-mode MAR corruption, stratified sequence timesteps and frozen upstream models. Source-caption keyword coverage includes walking, standing, running, jumping, sliding and dancing, with sparse sliding and dancing coverage. The keyword labels are source-level proxies. The median reconstruction/physical gradient-norm ratio is 0.00012855339414233533. The old 8.147538346047993e−8 coefficient is not inherited. Per-component norms, timestep ranges, movement derivatives and hypothetical clipped first-step AdamW changes are in calibration.json and calibration_weighted.json. The latter uses the selected coefficient. Fresh AdamW movement predictions averaged −0.01936 root speed² change across these training batches, warning that scale matching alone does not prevent suppression.

## Length and checkpoint compatibility

On source 010390, padding changed the historical encoder by up to 0.4484 latent units and decoded world RMS by 0.00168 m. The corrected encoder matched independent encoding exactly. Historical prior initial and valid-edge log probabilities changed by up to 1.175 and 5.894, while grouped inference matched exactly. The posterior maximum probability difference fell from 0.291 to about 1.0e−7. The sampled paths happened to agree for this particular uniform draw.

Across the 48-source panel in batches of four, historical versus corrected target RMS averaged 0.309. Paired full-mask predictions at t=25 changed by RMS 0.308, 0.304 and 0.284 for initialization, step 100 and step 250 raw. This is a substantial input/target distribution change under the tested batching. It does not imply improved compatibility or generation. The old checkpoints are loadable unchanged, and native generation does not use the encoder. Further training would need to account for the changed targets and plan sampling. See results/compatibility.json.

## Verification and limitations

The real-checkpoint integration test recorded one prediction, one decode, finite gradients in 171 trainable tensors, and nonzero direct projection and output-layer gradients. Native-only legacy parity passed. The focused and relevant historical tests passed 41 tests, and the frozen v2.1 independent suite passed 25. The superseded v2 suite has five failures both on the untouched base and this implementation; its contracts are not a new regression. No optimizer was stepped. The existing checkpoint hashes and locations are in research/reconstruction_motion_preservation_diagnostic/manifest.json.

Constant physical scales are retained as units for the new penalties. Their adequacy across diffusion noise levels is unresolved. Removing non-sticking penalties also removes explicit enforcement of a particular sliding or airborne motion pattern. Reconstruction and conditioning must supply those semantics. A local latent direction and passing tests cannot establish motion-preserving learning. LO-04 and LO-07 remain open.

## Reproduction

Run from the repository root with PYTHONPATH set to the root, PYTHONDONTWRITEBYTECODE=1 and the MARDM environment. Modules under research.canonical_objective_correction provide calibrate, integration, length_audit, compatibility, landscapes, directions, adam_probe, latent_probe, summarize, plot, plot_directions and source_atlas. GPU probes use CUDA devices 0 and 2 on the original host. Recreate calibration with the default coefficient 1, then rerun with its reported coefficient and a different output path. Fixed-input grid results can be reweighted by reweight after calibration. The contour markers show the original, stationary limit, valid-grid minimum, invalid cells and constant-coordinate slices. Source atlases are stored on server storage with checksums in atlas_manifest.json. No persistent optimizer updates occur.
