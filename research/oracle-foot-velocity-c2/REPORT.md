# Rapid oracle foot-velocity conditioning diagnostic

## Result

Ten matched continuation updates per arm did not show that this simple oracle input yields a useful selective correction to foot-speed amplitude. The correctly conditioned arm changed validation motion only slightly: its source-clustered mean AIR/SLIDE speed absolute-error change versus the same checkpoint with zero input was **−0.0001 cm/s** (95% paired source-bootstrap CI **[−0.0208, +0.0229]**, 46 eligible source motions). The fraction of blocks moving toward the fixed reference category changed by **+0.0032** (CI **[−0.0108, +0.0162]**). This is inconclusive and practically near zero.

The velocity input did cause a small global speed reduction in B: **−0.044 cm/s** (CI **[−0.086, −0.006]**), but did not improve the aggregate amplitude error. The shuffled-input control also reduced speed (**−0.027 cm/s**, CI **[−0.053, −0.004]**) with no reliable amplitude-error benefit. Arm C similarly showed no selective benefit from correct input. Arm A was exactly invariant to all input interventions because its projection remained zero.

On the validation blocks for B, the descriptive split was mixed: correct input improved mean absolute error by **0.039 cm/s** for baseline-overpredicted AIR blocks, but worsened it by **0.011 cm/s** for underpredicted AIR blocks. SLIDE changes were smaller still. Thus the probe did not establish that the model both slows excessively fast feet and accelerates excessively slow feet. The absolute changes are tiny relative to the roughly 19 cm/s average AIR/SLIDE block error.

## Setup and verification

- Started from the requested P checkpoint at update 2000, epoch 6, offset 5440; SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`.
- Ran A (zero), B (recorded horizontal support velocity), and C (frame-wise shuffled velocity) for exactly ten updates each, through global update 2010. The shared objective was the existing reconstruction + physical likelihoods + native C2 amplitude term at `c_PIDM=0.0003890523122530724`; C2 stayed at nominal 1× precision.
- The input is four frames per token, ordered `[left vx, left vz, right vx, right vz]` per frame, in world m/s. Velocity uses the existing C2 destination-state support-point convention. Input is detached and training-only; no recorded velocity is given to generation.
- Initial zero-projection predictions and objective components matched exactly. Velocity alignment error was 0 m/s; frame 0 and padding were zero. Projection gradient norm was 0 for A, 348.28 for B and 327.25 for C on the preflight draw. Physical gradients reached shared generator parameters (norm 105.05).
- Per-update data, index, timestep, state, geometry, and forward RNG hashes matched across the three arms. All runs completed on separate NVIDIA RTX A6000s; the ten optimizer updates took about 57–59 seconds per arm.
- At +10, the raw projection norms were 0 (A), 0.1276 (B) and 0.1263 (C); EMA norms were 0, 0.000862 and 0.000859. The shared global clip multiplier at the final update was about `2.83e-5` in all arms. The projection learned nonzero weights in B/C but the behavioral input response remained very small.

## Diagnostic panel

At update 2010, the same fixed training and validation draws were evaluated under zero, correct, shuffled, 0.5× correct and 1.5× correct input. We reused the existing C2 reference-amplitude block definitions and fixed the under/over category using the zero-input update-2000 prediction. Validation had 46 source motions with eligible AIR/SLIDE blocks; block-level uncertainty was clustered by source motion (not by adjacent frame or diffusion replica). The validation zero-input mean absolute speed error was 19.10 cm/s across the eligible AIR/SLIDE blocks.

The 0.5×/1.5× intervention was not monotonic in the direction of lower error. Correct versus shuffled input also did not produce a consistent advantage. Train-draw results were similarly small and did not agree consistently in sign with validation. This short run therefore finds no evidence that the added projection learned a robust correction policy; it does show that the projection can receive gradients and acquire nonzero weights.

## Artifacts

- Exact preflight checks: [`results/preflight.json`](results/preflight.json)
- Update and checkpoint summary: [`results/training_summary.json`](results/training_summary.json)
- Per-source, per-foot, state-family probe measurements: [`results/oracle_probe_per_source.csv.gz`](results/oracle_probe_per_source.csv.gz)
- Paired source-cluster bootstrap changes: [`results/oracle_probe_paired.json`](results/oracle_probe_paired.json)
- Full block-level probe table is retained on the research server at `/disk2/janine/mardm_oracle_foot_velocity_c2/oracle_probe_blocks.csv.gz`.
- Raw and EMA update-2010 checkpoints remain on the server under `/disk2/janine/mardm_oracle_foot_velocity_c2/{A,B,C}/` and are not committed.

This is one short continuation from one training checkpoint. It is not evidence that oracle velocity conditioning cannot help with longer learning, and it does not justify a longer run on these results alone.
