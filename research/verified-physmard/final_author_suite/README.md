# PhysMARD proposed supplemental test suite (clean-room authored)

Status: frozen proposal; not executed against production. This package specifies tests through the supplied `physmard_contract` ABI only. It does not implement production formulas as replacement code. Normative source order and all inherited v1 tests remain unchanged. CPU float64 synthetic cases are preferred; no training, checkpoint file I/O, downloads, optimizer updates, or GPU runs are proposed.

## Proposed test modules

### `test_inputs_and_padding.py`

- `test_invalid_valid_geometry_is_rejected`: for each public validated geometry boundary, submit zero ankle-to-toe length, vertical direction, undefined flat-angle denominator, and nonfinite valid coordinates. Require explicit `ValueError`/`RuntimeError`; do not assert a fallback frame.
- `test_finite_padding_does_not_change_valid_observation_results`: compare a clip alone with the same valid prefix plus different finite padded ankle/toe/joint values. Compare valid B components, C log evidence, valid marginals, and valid gradients; padded score/gradient contributions must be zero. Include heterogeneous lengths and at least two batch rows.
- `test_nonfinite_padding_is_reported_as_unsupported`: documentation-only contract gap; no pass/fail expectation on output. The accepted ABI only guarantees arbitrary finite padding.
- `test_geometry_encoder_requires_two_frames`: F=1 explicitly errors; F=2 with known interval verifies feature velocity at frame zero repeats the first interval. A separate statistic fixture checks valid training frames only and labels the manuscript zero-first convention discrepancy as a question, not an alternate assertion.

### `test_posterior_and_paths.py`

- `test_posterior_noise_is_reparameterized_per_foot`: inject distinct epsilon rows for left/right and two examples. Check returned geometry against supplied `mu + L epsilon` and verify no unrelated foot/example broadcasting.
- `test_posterior_draws_replay_and_batch_permutation`: same injected noise yields same geometry; permuting batch inputs/noise permutes outputs exactly.
- `test_ffbs_uses_one_coherent_path_per_foot`: tiny explicit positive chain; use enumerated exact path probabilities as oracle, fixed RNG, and predeclared 5-SE multinomial tolerances over 20,000 draws. Compare path counts, marginal frequencies, and adjacent correlation; independent-frame sampling should fail correlation assertion.
- `test_path_rng_is_row_local_and_seeded`: changing a different row's supplied path RNG must not change the first row; replay identical RNG, check impossible transitions never sampled. If ABI cannot express row-local RNG, record a required seam rather than use global randomness.
- `test_geometry_noise_and_path_are_paired`: spy sample inputs ensure each path draw is conditioned on exactly its corresponding sampled geometry, with no cross-row/side broadcast.

### `test_physical_observations.py`

- Independent scalar Gaussian NLL oracle: `0.5*((x-mu)/sd)**2 + log(sd) + 0.5*log(2*pi)`; vector oracle sums coordinate-wise terms. Test zero error, one-sigma residual, negative valid NLL, two-dimensional `[3,4]*sd` velocity, unequal scale and nonzero mean.
- `test_velocity_transition_edges`: frame 0 contributes no velocity; F=1 returns zero velocity component; F=2 has one edge. Confirm destination-state support is used in both neighboring observations, and both horizontal Gaussian normalizers are counted.
- `test_B_is_sequence_sum_then_batch_mean`: two examples with different valid lengths and asymmetric feet; hand-sum valid frame/edge contributions per sequence, then average sequences. Duplicate a sequence versus duplicate a valid frame to demonstrate distinct edge counts.
- `test_B_geometry_and_calibration_detached_but_motion_live`: retain graph through generated joints, assert zero/no direct gradient to geometry and calibration leaves, finite nonzero motion gradient for nonstationary residual. Separately assert recorded C gradients reach geometry/scales.
- `test_C_and_B_value_relation`: for fixed geometry/scales/paths, compare sequence-summed B to negative selected observation log scores excluding chain prior; do not add a frame normalization.

### `test_vlb_and_terms.py`

- `test_A_variable_length_selected_token_reduction`: injected per-token Gaussian NLL, valid lengths, masks, and uniform timestep probability. Oracle multiplies sampled token terms by T, sums selected positions per sequence, averages replicas then examples. Include lengths 1 and 3 and ensure padded tokens are never selected or differentiated.
- `test_A_t0_decoder_nll_and_positive_time_reverse_KL`: use injected scalar Gaussian parameters to compute t=0 normalized decoder NLL and t>0 analytic reverse KL independently. Check no additional diffusion multiplier. Require independent A and B randomness inputs.
- `test_compose_signed_C_once`: table-driven J0-J3 compositions; `A+B-C+D` with signed log-evidence C. Check coefficient signs and no hidden weights.
- `test_C_and_D_ownership`: isolate leaves and verify C reaches posterior/contact prior/physical tolerances but not generator/population; D reaches posterior/population only. Verify per-foot `max(KL-.1,0)` before bilateral sum and sequence mean using KL fixtures .05/.10/.20.
- `test_proxy_two_call_graph`: spy verifies two deterministic DDIM calls use `(z,timestep,condition)` and both remain on graph; frozen decoder parameters stay grad-free while latent input receives gradient.

### `test_optimizer_ema_checkpoint.py`

- `test_group_membership_is_disjoint_complete_and_arm_specific`: compare named ABI groups to `requires_grad`; J0/J1 generator-only, J2/J3 configured posterior additions; frozen encoder, decoder weights, text encoder, teacher excluded as specified. Do not run optimizer.
- `test_disposable_policy_update`: use isolated scalar/tiny parameters only to show allowed groups change under an SGD arithmetic fixture and frozen values do not; this is a policy test, not production optimizer execution.
- `test_ema_formula_and_frozen_identity`: synthetic old/new values check exact `decay*old+(1-decay)*new`; omitted frozen tensors remain bitwise equal. Warmup schedule is not specified in the supplied v2 contract; file a question and do not invent a threshold or schedule.
- `test_checkpoint_in_memory_strict_schema`: synthetic state dict with explicitly declared metadata fields only; verify matching base identity, HumanML3D-RIC-67, stride, latent scaling, sampler/schedule, side/state order, geometry stats, raw/EMA variant. Missing/mismatched required metadata, key, shape, dtype fails closed; P0 delta may omit unchanged base weights only when base identity and delta keys are recorded. Unknown legacy on-disk schemas are out of scope.

### `test_data_mar_generation.py`

- `test_collation_identity_padding_and_normalization_once`: in-memory clips and embeddings with distinct IDs/values; preserve motion-text pairing, left/right order, exact valid lengths and zero padded latent convention. Feature statistics use train IDs and valid frames only; applying frozen statistics once matches hand calculation. Sample/population standard-deviation convention remains unresolved unless config declares it.
- `test_contact_keys_frame_side_alignment`: each token groups exactly frames `4l..4l+3`, emits left/right interleaved keys; perturb one side/group and ensure no other key changes. Reject or declare alternate handling for a partial final group.
- `test_training_mask_valid_only_and_replacement`: inject uniforms/priorities; expected selected count is rounded cosine probability times valid length, clamped minimum one for nonempty and capped at length. Random replacement and mask replacement are separate masks with declared probabilities; no padding selection.
- `test_cfg_text_only_and_scatter`: fake predictor yields distinct conditional/unconditional values; cfg=1 one call, cfg!=1 two calls and `uncond+cfg*(cond-uncond)`, geometry/contact identical across branches, force-mask uses only null text. Only selected valid positions scatter; visible tokens and padding remain unchanged/zero.
- `test_edit_empty_and_mixed_rows`: `editable & valid` determines region; nonempty region keeps minimum-one selection, empty row selects none, and an all-empty iteration makes zero sampler calls. Noneditable valid values are bitwise preserved; output padding is zero.
- `test_generation_outer_schedule_and_fixed_filled_tokens`: injected priorities/randomness and event log; selected masks obey valid lengths, previously filled tokens stay fixed, and padded latents remain zero. Use actual outer loop through ABI, never a replacement sampler.
- `test_hard_reorder_correspondence`: when enabled, verify permutation/inverse preserves token identity and aligned-local contact keys plus masks receive same token permutation; global attention remains globally available. Default/off state is not inferred from history.

### `test_evaluator_contracts.py`

- `test_horizontal_root_speed_valid_intervals`: independent Euclidean XZ displacement times 20 Hz; sequence with F valid frames contributes F-1 intervals and no boundary interval.
- `test_joint_center_penetration_counts`: joints `[7,10,8,11]`, valid samples only, thresholds 1/5/10/20 mm, rate denominator valid foot-joint samples, depth `max(-y,0)`.
- `test_b6_support_and_coverage_separate_from_joint_proxy`: fixed states select PAD/TOE_TIP for B6 support speed; report separately from joint-center proxy and compute coverage as non-air valid frames.
- `test_paired_metrics_stable_id_join`: hand-computed per-motion deltas and aggregates; duplicate, missing, or mismatched IDs must error.
- Any drift/jitter/caption aggregation or root-foot cancellation beyond explicit fixtures is marked Q/U and is not asserted.

## ABI seam requirements

Use only signatures in `TEST_ABI_v2.1.md`. If the adapter cannot inject exact noise/uniforms/priorities, observe actual production calls without changing predictions; otherwise record `required_seam` and do not emulate the missing algorithm. The test package must not import production modules directly or contain a parallel target implementation.

## Predeclared mutation targets

- Gaussian normalizer omitted; vector normalizer counted once; B averaged by active frame/edge; frame-zero velocity added; destination support replaced by previous support.
- Padded values enter statistics/loss; nonfinite padding accidentally hidden with `nan_to_num`; geometry side or batch broadcasting; first feature velocity changed without versioning.
- Independent-frame state sampling; geometry/path sample mispairing; padding evidence in logZ; C sign flipped or applied twice; KL floor after foot sum.
- A normalizer, T factor, sequence sum, selected-token mask or independent A/B noise removed/changed.
- Frozen parameter unfreezing; EMA updates frozen keys; incorrect EMA formula; checkpoint metadata silently ignored.
- Contact keys side-major instead of interleaved; partial frame group silently included; CFG drops geometry/contact or extrapolates force-mask; edit samples empty rows; noneditable/padded latent changed.
- Evaluator counts invalid interval or padded samples; wrong penetration joint/rate denominator; pairing by row order rather than stable ID.

## Open questions (no invented assertions)

1. Are nonfinite padded values accepted? v2 explicitly excludes them from accepted ABI.
2. What exact EMA warmup schedule is required? Formula is specified; warmup schedule is not.
3. Which historical on-disk checkpoint schemas are supported? Only synthetic in-memory strict schema can be asserted absent fixtures.
4. Which standard-deviation convention is configured for feature statistics? Use supplied config or report U.
5. Which evaluator filters/caption categories are frozen? Do not invent cutoffs or labels.
6. Does a public geometry validation boundary exist for singular valid feet? Requirement is explicit rejection at a validated boundary; seam may be needed.
7. Does ABI expose row-local independent RNG streams? If not, path-row isolation is a seam question.

No test execution against production is authorized by this proposal.
