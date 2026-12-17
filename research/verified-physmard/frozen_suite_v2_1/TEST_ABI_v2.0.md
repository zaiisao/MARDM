# PhysMARD independent test ABI v2.1

This supplement is additive to v1. V1 functions retain their frozen signatures and behavior. V2.1 retains v2.0 signatures except for the explicit diffusion VLB adapter below. Adapters are thin production delegates; they may inject explicit tensors, randomness or semantic weights, but may not calculate replacement target mathematics or replace routing under test.

## General conventions

- Public inputs use the canonical layouts in `PHASE2_SPECIFICATION_v2.0.md`. The adapter is responsible for converting canonical `[B,L,C]` to the production `[B,C,L]` boundary exactly once and back.
- Optional `torch.Generator`, injected masks, random uniforms, priorities, diffusion timesteps, noise and semantic linear weights must be consumed by the actual production path. Spy callbacks can record calls and arguments but must not compute the predicted outputs or routing decisions under test.
- Return mappings with named fields. If the actual production API returns a tuple, the adapter documents the positional-to-named mapping. Invalid shapes/domains raise explicit `ValueError`/`RuntimeError`; do not turn invalid or empty data into zeros silently.
- The public `physmard_contract` namespace remains the only import target in the frozen tests, besides independent test utilities, PyTorch, NumPy and pytest.

## ABI signatures

| Function | Required return / behavior | Contract families |
|---|---|---|
| `condition_tokens(geometry, states, valid_token_mask, token_count, weights=None)` | `geometry_tokens [B,2,H]`, `contact_tokens [B,2L,H]`, `contact_key_padding_mask [B,2L]`; geometry left/right; contact token order `(token,side)`; valid-token map repeated twice. `weights` injects semantic table/linear values into actual encoders. | COND |
| `cross_attention(query, keys, key_padding_mask, mode, weights=None, query_padding_mask=None)` | output `[B,L,H]`; test spy exposes actual attention weights/call inputs if production module supports it. `mode` is the declared global or aligned-local mode; no assumed default. | ATTN |
| `run_transformer_block(block, hidden, text_condition, padding_mask, geometry_tokens, contact_tokens, contact_key_padding_mask, hard_pseudo_reorder=False)` | actual block output and trace of query permutation/inverse plus actual geometry/contact attention inputs and masks. For aligned-local attention, contact key permutation is token permutation repeated in `(token,side)` order. | ATTN, MAR |
| `training_mask(lengths, token_count, uniforms, priorities, random_replace_uniforms=None, mask_replace_uniforms=None)` | selected, random-replacement, mask-token masks, each `[B,L]`; exact input randomness, valid-only. | MAR |
| `cfg_predict(model, sampler, latents, text, padding_mask, selected_mask, geometry_tokens, contact_tokens, cfg, force_mask=False, temperature=1, event_log=None)` | `[B,L,C]` scattered output; actual model/sampler call trace includes branch count, effective CFG, conditions, temperature, selected indices. Fake model/sampler predictions may be used; actual CFG routing/scatter is required. | MAR, ATTN |
| `mar_generate(model, sampler, text, lengths, geometry, states, initial_priorities, sampler_randomness, outer_steps, cfg, temperature=1)` | `[B,C,L]` padded latents; records each selected mask and condition/sampler call; use actual outer loop and condition path. | MAR |
| `mar_edit(model, sampler, text, initial_latents, lengths, editable_mask, padding_mask, geometry, states, priorities, sampler_randomness, outer_steps, cfg, temperature=1)` | `[B,C,L]`; preserve all noneditable valid inputs; empty rows select none; record whether sampler was called. | MAR |
| `posterior_fit_terms(posterior, ankle, toe, lengths, sides, text, weak_paths, geometry_noise, omega_weak)` | scalar loss plus per-foot `neg_logz`, raw KL, weak NLL and geometry draws; calls actual posterior encoder/population/likelihood/CRF. | P3 |
| `sample_observed_conditions(posterior, ankle, toe, lengths, sides, text, geometry_noise, path_rng)` | geometry `[B,6]` and coherent paths `[B,F]` for flattened foot examples; reparameterized geometry and actual FFBS. | P3 |
| `sample_deployment_conditions(population, contact_prior, text, lengths, frame_count, geometry_noise, path_rng)` | geometry `[B,2,6]`, states `[B,2,F]`; only text/prior inputs, actual learned prior route. | P3, DEPLOY |
| `joint_terms(posterior, ankle, toe, lengths, text, geometry_noise, path_rng, kl_floor=.1)` | sampled geometry/path; signed `C` (log evidence), `D` (floored KL), raw per-foot logZ/KL and diagnostics; exact posterior path. | OBJ, GRAD |
| `compose(arm, A, B, C, D)` | scalar `A+B-C+D` according to J0/J1/J2/J3 table; C is signed log evidence. | OBJ |
| `physics_proxy(model, latents, text_condition, lengths, geometry, states, timesteps, noise, decoder, mean, std, calibration)` | decoded normalized motion, per-sequence B components and summed B; trace of two DDIM calls; finite graph reaches trainable generator/input, not frozen decoder params. | PROXY, B, GRAD |
| `diffusion_vlb(diffusion_model, target, condition, sequence_ids, num_sequences, timesteps, noise, batch_mul=1)` | calls the production continuous Gaussian `nelbo_loss` with explicit timestep/noise; returns scalar sequence-reduced A and native MSE diagnostic. | A, GRAD |
| `term_gradients(term, parameter_groups, allow_unused=True)` | per-group finite gradient norm, `None` status and finite status; no internal recomputation of loss. | GRAD |
| `parameter_groups(generator, posterior, arm, selected_generator_names)` | named disjoint groups and `requires_grad` state from production policy. | OPT |
| `ema_update(old_state, new_state, names, decay)` | invokes actual pure/update helper on selected names; frozen-name equality checked. | OPT |
| `checkpoint_load(model, checkpoint, kind, variant, expected_metadata)` | actual load outcome with loaded/missing/unexpected/mismatched keys or explicit exception; supports synthetic in-memory checkpoints and does not invoke filesystem/network. | CKPT |
| `collate_clips(rows, requested_ids, text_embeddings, stride=4)` | mapping keys `motion`, `lengths`, `text`, `clip_ids`, `side_order`, `valid_token_mask`; rows are synthetic in-memory inputs only. | DATA |
| `feature_statistics(rows, lengths, train_ids)` | mapping keys `mean`, `std`; moments use valid training frames only and never validation IDs. The population/sample std convention remains U unless declared by the adopted production config. | DATA |
| `evaluator_basic(joints, lengths, fps=20, floor_y=0, fixed_states=None)` | mapping with per-sequence and pooled `root_speed_mps`, `penetration_count_by_threshold`, `penetration_rate_by_threshold`, `penetration_depth_m`, valid denominators and, if fixed states are supplied, separate `b6_support_speed_mps` and `contact_coverage`. | EVAL |
| `paired_metrics(rows_a, rows_b, identity_fields)` | mapping `per_motion[identity]["delta_<metric>"]` and aggregate mean deltas; exact stable-ID join; duplicates/missing IDs raise. | EVAL |

## Fixed semantic injections

For `condition_tokens`, `weights` has semantic entries `state_embedding[7,D]`, `geometry_side[2,Ds]`, `geometry_projection[H,6+Ds]` plus bias, `state_position_side[2*L,16]`, state projection `[H,D+16]` plus bias, and (if present) ordered residual projection `[H,4D]` plus bias. Test vectors assign distinct left/right geometry, distinct state IDs in each of four within-token frames, and token-specific sentinels. Expectations follow the equations in the v2 specification; no production tensor names are used in tests.

For `cross_attention`, injected semantic roles are Q, K, V, output, normalization gamma/beta, head count and key-padding mask. To test zero-output identity, explicitly set output weight and bias to zero. To test attention correspondence, use nonzero identity projections and a two-key sentinel where each key yields a distinct value.

## Randomness structures

- `training_mask`: `uniforms [B]` map to the MARDM cosine mask probability; `priorities [B,L]` select valid tokens by rank; replacement uniforms have the same shape and directly decide the declared Bernoulli branches.
- `mar_generate`/`mar_edit`: one `initial_priorities [B,L]` tensor fixes the persistent outer token order; each inner sampler randomness entry is passed through unchanged. These APIs must not reseed, resample or reorder the provided priorities.
- P3/joint: geometry noise shape exactly equals geometry posterior mean; `path_rng` controls the actual multinomial/FFBS path sample. No expected output may depend on uncontrolled global RNG.
- Physics proxy: explicit per-sequence timestep and noise are used; both denoiser calls share the same condition and are part of the gradient graph.

## Test-only small fixtures

V2 tests may instantiate actual modules with small hidden widths/head counts and deterministic semantic initialization. The adapter must expose `make_tiny_stack(config, seed=0)` returning the actual production conditioner, MARDM transformer/sampler, geometry encoder/population, contact prior, physical likelihood, objective, and named parameter groups. A small factory may bypass pretrained weights, CLIP construction and checkpoint I/O, but must instantiate the same production classes and call their same forward methods. It must return a traceable bundle identifying each real module class and forward-call count. Mocks may replace frozen text vectors and decoder computation; they may not replace conditioning, masks, attention, CFG formula/scatter, posterior arithmetic, diffusion arithmetic, CRF operations, objective composition or gradient routing.

Required factory call:

```python
make_tiny_stack(config, seed=0) -> {
    "generator": actual production MARDM block stack,
    "sampler": actual production diffusion sampler,
    "conditioner": actual production ContactConditioning,
    "posterior": actual production P3 posterior,
    "population": actual production TextGeometryPopulation,
    "contact_prior": actual production Markov prior,
    "decoder": actual frozen production decoder or an injected differentiable test decoder,
    "groups": named parameters by production policy,
    "trace": noninterfering call recorder,
}
```

Configuration specifies small valid widths, head count, frame/token extents, diffusion steps, and a deterministic semantic initialization. The factory may bypass external text/model loading only; it cannot substitute a parallel implementation of any algorithm under test.

If an API requires a production refactor before it can be exposed, test author supplies a concise `required_seam` entry and an oracle test using this ABI. The implementation team adds the smallest behavior-preserving seam, reruns all v1 tests, and then executes the frozen v2 test; the frozen v2 test files are not altered.
