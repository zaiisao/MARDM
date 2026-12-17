# ABI v1 resolution and remaining ambiguities

The frozen suite was used as-is. The following contracts are sufficiently defined by its specification and test code and are implemented at the facade boundary:

- Foot IDs are left/right `0/1`, interleaved per motion; state IDs are the seven table entries; ABI velocity regimes are `FREE=0`, `STICK=1`, `SLIDE=2`. Production's internal enum order differs, so the facade maps the production classifier result.
- Contact support index is ball/pad `1` for states 0–4 and toe tip `2` for 5–6.
- Multi-output tuple order follows the ABI's listed order: frame direction/normal/length/pitch; chain gamma/xi/logZ; diffusion mean/variance/clipped log variance. Test-visible named values do not change production math.
- For objective composition the ABI's `C` is signed log evidence and therefore contributes `-C`; the existing production composer accepts `negative_log_measurement` and adds it. The facade negates `C` when calling that production composer.
- Callback order for the frozen proxy test is `(z, timestep, condition)`. Its 1D toy input is reshaped to the production `[batch, feature]` form for the actual PIDM DDIM kernel and restored to its caller shape.
- Physical scale override is an explicit injection seam for likelihood tests; ordinary production calls still use the module's learnable `scales()`.

## Genuine unresolved items

- The feature/encoder policy for one-frame input is undefined. Existing `GeometryEncoder` velocity construction fails for `F=1` because there is no preceding interval. No behavior is invented here; the frozen feature test uses `F=3`.
- Handling nonfinite values in padded frames, singular foot frames (zero ankle-to-toe vector or vertical axis), and degenerate flat-pitch geometry is unspecified. Existing formula paths can yield nonfinite values; the suite does not exercise these.
- AE decoder padding/receptive-field semantics, native MAR rounding and random-replacement injection, metadata schemas for checkpoint deltas, and callback/randomness schemas for the unimplemented integration APIs remain unspecified.
- Drift/jitter filter definitions, root-foot cancellation formula, caption aggregation and feature standard-deviation convention have no source-independent strict numerical definitions. Do not infer an oracle.
- Mixed posterior shape broadcasting and whether a “scale floor per ordered increment” is applied before or after accumulation are not covered by frozen tests.
- Frozen v1 does not implement the conceptual ABI for `posterior_fit_terms`, `joint_posterior_terms`, conditioner/cross-attention, MAR masking/generation, tiny-stack integration, checkpoint loading, parameter-group policies, EMA/warmup, data preprocessing or evaluator APIs. `traceability.csv` marks COND, MAR, DATA and EVAL as not implemented. These are coverage gaps, not passing results.

These unresolved items need versioned independent contract decisions before strict tests are authored. They are not silently filled in by this facade.
