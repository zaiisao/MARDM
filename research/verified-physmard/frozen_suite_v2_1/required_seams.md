# Production seams required by frozen v2

The following adapters must delegate to real production classes/functions. Missing seams are test failures or documented blockers, never fake passing implementations.

- `make_tiny_stack`: construct real `ContactConditioning`, cross-attention/transformer blocks, native MARDM sampler, geometry posterior/population, contact prior, decoder interface, and named optimizer groups at small dimensions. Bypass only external pretrained text construction/checkpoint I/O. Expose actual module classes and noninterfering call traces.
- `condition_tokens`, `cross_attention`, `run_transformer_block`: use production conditioner and attention modules; injection values configure their actual embedding/linear parameters. Trace actual permuted queries, keys, masks and inverse mapping.
- `training_mask`, `cfg_predict`, `mar_generate`, `mar_edit`: expose deterministic supplied randomness around actual `MARDM.forward_with_CFG`, `generate`, `edit`, and native diffusion sampler. Do not duplicate mask, CFG, or outer scheduling arithmetic in the adapter.
- `posterior_fit_terms`, `sample_observed_conditions`, `sample_deployment_conditions`, `joint_terms`: call the existing P3 posterior, geometry population, contact prior, likelihood, CRF marginal/FFBS, and joint loss code. Make geometry noise/path randomness injectable without changing default production RNG behavior.
- `physics_proxy`: call production two-call DDIM clean-motion estimator, actual generator conditioning, frozen decoder forward, inverse normalization and physical likelihood. A test decoder may replace decoder math only; input gradients remain live.
- `parameter_groups`, `ema_update`, `checkpoint_load`: call actual trainability/EMA/load helpers. Tiny state dictionaries may avoid file I/O. Loading must preserve strict key/shape checks and frozen parameters.
- `collate_clips`, `feature_statistics`: delegate to production data preprocessing functions with in-memory rows. Do not implement separate preprocessing in the adapter.
- `evaluator_basic`, `paired_metrics`: delegate to the adopted evaluator and common paired aggregation path. If historical drift/jitter/cancellation definitions are not available, report U/Q rather than add invented formulas.

The pre-existing v1 facade remains the only available adapter for v1 math kernels. Any seam added for v2 must be a behavior-preserving extraction unless a frozen N test demonstrates a confirmed defect. Refactor and mathematical correction commits must remain separate.
