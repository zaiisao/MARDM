# PhysMARD independent verification — Phase 3 report

**Branch:** `research/verified-physmard`  
**Scope:** targeted execution against pinned existing checkpoints and two real HumanML3D validation motions, followed by all preserved regression suites. No training, optimizer update, objective change, or new physical likelihood was performed. This extends partial verification; it is not complete acceptance.

## Historical exposure of Phase 2 bugs

1. **Aligned-local pseudo-reordering.** The confirmed defect occurs only if `hard_pseudo_reorder=True`. The archived P0 config selects `aligned_local`, while native `MARDM.forward_loss()` supplies contact tokens without reordering. The audited J3 training route uses that same native forward-loss route. Archived generation calls in `generate_corrected_panel.py` and `evaluate_geometry_gradient.py` omit the flag; the user-facing CLI flag is `store_true` and defaults false. No archived P0/J3 config or call path enables it. **Finding:** no historical exposure found in the inspected training and generation runs. Unrecorded manual invocations cannot be excluded.
2. **Bilateral geometry layout at contact-conditioning boundary.** Native P0/J3 paths flatten posterior geometry to `[B,12]` before calling `ContactConditioning`; canonical `[B,2,6]` was accepted at the physical boundary only after the Phase 2 fix. The audited P0 and J3 checkpoint metadata and current training call paths use flattened geometry. **Finding:** no exposure found in the inspected historical training/generation runs; the correction covers the canonical external API input.

These are call-path findings, not claims about every possible invocation.

## Artifacts and checkpoint restoration

The verifier `phase3_verify_actual.py` hashes every loaded artifact before use. The exact paths and SHA-256 identities are in `phase3_results/actual_checkpoint_real_motion_results.json`:

- Base generator: `it003000.tar`, `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57`.
- P0: `P0_checkpoint_005000.pt`, `7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5`.
- P3 posterior: `posterior_update_64.pt`, `25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7`.
- AE: `latest.tar`, `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- Full-geometry-gradient J3 step 1000: `checkpoint_001000.pt`, `d5d43f7f32764ac6fba04a4987a7ba2933c05292f45dff2f41a2c5b99b084065`.

The AE and posterior loaded strictly. The full J3 model restored 487 tensors with no unexpected or unapproved missing keys; its documented frozen CLIP and ordered-state-projection omissions were allowed. P0 EMA and J3 raw/EMA deltas matched metadata names and checkpoint tensors exactly (18 trainable names each for J3). No optimizer was constructed or stepped, and all trainable parameter tensors remained unchanged.

## Real data, autoencoder, objective and generation

The actual `Text2MotionDataset` path loaded a fixed, small validation subset: clip `005095` (68 frames, 17 valid latent tokens; “a person walks in a forward motion”) and `013022` (140 frames, 35 tokens; “the person is dancing the salsa.”). Actual normalization matched independent `(motion - Mean) / Std` calculations and padded frames were zero. The fixed lengths, deterministic caption/crop selection, normalization hashes and checks are recorded in JSON.

The actual J3 `forward_loss()` and `joint_posterior_terms()` ran with frozen AE decoding, fixed timesteps/noise and a zero geometry draw; no weights were updated. Measured nats (sequence reductions as implemented): **A = −18051.7813**, **B = −955.7490**, **C log evidence = −202.6573** (objective contributes its negative log evidence), **D = 2.671634**, **total A+B−C+D = −18802.2012**. Native reconstruction MSE diagnostic was `0.00566322`. B parts were height `−432.9542`, pitch `−155.3919`, velocity `−367.4029`. These signed Gaussian log-likelihood terms can be negative; the report does not interpret their sign as a defect.

Independent calculations agreed within stated floating-point tolerance: A `−18051.7832`, B exactly `−955.7490`, C exactly `−202.6573`, and D `2.67163324`. The independent C recurrence used the production potentials but a separate explicit dynamic-programming recurrence; the independent D calculation used direct multivariate-normal KL and the documented `0.1` floor. The verifier also compared full objective composition.

Per-term gradient norms confirmed expected ownership and detach boundaries:

| Term | Generator | Geometry posterior | Geometry population | Contact prior | Physical tolerances |
|---|---:|---:|---:|---:|---:|
| A | 44643.02 | 0.9605 | — | — | — |
| B | 1326.16 | 0.06336 | — | — | 0 (detached) |
| −C | unused | 366.60 | unused | 465.36 | 1073.04 |
| D | unused | 213.41 | 462.00 | unused | unused |

All used gradients and the aggregate backward pass were finite. B’s direct physical-measurement geometry and tolerance gradients were absent, while B still reached the geometry posterior through the geometry-conditioned generator. Frozen AE parameters received no gradients; the decoder input gradient was finite and nonzero. This tests one real batch and the pinned trained model, not exhaustive optimizer-group behavior.

Actual text-conditioned generation used the learned text geometry population and contact prior, MAR 18, CFG 4.5, temperature 1, and default `hard_pseudo_reorder=False`. It returned finite latents `[2,512,35]`, motion `[2,140,67]`, with zero latent padding. This is a smoke check, not a quality evaluation.

## Batch, padding, numeric and evaluation checks

- Transformer batch-vs-single output max absolute difference: `1.72e-5`.
- AE encoding the same fixed zero-padded sample alone vs in batch differed by at most `1.70e-4`.
- Encoding cropped valid frames vs the same clip zero-padded to the dataset’s fixed 196 frames differed by up to `0.732`. This reflects convolutional receptive-field/boundary context between distinct input extents; the actual data path uses fixed-length padding. No change was made. A padding-invariance guarantee across different right-context extents remains unresolved.
- Frozen AE decoder CPU/GPU max absolute difference was `1.91e-3` with backend TF32 defaults, RMS `1.90e-4`; with TF32 disabled, max difference was `5.72e-6`. Posterior geometry-encoder CPU/GPU max difference was `9.83e-6`. These are numerical consistency checks on the available RTX A6000, not cross-platform certification.
- Production evaluator root speeds on the decoded real AE reconstruction were `[1.29795, 0.51716]` m/s; an independent NumPy calculation differed by at most `5.96e-8`. Mean penetration depth was `1.4940e-6` m, independently reproduced within `9.62e-14`; contact coverage was `0.75`. The geometry-only fixture did not provide a B6 support-speed metric (`null`), so no B6 value is inferred.

## First-frame velocity convention

The historical geometry encoder repeats the first forward-difference velocity at frame zero. The training feature-statistics routine initializes frame-zero velocity to zero. The manuscript’s extracted text says to “explicitly initialize” the first velocity but does not unambiguously prescribe which of these values; the historical encoder implements repeat-first. On this pair of clips the mean first interval foot speed was `1.0527 m/s`, producing a max standardized feature discrepancy `5.299`; posterior mean and Cholesky output changes under zero-first were `1.19e-4` and `2.19e-5`. The source disagreement is real, but the intended convention is unresolved. Behavior was preserved.

## Regression suites and Phase 3 defect

| Frozen suite | Phase 3 result | Record |
|---|---:|---|
| v1 | **PASS 26/26** | `phase3_results/v1_phase3_junit.xml` |
| v2.0 | **18/23 pass; 5 preserved fixture failures** | `phase3_results/v2_0_phase3_junit.xml` |
| v2.1 | **PASS 25/25** | `phase3_results/v2_1_phase3_junit.xml` |
| Actual checkpoint + real motion verification | **PASS** | `phase3_results/actual_checkpoint_real_motion_results.json` |

The five v2.0 failures are the already documented superseded fixture expectations (attention residual, CFG boundary, edit fake output width, degenerate geometry, and independently randomized weights); they remain untouched. V2.1 is the corrected frozen suite and passes.

The actual integrated objective run exposed a separate confirmed wrapper regression: `PhysMARD.forward_loss()` discarded the physical proxy’s fourth return value, then referenced `sequence_t` for the timestep diagnostic. Any decoder-enabled objective call raised `NameError`. Commit `252c99f` retains that returned value; it does not alter objective math or gradients. The actual J3 objective then completed and its diagnostic reported mean physical timestep `24.0` for fixed timesteps `[17,31]`.

## Remaining limits and unresolved coverage

This Phase 3 pass is intentionally targeted. It used two real motions, one P0/P3/J3 checkpoint set, one AE checkpoint and one actual generation call. It did not perform training, optimizer updates, broad data-corpus audits, full evaluation panels, all captions/length combinations, all checkpoint formats, or every mandatory traceability row. B6 derived support speed was unavailable in the selected geometry-only evaluator. Cross-length AE padding invariance and the first-frame velocity convention need specification or dedicated adjudication. Phase 2’s authoring/isolation limitation remains: no claim of independently authored blinded tests is made. Existing frozen suites, manifests, initial failures and mutation reports were preserved.

The verification campaign remains partial; passing checks here must not be read as comprehensive acceptance or physical-model validation.
