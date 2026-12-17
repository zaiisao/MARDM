# PhysMARD final verification report

**Branch:** `research/verified-physmard`  
**Starting point:** `research/contact-likelihood-recovery` as pinned by the Phase 1–3 campaign  
**Final-phase commits:** `d2247ce` (first-velocity statistics), `49d410b` (AE valid-length decoding), `5700a02` (geometry validation/padded values).  
**Acceptance status: BLOCKED.** The documented tests pass in their covered scope and confirmed implementation inconsistencies were corrected. The original specification is broader than the frozen executable coverage, and several required areas remain partially tested or underspecified. This campaign is not represented as complete acceptance.

## Evidence run in this final phase

- Frozen archive manifests: v1, v2.0, and v2.1 SHA-256 manifests verified. The sanitized fresh-author proposal hashes match its `SHA256SUMS` entries.
- v1: **26 passed**.
- v2.0: **18 passed, 5 preserved failures**. The five failures remain the documented v2.0 fixture defects (zero-output attention expectation, mocked sampler signature/CFG convention, mocked edit output, proxy fixture and tiny-batch fixture). No assertions were changed.
- v2.1: **25 passed**.
- New focused final suite: **9 passed** (first-velocity statistics, valid-length AE decode, singular geometry/nonfinite padding, plus a 20,000-draw correlated Gaussian mean/covariance test).
- Mutation probes: v1 **17/17 killed**; v2.1 **4/4 killed**. “Killed” means each frozen assertion rejected the injected mutation; the aligned-local mutation is rejected by a `TypeError` because its required test fixture returns no tensor in that path, so it is not counted as a strong semantic assertion kill.
- Actual checkpoint integration ran on an NVIDIA RTX A6000 with the existing MARDM Python environment. Strict restore passed for base model, P0 raw/EMA delta, P3 posterior, AE, and J3 raw/EMA delta. Pinned checkpoint files were not updated.
- Actual real motion subset: HumanML3D clip `005095` (68 frames, 17 tokens) and `013022` (140 frames, 35 tokens). The J3 objective produced A `-18051.7813`, B `-962.7103`, C log-evidence `-202.6573`, D `2.671634`, total `-18809.1621`; independent values for each term matched within floating-point tolerance. This is one minibatch smoke fixture, not a broad objective distribution.
- Gradient norms were finite and term ownership matched the specified stop-gradient boundaries on this batch: A generator `44643.02`, posterior `0.9605`; B generator `1932.48`, posterior through conditioning `0.08645`, direct physical tolerance gradient absent/zero; `-C` posterior `366.60`, contact prior `465.36`, tolerance `1073.04`; D posterior `213.41`, geometry population `462.00`. The frozen AE had no parameter gradients and a nonzero decoder-input gradient.
- A single disposable AdamW update on deep-copied model state verified optimizer group disjointness, selected-parameter changes, frozen-parameter invariance, EMA initialization and one update formula. Original checkpoint-backed model tensors remained unchanged.
- Text-conditioned generation using learned geometry/contact priors passed for MAR 18, CFG 4.5, temperature 1; latents `[2,512,35]`, motion `[2,140,67]`.

Checkpoint identities and result JSON are in `final_suite/final_actual_checkpoint_real_motion_results.json`; SHA-256 identities are recorded there. The complete per-contract status is in `FINAL_TRACEABILITY.csv`.

## Resolved inconsistencies and corrections

### First-frame velocity and training statistics

The manuscript says to “explicitly initialize” frame-zero velocity but does not state a unique value. The historical geometry encoder uses the first forward interval at frame zero. I made the training-only feature-statistics routine use that same value. Three focused regressions pass. On the two actual clips, first-interval speed averaged `1.05272 m/s`; the prior zero-first convention produced a maximum standardized feature discrepancy of `5.2988`. The loaded P3 checkpoint’s stored mean and SD buffers were retained unchanged, preserving checkpoint compatibility; no posterior refit was performed. Existing checkpoint feature statistics are therefore historical and are not claimed to have been recomputed under the correction.

### Autoencoder padding and valid lengths

The dataset/PhysMARD training input path zero-pads HumanML3D motion to 196 frames (49 latent tokens). The former physics proxy decoded the padded latent extent, while inference decoded the batch maximum length; a shorter row’s valid boundary could therefore depend on longer rows. The pretrained temporal convolutional decoder demonstrably changes near boundaries with different extents (real-clip max differences up to `0.821` in the recorded diagnostic). A new wrapper decodes each valid latent prefix independently and zero-pads decoded outputs to the batch maximum frame length. `AE.decode()` and all state-dict keys/weights remain unchanged. The J3 physics decoder and generation/evaluation/edit paths use the valid-length wrapper; fixed pretrained model outputs for a given single valid-length input are exactly unchanged. Synthetic mixed-length tests and the actual pretrained AE diagnostic pass, including latent gradient and parameter freezing. Exact AE pretraining-window configuration was not stored with the checkpoint, so the report does not infer it from defaults.

### Singular geometry and padded nonfinite values

Valid degenerate foot frames (zero ankle-to-toe length, vertical axis, or undefined flat-angle geometry) now raise explicit `ValueError`s. Geometry-feature and physical-likelihood paths sanitize only frames beyond each supplied valid length, so nonfinite padding has no effect and receives zero gradient. Single-frame physical likelihood returns no velocity edges. Focused tests pass; this is boundary validation and padding isolation, not a change to valid nondegenerate formulas.

## Independent test authoring

A fresh subagent was started with no inherited conversation context and received only the sanitized v1/v2 specifications, ABI documents and unresolved-contract clarifications. It produced a hashed test-plan proposal in `final_author_suite/`; it did not receive production code, failures or implementation-specific outputs and did not execute against production. Formal infrastructure isolation was waived, but actual context separation was achieved for the proposal. Since the output is a proposal rather than a runnable frozen suite, this is **not** independent authorship of the executed tests. V1 was frozen independently by its source author; v2/v2.1 remain coordinator-authored after production inspection, as their preserved reports state.

## Coverage closure and remaining blockers

`FINAL_TRACEABILITY.csv` expands each originally numbered contract ID and every v2.1 executable test into explicit rows. The original documents allocate many numbers only as family ranges and do not map each individual number to a unique clause; rows therefore make that mapping limitation visible and inherit the relevant family test status rather than claiming item-level completion.

The following original mandatory coverage remains partial or untested and blocks acceptance:

1. Full analytic kinematics and foot-geometry fixture matrix, including exhaustive gradients, transformed/padded counterparts and broad shape/permutation checks.
2. The added 20k correlated Gaussian sampling check passes; full coverage of every learned posterior/population parameterization, all broadcasting and parameter/input gradient cases remains incomplete.
3. Full weak-label threshold/precedence matrix and corpus-level count validation.
4. Extensive exact-chain/FFBS coverage across invalid/impossible chains, batch gradients, and prespecified rare-path statistical pooling; current results do not establish all these clauses.
5. Complete diffusion/A timestep, repeated-sample, mask/reduction, replacement-rate and variable-length matrix.
6. Complete DDIM proxy analytic two-call gradient matrix across timesteps, padding and layouts; actual checkpoint coverage is one batch.
7. Full real-corpus preprocessing/split/alias/text alignment and malformed-manifest suite.
8. All historical checkpoint formats. Only identified base/P0/P3/AE/J3 artifacts and supported raw/EMA delta loads were exercised.
9. The full evaluation implementation matrix. Independent speed/penetration anchors and paired-ID checks pass, but drift/jitter filter definitions, root-foot cancellation scalarization, caption aggregation and some historical evaluator details are not uniquely defined in the ABI. These remain underspecified, not verified.
10. EMA warmup/resume and optimizer behavior over all boundaries; only one disposable optimizer update and one EMA update were tested.
11. Cross-platform CPU/GPU numerical consistency beyond the available RTX A6000/software stack.

The frozen v2.0 failures are preserved. The corrected v2.1 suite passes, but that does not erase the earlier fixture failures or cover the missing contracts. Physical desirability questions remain diagnostics and are not used as evidence of mathematical implementation correctness.

## Final decision

The two requested inconsistencies are resolved and the newly added tests pass. No additional confirmed production defect was identified in the bounded actual checkpoint run. However, mandatory contract rows remain partial, untested or underspecified. **Do not treat this branch as comprehensively verified or as a completed acceptance campaign until the remaining matrix is exercised or the unresolved contracts receive explicit human adjudication.**
