# ABI resolution supplement v2.1

This versioned supplement applies with `PHASE2_SPECIFICATION_v2.1.md` and `TEST_ABI_v2.1.md`. It adds clarified call-boundary contracts; it does not change the approved objective or v1 contracts. Source precedence and identities are recorded in `abi_resolution_v2.md`.

## Resolved call-boundary contracts

- **Conditioning layout:** public geometry is `[B,2,6]` in left/right order. Contact states are `[B,2,F]`; the flattened contact key sequence is `(token, side)` order, with the validity mask repeated in the same order. At each MAR token, contact features pool the corresponding four frame states and add side and within-token position embeddings before projection.
- **Aligned-local attention under hard reorder:** query tokens are gathered by the hard pseudo permutation. Since keys correspond one-to-one with token-side pairs, the same token permutation repeated over two sides must gather contact keys and their padding mask. Global contact attention does not require this aligned gather. The v2.0 frozen test's failed implementation is retained as initial evidence; correction commit `aea5b64` gathers both.
- **CFG boundary:** MARDM forms the conditional and unconditional denoiser predictions and passes their concatenated batch plus `cfg` to the native diffusion sampler. The sampler owns extrapolation. At effective CFG=1 or unconditional mode, only one prediction batch is needed; unconditional mode uses null text conditions and still invokes diffusion sampling.
- **Empty edit:** editable positions are intersected with valid, permitted regions. Nonempty rows preserve a minimum one-token schedule bounded by edit length; empty rows select zero. The sampler is skipped when the complete selection is empty.
- **Diffusion VLB injection:** explicit timestep and Gaussian noise are test controls passed to production `nelbo_loss`; they do not replace its VLB arithmetic or alter default RNG order when omitted. Loss is reduced by valid token and sequence per the approved objective.
- **Geometry conditioning in B:** canonical bilateral geometry is flattened only at the actual contact-conditioning interface; physical likelihood retains its documented bilateral layout. The physical-measurement geometry detach and tolerance detach follow the approved objective contract, while generated motion remains differentiable to generator parameters.
- **Synthetic decoder boundary:** the tiny test stack may use a frozen differentiable decoder fixture, but denoiser, DDIM estimator, geometry/contact modules, physical likelihood and objective remain production classes and paths.

## Remaining ambiguities

The unresolved U items in `abi_resolution_v2.md` remain explicit: total extension for nonfinite padding/singular valid geometry; the frozen AE's mixed-length receptive-field effects without a local artifact; unspecified drift/jitter/cancellation filters or desirability thresholds; unknown historical checkpoint delta schemas; and the manuscript versus frozen-v1 first-velocity convention. These cannot be settled by inventing test expectations. Phase 2 reports these as limitations rather than treating heuristic contact metrics as truth.

V2.1 is a new suite version correcting test-fixture defects in v2.0. The v2.0 archive, initial failures and mutation outcomes are preserved. The v2.1 suite has coordinator-authored corrections after prior production access; it is not represented as independently authored or blinded.
