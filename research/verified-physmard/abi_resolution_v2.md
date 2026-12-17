# ABI resolution supplement v2.0

This supplement resolves the open items in `abi_resolution.md` where the approved target protocol, manuscript, or inherited source provides a determinate answer. It does not change v1. The Phase 2 specification and ABI are normative for additive v2 coverage.

## Source identities and precedence

- Project manuscript: `Contact-Aware Fine-Tuning of MARDM with a Pretrained Latent-CRF Teacher and Physics-Informed Virtual Observations`, local PDF SHA-256 `1052bf191ec4c6bf15a9674de9cf5e5293079907767041cb5020197b3352fc40`; relevant content is its contact/geometry equations (4.2–5.7), architecture and data interfaces (8–10), objective reductions (11), training protocol (12–15), and evaluation protocol (15.4).
- Original MARDM baseline: `zaiisao/MARDM` commit `4579ec83a97340f5bffcad71ccbc212c0735028d`, CVPR 2025 / arXiv:2411.16575.
- Original PIDM: `jhbastek/PhysicsInformedDiffusionModels` source commit `733aeb0fe8e56f8d1b3aaf9ff24f340438c20d9a`, ICLR 2025 / arXiv:2403.14404. It supports the virtual-observation/DDIM estimator lineage, not the current total loss definition.
- Precedence is: approved v1 target objective and deviations; v2 supplement for newly resolved contracts; then the manuscript; then inherited MARDM/PIDM behavior where not superseded. No manuscript example supersedes the approved HumanML3D target profile.

## Resolved v1 questions

| Open item from v1 | v2 resolution | Basis |
|---|---|---|
| Multi-output tuple ordering | ABI named returns follow the v1 listed order. Named adapters may map tuple positions but cannot transform values. | Frozen v1 ABI and source equations. |
| Side IDs and arm names | Left/right are 0/1; joint arms are the exact symbolic `J0`–`J3` table in the approved objective specification. | MARDM bilateral convention; target protocol. |
| Weak-count output | Add-one counts are accumulated over valid path prefixes; initial counts form one global K-vector and transition counts one global K×K matrix, then normalize to log probabilities. Padded entries are excluded. | Manuscript weak prior procedure and inherited initial-count initializer. |
| Objective C sign | Public `C` is signed sequence-level log evidence; composition is `A+B-C+D`. Adapters to APIs accepting negative log measurement negate C exactly once. | Approved objective. |
| Diffusion proxy callback | Callback order is `(z, timestep, condition)`; its returned prediction is x0, and the production two-call deterministic DDIM path is used. | PIDM two-call estimator contract and v1 anchor. |
| Native MAR mask and replacement | Count is rounded from each valid token length and cosine probability, with minimum one for nonempty rows and capped by valid length. Random and mask-token replacement decisions are distinct from selected target positions and use the frozen probabilities in v2 specification. | Original MARDM algorithm with the approved valid-length correction. |
| One-frame geometry encoder | Valid encoder input requires at least two frames; reject F=1 explicitly. Geometry likelihood and chain kernels still support one valid frame. | No finite-difference interval exists at F=1; no boundary velocity is specified. This preserves v1 chain behavior. |
| Feature velocity at first frame | Preserve v1 encoder ABI (repeat the first available interval) for compatibility; separately test consistency of preprocessing statistics and report any discrepancy against manuscript zero-first convention. No production behavior is silently changed by this contract. | Frozen v1 plus manuscript discrepancy recorded in v2. |
| Posterior geometry/side layout | Each distribution is one foot and six geometry coordinates. Bilateral ordering is left then right. Do not broadcast geometry across unrelated batch/foot axes. | Geometry equations and the v1 side-major ABI. |
| KL floor placement | Apply `max(KL_foot - 0.1, 0)` independently per foot, sum two feet, then average sequences. | Approved objective reduction. |
| Checkpoint testing | Mandatory tests use synthetic in-memory state dicts and the explicitly supported metadata fields supplied by the target loader. Unknown historical on-disk variants are not guessed; report as coverage gap unless a real schema fixture is provided. | Frozen v1, checkpoint compatibility requirement. |
| Evaluator core | Strict N tests cover world horizontal speed, valid-interval counts, named joint-center penetration proxy and stable-ID paired deltas. | Manuscript evaluation profile and v2 specification. |

## Deliberately unresolved (U)

1. Nonfinite padded values and singular valid foot geometry have no specified total mathematical extension. The test suite may check explicit rejection at a public validation boundary; it must not prescribe a replacement physical frame or silently assert finite padding behavior.
2. The frozen AE convolutional receptive-field behavior for mixed padded lengths is architecture-specific. Test algebraic padding invariance on a pointwise test decoder; report real-AE padding sensitivity only if a no-download local artifact/API is available. Do not mask it with input cropping invented for tests.
3. Drift/jitter filter cutoffs, root-foot cancellation scalarization, caption aggregation and any metric not defined by the v2 equations lack source-independent exact values. Q diagnostics may report implementation outputs, but cannot impose novel desirability thresholds.
4. Historical checkpoint delta schemas cannot be inferred from tensor names alone. In-memory strict-load semantics are testable; unknown checkpoint variants remain untested until a schema fixture is identified.
5. The geometry encoder's first-velocity convention conflicts between the frozen v1 ABI and one manuscript description. The v1 compatibility choice is explicit above; report the difference and test statistics/feature consistency without changing either expected convention.

## Execution/isolation statement

The fresh authoring subagent was given only the frozen v1 suite, v2 specification/ABI, and sanitized clarifications (bundle SHA-256 `25e573ca8dc101ce336fbdc8671e65925ef3694b5b4db8f6e066dbac32f2a11e`). It did not inspect production or receive Phase 1 results, but could not read/write the supplied bundle in its execution environment and therefore did not deliver v2 tests. The coordinator authored the eventual v2 tests using the contract materials after production inspection; consequently this Phase 2 suite is not independently authored or blinded. Formal infrastructure isolation was waived. This limitation is retained in the final report.
