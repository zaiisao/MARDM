# PhysMARD independent verification — phase 1

## Outcome

The attached frozen archive was retained byte-for-byte. Its SHA-256 is `7d26b602392006af30f7aeb5037672668b64cb784ba483a391130e2eb74e30b0`; all 13 files in its internal manifest verified before use and again from the committed copy. The package's protocol says formal infrastructure isolation was waived. The author attests that the suite was independently authored without production access; this campaign did not security-verify that claim. The suite was frozen before production execution and no expected values were changed.

The complete **implemented mandatory v1 unit suite** passes: 24 passed, 0 failed, 0 skipped. The independent oracle self-check and the oracle-only physical desirability report also pass. This is **phase 1 partial coverage**, not comprehensive verification or acceptance.

## Initial failures and corrections

Before mathematical corrections, the frozen suite reported 17 passed and 7 failed. Every initial failure, expected value/contract, actual result and attribution is preserved in [initial_test_report.md](initial_test_report.md), with original JUnit at [initial_test_junit.xml](initial_test_junit.xml).

Confirmed production defects:

- **Single-frame scan partition:** `chain_log_partition` indexed the final item of an empty transition scan. It now returns `logsumexp(init + frame[0])` when the padded time axis has one frame. The forward implementation and multi-frame path are unchanged.
- **Motion recovery dtype:** `recover_root_rot_pos` allocated float32 scratch tensors even for float64 inputs, causing an assignment error. Scratch tensors now inherit the input dtype; float32 behavior remains unchanged.

The other initial failures were facade contract adaptation issues (scalar enum mapping, signed-C convention and rank-1 DDIM shape), plus a defect in the newly exposed weak-count helper. The facade was corrected without changing the mathematical objective. The weak-count helper now computes log normalized add-one counts; training initialization uses the helper while preserving its original count metadata and the same categorical probabilities.

## Production test seams and behavior parity

A separate behavior-preserving refactor exposes kernels already used in production: geometry encoder features and draws, contact support selection, weak-count initialization, distillation reduction, continuous token VLB and sequence reduction, and PIDM DDIM parameter construction. `physmard_contract.py` delegates to these and existing production modules; it contains no independent implementations of their target math. Its ABI decisions and unresolved questions are documented in [abi_resolution.md](abi_resolution.md).

Parity comparisons against the pre-extraction expressions had maximum absolute delta **0.0** for continuous token VLB, sequence reduction, geometry draw, and initialized prior probabilities. The frozen ABI maps internal regime IDs to its declared IDs and translates signed `C` to the production composer's negative measurement input.

## Mutation probes

The in-memory mutation probe killed all 17 exercised mutations: yaw sign, root position/frame-transform perturbation, root-height addition, side swap, transition table, destination support, missing physical Gaussian normalizers, KL direction, chain axis/padding handling, marginal time axis, independent-frame FFBS, VLB endpoint, coordinate averaging, missing timestep factor, objective sign, direct geometry-measurement gradient, and detached first-call DDIM gradient. Results and the runnable probe are in [mutation_results.json](mutation_results.json) and [mutation_probe.py](mutation_probe.py). Mutants were not written into production or frozen tests.

## Coverage boundaries

Frozen v1 implements unit kernels for kinematics, geometry, semantics, observation likelihoods, Gaussian geometry KL/draw, chain inference/FFBS, weak counts, distillation, geometry features, physical NLL, diffusion VLB/reduction, objective composition, and the two-call proxy. Its traceability matrix explicitly leaves conditioner/cross-attention, MAR masking/generation, data processing, checkpoint integration, orchestration, and evaluator integration unimplemented. It also leaves physical drift/jitter/cancellation metric definitions and several singular/padding policies unresolved. These families are not reported as passing.

No model checkpoints, dataset, training, optimizer update, GPU experiment, or full deployment integration was used. The Q report comes from the independent synthetic oracle only; it is not evidence about generated motions.

## Commits

- `313a050` — frozen suite, hash evidence, baseline report, and ABI resolutions.
- `f228823` — behavior-preserving production seams and thin ABI facade.
- `3dde4d5` — single-frame scan partition correction.
- `15ff513` — input-dtype-preserving motion recovery correction.

Final test details: [final_test_results.json](final_test_results.json) and [final_test_junit.xml](final_test_junit.xml).
