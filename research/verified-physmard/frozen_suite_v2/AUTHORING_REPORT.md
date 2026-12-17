# V2 suite authoring record

The v2 suite was authored from `PHASE2_SPECIFICATION_v2.0.md`, `TEST_ABI_v2.0.md`, the frozen v1 package and the sanitized clarifications. A fresh subagent received only the package (bundle SHA-256 `25e573ca8dc101ce336fbdc8671e65925ef3694b5b4db8f6e066dbac32f2a11e`) and no production source or Phase 1 results. It could not access the supplied bundle or write its output in its execution environment, so it authored no tests.

The coordinator then authored this v2 suite from the contracts. Because the coordinator had prior production-repository access, this does **not** qualify as independently authored/blinded testing. Formal infrastructure isolation was waived; actual context separation was a fresh subagent conversation, sanitized-only task content, and no production access by that subagent. This is a disclosed limitation, not a claim of independent authorship.

The independent oracle self-tests passed 4/4 on CPU before production execution. During pre-freeze self-validation, one tiny-chain anchor initially failed because the fixture omitted transition probabilities; the hand path weights were recalculated and the fixture corrected before the suite was frozen. No production tests were run before the manifest was created.

V2 includes 23 predeclared tests across semantics, conditioning, attention, MAR, posterior fitting/deployment, objective and gradient paths, decoder proxy, optimizer/EMA/checkpoint, preprocessing, and evaluator correctness. Undefined drift/jitter/cancellation filters and AE padding receptive-field behavior remain Q/U limits. The test suite is phase 2 coverage, not complete acceptance.
