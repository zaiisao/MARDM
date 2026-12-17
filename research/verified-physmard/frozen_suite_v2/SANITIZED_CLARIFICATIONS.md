# Sanitized contract clarifications for v2 authoring

This note is specification-side only. It contains no production implementation observations or prior test outcomes.

- Preserve all v1 requirements, expected values, test sources, hashes and test behavior unchanged. V2 is additive and versioned.
- Source precedence: the approved target protocol in frozen v1 section 0 and Phase 2 supplement governs current behavior; original MARDM governs inherited native MAR/diffusion behavior where not superseded; original PIDM informs the differentiable physical proxy; the project manuscript informs contact/geometry mechanisms. A/B/C/D is NELBO-inspired, not exact NELBO.
- Canonical deployment representation is HumanML3D RIC-67, 22 joints, Y-up, 20Hz, stride 4. Geometry is left/right with six local coordinates; state path IDs 0..6. External latent layout is `[B,C,L]`; internal attention tests may use `[B,L,H]`.
- Contact token grouping is four consecutive frames per latent token, with left/right keys interleaved by token. Padding must be excluded. The approved attention order and zero-initialized residual contract are in the v2 specification.
- For hard pseudo-reordering, test token identity and any position-aligned attention semantics as mathematical correspondence; do not infer historical use.
- Empty edit regions select no tokens, nonempty regions retain minimum-one selection, and no sampler call is made for an all-empty selection.
- Valid-length masks use valid token counts and padding has no influence on valid outputs/losses.
- Geometry encoder boundary velocity follows frozen v1 ABI; its one-frame policy is explicitly restricted in v2. Chain/observation kernels retain their v1 one-frame support.
- Undefined drift/jitter and root-foot cancellation filters remain Q/U unless an independently defined formula is included with the v2 tests. Physical desirability findings never authorize changing the objective.
- For any ambiguity not resolved by the v2 supplement, author tests the mathematically specified subset and files a `contract_question.md`; do not infer expected behavior from any implementation.
- Adapters must invoke production behavior. Tests must not contain replacement target implementations and must not change assertions after production execution.
