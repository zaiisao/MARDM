# Independent specification-authored suite v1
Infrastructure isolation was explicitly waived. Historical context was automatically present but not used as a source of expected values. Only the supplied specification/ABI and author instructions were consulted. No production repository, tests, checkpoints or outputs accessed; no production execution or training. Not formally security-isolated.

## Execution
Python 3.10+, NumPy, PyTorch, pytest. From extracted root: `python -m pytest -q tests_independent/test_oracles.py` for independent self-check; `python -m pytest -q tests_independent/test_unit.py` for mandatory implemented checks with coordinator's real physmard_contract on PYTHONPATH. Missing ABI fails collection. `python -m pytest -s tests_independent/test_physical_desirability.py` emits nonblocking oracle-only evidence. No skips. CPU float64 atol 1e-9, rtol 1e-7; FFBS 20,000 draws seed 731, each of four bins has substantial probability, no pooling needed, five binomial standard errors, no rerolls. NumPy seeds 42,17,22. Verify `sha256sum -c manifest.sha256` before use.

## Validation and limitations
Two independent tests passed (hand anchors and Q report); acceptance tests were not executed. This is a partial campaign, not complete acceptance coverage. No integration factory tests or actual wiring verification yet. Coverage matrix records unimplemented families and partial coverage; do not interpret family-level entries as full numbered-ID coverage. No production-derived thresholds. Proposed mutants addressed by implemented tests: yaw sign, destination heading, root height addition, side swap, regime table, destination support, missing Gaussian normalizers, KL direction, chain axis/padding, independent-frame FFBS, VLB endpoint or coordinate averaging, timestep factor, objective sign, detached measurement and DDIM first-call gradient. Mutants were not executed.

## Open contracts / coordinator questions
1. Freeze concrete small_config, parameter injection schemas, factory fixture and randomness structures, callback signatures, and named return fields for orchestration, attention, masking, generation and integration. Current conceptual ABI does not fully specify these. No fake target paths supplied.
2. Confirm tuple return order for multi-output kernels (tests use listed order), side IDs 0/1, and arm strings J0–J3. Confirm weak counts output is global initial vector and transition matrix. These are explicit test-side assumptions requiring approval.
3. Declare F=1 encoder feature policy, nonfinite padding handling, degenerate geometry exceptions, AE padding semantics, mask rounding, checkpoint metadata and evaluator field names.
4. Specify drift/jitter and cancellation metric algorithms, caption aggregation and feature SD convention. No invented strict numerical comparisons.
5. Confirm posterior parameter broadcasting and shape conventions for mixed timesteps, scale floor per ordered increment, and concrete checkpoint delta schemas.

Further work required: finite differences, float32/device, invalid inputs, geometry sampling statistics, weak labels, posterior fitting/joint terms, deployment, conditioning, MAR, masked VLB, full proxy, optimizer/EMA, integration, data/eval and Q2–Q10 full probes. P parity remains coordinator-owned. Freeze this snapshot before any production run; revisions must be separately versioned.
