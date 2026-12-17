# Clean-room author report

## Scope and isolation

Authored from these six supplied sanitized documents only:

- `SPECIFICATION.md`
- `TEST_ABI.md`
- `PHASE2_SPECIFICATION_v2.1.md`
- `TEST_ABI_v2.1.md`
- `SANITIZED_CLARIFICATIONS.md`
- `UNRESOLVED_CONTRACTS.md`

No production source, prior report/results, existing tests, workspace files outside the newly created output directory, or historical failures were inspected. No tests were run and no production behavior is claimed verified. This report and suite are proposals for later binding to the listed ABI.

## Coverage

The README proposes supplemental tests for singular valid geometry and finite padding, posterior randomness and path coherence, likelihood/transition edge cases, variable-length VLB, A/B/C/D signs/reductions/gradient ownership, parameter policy and disposable updates, EMA formula and unresolved warmup, checkpoint metadata compatibility, data normalization/collation, contact alignment, MAR/CFG/edit/generation, evaluator metrics, batch/side independence, and explicit mutation targets.

## Limits

Expected production APIs must be supplied through the documented `physmard_contract` adapters. Where the contract does not determine behavior, the README labels a question or coverage gap and defines no invented assertion. In particular: nonfinite padding, EMA warmup schedule, legacy checkpoint schemas, feature-stat standard-deviation convention, evaluator filters, and availability of validated geometry/RNG seams remain open.

## Freeze

The adjacent `SHA256SUMS` freezes the authored README and this report. Update neither after production execution; any changes require a new version and manifest.
