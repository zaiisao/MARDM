# Frozen corrected test suite v2.1

Additive to `frozen_suite_v1`; v1 and v2.0 files and hashes remain unchanged. V2.1 is a new frozen version that corrects fixture and assertion defects identified in v2.0, with each change justified in `CORRECTIONS_FROM_v2.0.md`. Tests use only the public `physmard_contract` ABI and independent equations/fixtures. No checkpoints, training, optimizer steps, data downloads or GPU execution are required.

`manifest.sha256` freezes the complete test source, fixtures, oracles, ABI/spec copies and traceability before execution against production. Any correction requires a separately versioned suite, not editing this directory.
