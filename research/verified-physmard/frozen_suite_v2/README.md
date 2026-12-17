# Frozen independent test suite v2

Additive to `frozen_suite_v1`; v1 files and hashes remain unchanged. V2 tests use only the public `physmard_contract` ABI and independent equations/fixtures. No checkpoints, training, optimizer steps, data downloads or GPU execution are required.

`manifest.sha256` freezes the complete test source, fixtures, oracles, ABI/spec copies and traceability before execution against production. Any correction requires a separately versioned suite, not editing this directory.
