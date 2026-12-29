# Frozen trajectory likelihood extension

Branch created from the corrected frozen Stage 4–6 experiment at `6a7531b`. No models are being trained and no production code is changed.

## Milestone 1: verified inputs and baselines

- Verified the mature AE, canonical normalization, Stage 4 recorded/contact panels, and Stage 5 update-zero checkpoint hashes in `results/input_verification.json`.
- Verified archived and diagnostic panel lengths/order and source counts (31 archived, 18 diagnostic).
- A one-source, zero-step Stage 4 preflight evaluated all eight arms over clean and both signs of four corruptions. All arm initial decoded metrics were exactly identical (maximum spread in target STICK RMS: 0.0), confirming shared corrupted initialization and clean target pairing.
- Reused the native VLB supplied-noisy-input parity check (zero loss discrepancy and identical `pred_xstart`) from corrected Stage 5; checkpoint and AE hashes are reverified.

Next: run the full frozen-AE factorial extension, then the small frozen-denoiser gradient/Jacobian extension. No optional parameter-response update will be taken unless it can be done without a real optimizer step; it is not needed to begin the primary diagnostics.
