# Frozen trajectory likelihood extension

Branch created from the corrected frozen Stage 4–6 experiment at `6a7531b`. No models are being trained and no production code is changed.

## Milestone 1: verified inputs and baselines

- Verified the mature AE, canonical normalization, Stage 4 recorded/contact panels, and Stage 5 update-zero checkpoint hashes in `results/input_verification.json`.
- Verified archived and diagnostic panel lengths/order and source counts (31 archived, 18 diagnostic).
- A one-source, zero-step Stage 4 preflight evaluated all eight arms over clean and both signs of four corruptions. All arm initial decoded metrics were exactly identical (maximum spread in target STICK RMS: 0.0), confirming shared corrupted initialization and clean target pairing.
- Reused the native VLB supplied-noisy-input parity check (zero loss discrepancy and identical `pred_xstart`) from corrected Stage 5; checkpoint and AE hashes are reverified.

## Milestone 2: Stage 4 completed

- Completed the eight-arm, 100-step frozen-AE factorial for all clean and four signed corruption families on both panels: 31 archived-contact and 18 diagnostic Viterbi sources.
- All arms use the same clean recorded latent and clean world-motion targets. Final paired summaries, stepwise trajectories, matched-correction summaries, and plots are in `results/`.
- The main pattern is that A1−A0 reduces target STICK speed by 48.2 mm/s (archived) and 33.5 mm/s (diagnostic), while adding 9.0 and 3.1 mm/s whole-body horizontal velocity error. Adding clean-reference position/velocity terms shrinks the *incremental* physics change to roughly 1.5–5.7 mm/s STICK speed in these examples; matched correction and scale attribution remain essential.
- Stage 5 is running with frozen generator/AE and no parameter updates. A metadata/loop-coverage issue in the first diagnostic pass was corrected before accepting its results; the final rerun includes norm-matched controls for B/C/D and JVPs for all eight arms.
