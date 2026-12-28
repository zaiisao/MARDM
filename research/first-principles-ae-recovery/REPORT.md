# Frozen native AE recovery audit

## Progress / verified inputs

This investigation is on `research/first-principles-ae-recovery`, branched from the latest robust-physics audit (`a77309dccb9253ff1565c97202429d5e77d56140`). The existing checkout was left untouched because it has unrelated user changes.

The two required input arrays were extracted from commit `1f7d1e591cb10744174333f363a933064f03ad6f`. Their compressed-file hashes differ from the supplied values because those values are Git blob IDs; the Git object IDs match the supplied blob IDs. Both arrays have 64 rows, identical motion IDs in identical order, and identical lengths. `ric` is `[64,196,67]`; contact states are `[64,2,196]`.

The mature native AE is `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`, SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`, matching the mature-continuation manifest. Canonical `Mean.npy` and `Std.npy` match manifest hashes `b90becd7…` and `3a56040b…`. A forward-only check produced latent shape `[1,512,49]` and reconstructed shape `[1,196,67]`; parameters are frozen and outputs finite. I did not use the separately archived native matched-AE checkpoint because its hash differs from the mature AE specified for this study.

The calibrated observation scales in `results/contact_model/training.json` match the values specified in the task. GPU availability is verified: four RTX A6000 devices are visible and idle.

## Review of prior evidence

The latest report `research/robust-physics-overnight/REPORT.md` distinguishes a one-step generator-parameter intervention from recovery of known injected errors. Its nonzero gradients and physical-loss reductions do not establish recovery. This task therefore reproduces the source-known Stage 3 corruption control and measures AE reconstruction and corruption propagation before latent optimization. Previous frozen-decoder gradient audits and generated-motion contact interventions are context only; neither tests whether a known, localized recorded-motion corruption is recovered.

## Results

### Stage 3 reproduction

The direct motion-space quadratic was reproduced over both corruption signs,
31 source motions, and all three requested reconstruction scales. At 10 mm,
the source-median results closely match the supplied reference:

| Case | STICK speed before → after (m/s) | Whole-body horizontal velocity RMSE before → after (m/s) |
|---|---:|---:|
| Clean | 0.025 → 0.010 | 0.000 → 0.012 |
| Foot drift | 0.201 → 0.092 | 0.060 → 0.095 |
| Root drift | 0.201 → 0.092 | 0.200 → 0.105 |
| Foot jitter | 0.201 → 0.052 | 0.060 → 0.054 |
| Root jitter | 0.201 → 0.052 | 0.200 → 0.142 |

For foot drift, whole-body velocity error worsened in all 62 signed source
cases, despite reducing STICK speed. That is the matched restricted-coordinate
control to which the AE results will be compared. Source-level bootstrap
summaries for every case and sigma are in
[`stage3_aggregate.csv`](results/stage3_aggregate.csv); all signed source rows
are in [`stage3_motion_space_per_source.csv`](results/stage3_motion_space_per_source.csv).

### AE reconstruction floor and corruption propagation

The archived and diagnostic panels remain separate. Median clean-reconstruction
world-position RMSE was 8.7 mm for archived assignments (31 sources) and
11.1 mm for diagnostic Viterbi assignments (18 sources). Median horizontal
world-velocity RMSE was 0.019 and 0.024 m/s, respectively. Median AE-added
target STICK support speed was 0.036 m/s on both panels, and median bone-length
RMSE against the recording was about 14 mm. These are reconstruction-floor
deviations, not automatically realism failures; the recordings are the
reference, not independently verified physical ground truth.

Before optimization, root and foot corruption injections are matched in
world-space support velocity on all six selected edges: across both panels,
the maximum per-case vector discrepancy is `9.54e-6 m/s`, and injected RMS
speed is 0.200 m/s. After encode/decode, median STICK RMS is:

| Panel | Corruption | Input RMS | After AE RMS | Median AE root shift |
|---|---|---:|---:|---:|
| Archived | Foot drift | 0.200 | 0.198 | 0.4 mm |
| Archived | Root drift | 0.200 | 0.197 | 54.8 mm |
| Archived | Foot jitter | 0.200 | 0.107 | 0.2 mm |
| Archived | Root jitter | 0.200 | 0.116 | 1.9 mm |
| Diagnostic | Foot drift | 0.200 | 0.199 | 0.4 mm |
| Diagnostic | Root drift | 0.200 | 0.197 | 49.0 mm |
| Diagnostic | Foot jitter | 0.200 | 0.102 | 0.2 mm |
| Diagnostic | Root jitter | 0.200 | 0.128 | 1.8 mm |

The AE therefore preserves sustained errors and attenuates alternating jitter
before any physical optimization. Root drift spreads into relative-body
coordinates: median upper-body displacement is 28–32 mm and both feet move
with the root, as expected from root-position reconstruction. Foot-only drift
changes the decoded root by under 0.5 mm at the median, but causes small
opposite-foot/upper-body changes. The temporal maximum outside the selected
interval is about 3 cm for sustained drift, partly because the defined
centered, endpoint-carried offset has a persistent post-episode displacement;
this is not evidence of convolutional leakage alone.

The frozen AE and contact models were not updated. Normalization/padding were
verified: raw zero padding is converted to standardized zero before encoding,
then valid lengths mask physical metrics. Padded ankle-to-toe collapse is
excluded from support calculations by extending the last valid foot pose;
valid decoded joints are untouched. Counts of degenerate valid foot frames are
zero in the recorded floor and propagation outputs.

Per-source floor, propagation, and exact raw injection checks are available in
[`ae_floor_per_source.csv`](results/ae_floor_per_source.csv),
[`ae_corruption_propagation_per_source.csv`](results/ae_corruption_propagation_per_source.csv),
and [`corruption_validation.csv`](results/corruption_validation.csv). The
source-bootstrap aggregate is
[`ae_propagation_aggregate.csv`](results/ae_propagation_aggregate.csv); the
plot [`ae_corruption_propagation.png`](results/ae_corruption_propagation.png)
contrasts sustained drift with jitter.

### Frozen latent optimization

In progress. No model parameters are trainable or updated. Optimize case
trajectories and matched 10/25/50% achieved STICK-speed reductions will be
reported here after both panels finish.
