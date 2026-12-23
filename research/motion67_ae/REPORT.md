# Matched motion67 autoencoder comparison

## Result

Motion67 improves planted-foot drift and jitter relative to CAWD, but retains a root-velocity and skeletal reconstruction penalty. The handoff’s condition for advancing is not met: the root and bone penalties remain material. Do not advance to diffusion on this evidence. No diffusion integration was run.

## Protocol

Three fresh 67D AEs, identical initial weights and crop-stream hashes, seed 3407, batch 256, 64-frame crops, 10,000 AdamW updates. Learning rate 2e-4 with 2,000-step warmup, betas (0.9, 0.99), zero weight decay. Loss: smooth L1 on all channels plus smooth L1 on channels 4:67. Native statistics were fitted on train.txt only with native feature-group scaling; CAWD and motion67 statistics use fixed training crops. The original native normalization run is preserved as a supplementary reference. All arms use valid raw crops before transformation.

Primary panel: 128 historical clips; secondary: 49 handoff-selected clips. Source IDs are grouped after removing the mirror prefix; training overlaps are excluded. Planted windows are fixed from recordings (11 frames, 3 cm height, 2 cm horizontal radius). Metrics are averaged within source. Paired 95% intervals use 2,000 source bootstrap resamples and one training seed.

## Final world-space metrics

| Panel / metric | Native | CAWD | Motion67 | Sources |
|---|---:|---:|---:|---:|
| primary: Planted endpoint error (cm) | 1.141 | 0.839 | 0.530 | 124 |
| primary: Planted jitter error (mm) | 1.378 | 0.787 | 0.495 | 124 |
| primary: Raw planted endpoint displacement (cm) | 1.286 | 1.011 | 0.776 | 124 |
| primary: Raw planted jitter (mm) | 1.391 | 0.876 | 0.654 | 124 |
| primary: Root velocity RMSE (cm/s) | 7.433 | 2.620 | 4.395 | 128 |
| primary: Foot velocity RMSE (cm/s) | 16.771 | 7.671 | 6.610 | 128 |
| primary: Bone-length RMSE (cm) | 0.414 | 0.721 | 0.912 | 128 |
| primary: Shin-length RMSE (cm) | 0.500 | 0.771 | 0.915 | 128 |
| primary: Foot-length RMSE (cm) | 0.466 | 1.018 | 0.371 | 128 |
| primary: Root travel (m) | 2.387 | 2.382 | 2.379 | 128 |
| primary: Swing speed (m/s) | 1.340 | 1.355 | 1.353 | 96 |
| primary: Body speed (m/s) | 0.426 | 0.424 | 0.422 | 128 |
| primary: Upper-body speed (m/s) | 0.482 | 0.482 | 0.481 | 128 |
| primary: Foot velocity phase 0 (cm/s) | 16.199 | 7.631 | 6.668 | 128 |
| primary: Foot velocity phase 1 (cm/s) | 15.750 | 7.605 | 6.283 | 128 |
| primary: Foot velocity phase 2 (cm/s) | 16.131 | 7.633 | 6.805 | 128 |
| primary: Foot velocity phase 3 (cm/s) | 17.414 | 7.706 | 6.533 | 128 |
| secondary: Planted endpoint error (cm) | 1.121 | 1.038 | 0.721 | 49 |
| secondary: Planted jitter error (mm) | 1.564 | 0.989 | 0.640 | 49 |
| secondary: Raw planted endpoint displacement (cm) | 1.315 | 1.257 | 0.982 | 49 |
| secondary: Raw planted jitter (mm) | 1.536 | 1.104 | 0.806 | 49 |
| secondary: Root velocity RMSE (cm/s) | 6.691 | 3.069 | 5.114 | 49 |
| secondary: Foot velocity RMSE (cm/s) | 19.451 | 9.933 | 8.232 | 49 |
| secondary: Bone-length RMSE (cm) | 0.457 | 0.816 | 1.096 | 49 |
| secondary: Shin-length RMSE (cm) | 0.575 | 0.957 | 1.141 | 49 |
| secondary: Foot-length RMSE (cm) | 0.515 | 1.129 | 0.429 | 49 |
| secondary: Root travel (m) | 2.820 | 2.814 | 2.816 | 49 |
| secondary: Swing speed (m/s) | 1.502 | 1.517 | 1.517 | 45 |
| secondary: Body speed (m/s) | 0.561 | 0.561 | 0.559 | 49 |
| secondary: Upper-body speed (m/s) | 0.601 | 0.605 | 0.604 | 49 |
| secondary: Foot velocity phase 0 (cm/s) | 19.922 | 9.924 | 8.442 | 49 |
| secondary: Foot velocity phase 1 (cm/s) | 18.977 | 9.747 | 8.035 | 49 |
| secondary: Foot velocity phase 2 (cm/s) | 19.886 | 10.090 | 8.471 | 49 |
| secondary: Foot velocity phase 3 (cm/s) | 18.623 | 9.828 | 7.822 | 49 |

## Paired motion67 minus CAWD

| Panel / metric | Difference [95% CI] | Sources |
|---|---:|---:|
| primary: Planted endpoint error (cm) | -0.309 [-0.355, -0.264] | 124 |
| primary: Planted jitter error (mm) | -0.291 [-0.330, -0.256] | 124 |
| primary: Raw planted endpoint displacement (cm) | -0.234 [-0.284, -0.185] | 124 |
| primary: Raw planted jitter (mm) | -0.222 [-0.257, -0.189] | 124 |
| primary: Root velocity RMSE (cm/s) | +1.775 [+1.262, +2.484] | 128 |
| primary: Foot velocity RMSE (cm/s) | -1.061 [-1.471, -0.435] | 128 |
| primary: Bone-length RMSE (cm) | +0.191 [+0.133, +0.251] | 128 |
| primary: Shin-length RMSE (cm) | +0.145 [+0.055, +0.242] | 128 |
| primary: Foot-length RMSE (cm) | -0.646 [-0.717, -0.584] | 128 |
| primary: Root travel (m) | -0.003 [-0.019, +0.010] | 128 |
| primary: Swing speed (m/s) | -0.002 [-0.007, +0.002] | 96 |
| primary: Body speed (m/s) | -0.002 [-0.004, -0.001] | 128 |
| primary: Upper-body speed (m/s) | -0.002 [-0.003, +0.000] | 128 |
| primary: Foot velocity phase 0 (cm/s) | -0.963 [-1.504, -0.104] | 128 |
| primary: Foot velocity phase 1 (cm/s) | -1.321 [-1.544, -1.123] | 128 |
| primary: Foot velocity phase 2 (cm/s) | -0.829 [-1.421, +0.209] | 128 |
| primary: Foot velocity phase 3 (cm/s) | -1.172 [-1.514, -0.759] | 128 |
| secondary: Planted endpoint error (cm) | -0.317 [-0.405, -0.231] | 49 |
| secondary: Planted jitter error (mm) | -0.349 [-0.416, -0.287] | 49 |
| secondary: Raw planted endpoint displacement (cm) | -0.275 [-0.379, -0.168] | 49 |
| secondary: Raw planted jitter (mm) | -0.298 [-0.371, -0.234] | 49 |
| secondary: Root velocity RMSE (cm/s) | +2.045 [+1.370, +2.833] | 49 |
| secondary: Foot velocity RMSE (cm/s) | -1.701 [-2.012, -1.415] | 49 |
| secondary: Bone-length RMSE (cm) | +0.280 [+0.150, +0.439] | 49 |
| secondary: Shin-length RMSE (cm) | +0.184 [-0.021, +0.434] | 49 |
| secondary: Foot-length RMSE (cm) | -0.700 [-0.830, -0.594] | 49 |
| secondary: Root travel (m) | +0.002 [-0.027, +0.030] | 49 |
| secondary: Swing speed (m/s) | -0.001 [-0.008, +0.007] | 45 |
| secondary: Body speed (m/s) | -0.002 [-0.005, +0.002] | 49 |
| secondary: Upper-body speed (m/s) | -0.001 [-0.004, +0.003] | 49 |
| secondary: Foot velocity phase 0 (cm/s) | -1.482 [-1.873, -1.090] | 49 |
| secondary: Foot velocity phase 1 (cm/s) | -1.712 [-2.102, -1.357] | 49 |
| secondary: Foot velocity phase 2 (cm/s) | -1.618 [-2.073, -1.186] | 49 |
| secondary: Foot velocity phase 3 (cm/s) | -2.006 [-2.450, -1.591] | 49 |

## Frozen decoder interventions

Each arm starts at its own encoded reference latent and decoded baseline. Separate steepest-descent latent searches target a 10% RMS reduction in horizontal planted-edge speed or window endpoint displacement. All tokens and matched 50%/25% adjustable-token masks are tested. The first four primary clips are used; masks are fixed across arms. These are local decoder probes, not generator training or evidence of diffusion transfer.

| Arm / target / tokens | Reached / attempted | Common successes | Root travel Δ (m) | Body speed Δ (m/s) | Swing speed Δ (m/s) | Bone RMSE Δ (cm) |
|---|---:|---:|---:|---:|---:|---:|
| native / speed / 1 | 4 / 4 | 4 | -0.0046 | -0.0008 | -0.0013 | -0.0001 |
| native / speed / 0.5 | 4 / 4 | 4 | -0.0100 | -0.0013 | -0.0011 | -0.0001 |
| native / speed / 0.25 | 4 / 4 | 4 | -0.0028 | -0.0006 | -0.0002 | -0.0001 |
| native / endpoint / 1 | 4 / 4 | 4 | -0.0049 | -0.0005 | -0.0002 | -0.0000 |
| native / endpoint / 0.5 | 4 / 4 | 4 | +0.0056 | -0.0002 | -0.0004 | +0.0002 |
| native / endpoint / 0.25 | 4 / 4 | 4 | -0.0036 | -0.0003 | -0.0003 | -0.0000 |
| cawd / speed / 1 | 4 / 4 | 4 | -0.0008 | -0.0004 | -0.0004 | -0.0007 |
| cawd / speed / 0.5 | 4 / 4 | 4 | -0.0018 | -0.0004 | -0.0003 | -0.0010 |
| cawd / speed / 0.25 | 4 / 4 | 4 | -0.0009 | -0.0004 | -0.0001 | -0.0006 |
| cawd / endpoint / 1 | 4 / 4 | 4 | +0.0014 | -0.0001 | +0.0004 | -0.0006 |
| cawd / endpoint / 0.5 | 4 / 4 | 4 | -0.0010 | -0.0002 | +0.0004 | -0.0003 |
| cawd / endpoint / 0.25 | 4 / 4 | 4 | +0.0009 | -0.0001 | +0.0003 | -0.0004 |
| motion67 / speed / 1 | 4 / 4 | 4 | -0.0001 | -0.0003 | -0.0008 | +0.0001 |
| motion67 / speed / 0.5 | 4 / 4 | 4 | +0.0000 | -0.0003 | -0.0004 | +0.0007 |
| motion67 / speed / 0.25 | 4 / 4 | 4 | +0.0006 | -0.0002 | +0.0006 | +0.0015 |
| motion67 / endpoint / 1 | 4 / 4 | 4 | +0.0001 | -0.0002 | -0.0000 | +0.0000 |
| motion67 / endpoint / 0.5 | 4 / 4 | 4 | +0.0004 | -0.0002 | +0.0006 | +0.0003 |
| motion67 / endpoint / 0.25 | 4 / 4 | 4 | +0.0011 | -0.0001 | +0.0011 | +0.0005 |

native: max finite-difference relative error 1.2e-06; near-zero 0, unattained 0.

cawd: max finite-difference relative error 6.4e-11; near-zero 0, unattained 0.

motion67: max finite-difference relative error 1.4e-06; near-zero 0, unattained 0.

## Interpretation and limits

On the primary panel, motion67 reduces endpoint error by 36.8% and jitter error by 37.0% versus CAWD, while root velocity RMSE rises 67.7% and bone RMSE rises 26.5%. Root travel differs by only 0.003 m on average; similar movement magnitude does not imply identical motion. The secondary panel shows the same direction of tradeoff. The paired errors reveal remaining fidelity costs. Review worst_final.json for source regressions, and the per-motion CSVs for failures and token phases. The decoder probe covers four clips and local latent directions only. The training seed is not replicated; bootstrap intervals describe source variation, not training variability. Planted windows are geometric proxies, not independent contact annotations. The result does not establish that a trained diffusion model can exploit the representation.

## Reproduction and artifacts

Earlier decoder outputs with fp64 or step02000 in their names contain incorrect motion IDs due to a line-search variable collision. They are superseded for pairing by the *_v2.json files; the original outputs are preserved. See README.md for commands and normalization details. Checkpoint paths, hashes, configurations and training logs are in results/provenance/manifest.json. The checkpoint archive and train-only native control live under /disk2/janine/sogang_motion67_ae_20261224. The original native reference remains archived. Source-level scores, paired intervals, decoder probes and comparison.png are in results/. The stopped PIDM sweep is documented separately on research/human-rewrite-gradient-conflict.
