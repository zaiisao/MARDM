# Correlated sticking likelihood

## Outcome

One 25-update continuation completed on CUDA 2. The raw model reduced mean sticking speed from 38.09 to 31.17 cm/s against initialization, with root speed 0.368 → 0.337 m/s and swing speed 1.053 → 1.015 m/s. The source-paired sticking difference was −6.92 cm/s [−11.67, −2.37]. The existing movement stop gate did not trigger against initialization. The result is **mixed**. Against the matched reconstruction-only control, sticking improved by 3.34 cm/s, but root speed fell by 0.0388 m/s and swing speed by 0.0669 m/s. On moving captions root speed was 0.430 versus 0.481 m/s for that control, a 10.5% decrease. The experiment does not establish movement-preserving coordination improvement.

The original derived-physics control achieved 21.88 cm/s sticking with only 0.249 m/s root and 0.777 m/s swing speed. The correlated arm retained more movement but had 9.29 cm/s worse sticking. Neither the small raw-model improvement nor the near-unchanged EMA establishes a superior trade-off. EMA at 25 remains close to initialization.

## Method

For each contiguous run of STICK transitions and each horizontal coordinate, use a Gaussian with covariance Σ = σ_stick² I + σ_position² D Dᵀ, where D differences n+1 positions into n velocities at dt = 0.05 s. The two coordinates are independent under this model. Cholesky triangular solves evaluate the quadratic and the Cholesky diagonal supplies the log determinant. The two-coordinate full NLL is 0.5 Σaxes vᵀΣ⁻¹v + logdet(Σ) + n log(2π). We subtract the original independent-Gaussian normalizer, n log(σ_stick²) + n log(2π), so zero positional uncertainty recovers the historical half-squared standardized loss. This is a frozen, parameter-independent offset. Sum episodes and feet per sequence, average sequences and four predictions. Other terms and their reductions are unchanged.

Calibration used 1,024 distinct training motion IDs, one seeded crop each, all three support points and both feet. The pooled axis-centered horizontal error SD was 0.01404 m, with axis SDs 0.01349 and 0.01457 m. Axis means were 0.00166 and 0.00838 m. Pooled scalar autocorrelations at lags 1, 2, 4, 8 and 16 were 0.957, 0.932, 0.918, 0.895 and 0.857. These errors are strongly temporally correlated. The requested covariance assumes independent position errors; the empirical SD alone does not validate that assumption. The scale was frozen before training.

The original DDPM VLB, native fourfold prediction, physical terms, initialization, optimizer, schedule and RNG were retained. Training used batch 16, AdamW 2e−5, betas (0.9, 0.99), clipping 1 and EMA 0.999. The fixed-panel evaluation used 48 sources, CFG 1, 18 MAR iterations, 50 DDPM steps, matching plans and seeds. No controls were retrained.

## Step 25, raw

Values are source means. Brackets are 95% paired source-bootstrap CIs for correlated minus comparator, 10,000 resamples. Sample counts vary with valid prescribed states. All values below use correct fixed plans.

| Metric | Initialization | Reconstruction only | Original physics | Correlated |
|---|---:|---:|---:|---:|
| Root speed, m/s | 0.368 | 0.375 | 0.249 | 0.337 |
| Swing speed, m/s | 1.053 | 1.083 | 0.777 | 1.015 |
| Body speed, m/s | 0.672 | 0.658 | 0.456 | 0.611 |
| Root travel, m | 1.886 | 1.826 | 1.236 | 1.661 |
| Sticking speed, cm/s | 38.09 | 34.51 | 21.88 | 31.17 |
| Episode endpoint drift, cm | 17.86 | 16.54 | 10.31 | 14.78 |
| Episode peak excursion, cm | 19.61 | 17.84 | 10.77 | 15.81 |
| Low-pass peak excursion, cm | 16.87 | 15.34 | 9.33 | 13.47 |
| Jitter RMS, cm | 1.23 | 1.14 | 0.67 | 1.04 |
| Half-peak span, s | 0.505 | 0.494 | 0.591 | 0.462 |
| Contact event F1 | 0.177 | 0.222 | 0.214 | 0.222 |
| Penetration, cm | 0.405 | 0.421 | 0.376 | 0.338 |
| Text cosine | 0.445 | 0.489 | 0.480 | 0.478 |

Paired contrasts versus reconstruction only include sticking −3.34 [−5.40, −1.73] cm/s (n=46), drift −1.76 [−3.15, −0.67] cm (n=46), peak excursion −2.03 [−3.39, −0.99] cm (n=46), root speed −0.0388 [−0.0564, −0.0232] m/s (n=48), swing −0.0669 [−0.1122, −0.0150] m/s (n=38), and penetration −0.0830 [−0.1033, −0.0650] cm (n=48). F1 was −0.0003 [−0.0242, 0.0203] and text cosine −0.0113 [−0.0279, 0.0020]. Against original physics the root speed difference was +0.0881 [0.0614, 0.1185] m/s and sticking speed +9.29 [6.85, 12.01] cm/s.

On moving captions (32 sources), raw root speed was 0.430 versus 0.432 m/s at initialization and 0.481 m/s for reconstruction only. The sticking difference versus initialization was −4.36 [−8.37, 0.88] cm/s (n=30), and drift −0.35 [−3.20, 3.20] cm. The lower full-panel speed therefore does not demonstrate a robust improvement in coherent gliding on moving examples. Raw step 1/5/10 sticking speeds on moving sources were 34.85/42.50/34.37 cm/s, showing substantial variation. No gate triggered at these milestones. At step 25 EMA sticking speed was 38.04 cm/s, root speed 0.368 m/s and swing speed 1.055 m/s.

Excursions integrate signed horizontal support velocity within each prescribed sticking episode. Peak is maximum distance from the initial point, including outward-and-return motion. Duration is episode length; half-peak span is the time between first and last samples above half the low-pass peak. The low-pass uses a centered five-frame boxcar with edge replication, and jitter is RMS deviation from it. These are descriptive scale-dependent proxies, particularly for short episodes. Episode means are averaged within source before bootstrapping. Per-episode duration, peak, endpoint distance and time-to-peak are saved in the episode files.

## Diagnostics

The zero-uncertainty synthetic tests passed. The first-batch historical losses matched, and the zero-covariance prediction-gradient relative L2 difference was 6.26e−6. An initial elementwise comparison stopped before any update; a scale-aware comparison was then used. The archived initial generation panel matched exactly. Read-only control generation reproduced archived physical metrics with zero maximum error.

At the first batch, negative velocity-gradient directions in parameter space changed squared root and swing speeds by −84.41 and −422.61, versus −594.84 and −4652.66 in the original diagnostic. These are raw directional derivatives, not matched-size updates. Per unit predicted reduction in squared sticking speed, root changes were approximately −2.06 versus −1.10. The new gradient still couples to movement suppression. In latent space the swing derivative changed from −0.1384 to +0.0142. See the saved directional results for all metrics.

Equal-RMS synthetic paths at 0.05 m/s give the same independent loss (23.46). Correlated losses were 97.63 for constant glide, 96.30 for parabolic glide, 92.57 for a smooth return, 90.64 for a brief return, and 90.05 for alternating jitter. This covariance discounts high-frequency variation relative to coherent motion; the common normalizer contributes to these values.

Generated-motion physical scores under both frozen scoring conventions are in `results/physical_nll_means.json`. For the raw correlated model the mean height/pitch/penetration scores were 819.93/241.99/27.91, correlated sticking 3294.03 and total correlated 4383.87 per sequence. Initialization total correlated was 4509.53. The training log contains the actual DDPM VLB, native MSE and physical components per batch. VLB values can be negative and vary with sampled batches; they are not paired held-out reconstruction estimates.

## Artifacts and reproduction

- `calibration.json` records training crops and statistics.
- `results/run/` contains configuration, 25 update logs, parity, directions, movement gates and milestone comparisons.
- `results/generation/` contains all per-source generation modes. `results/paired_summary.json` and `source_metrics.json.gz` contain paired summaries and source metrics. `*_episodes.json.gz` retain episode measurements.
- `checkpoint_manifest.json` records the raw/EMA checkpoint path and SHA-256. Large checkpoints and generated arrays remain on server storage.
- `physical_nll.py`, `excursions.py`, `summarize.py` and `control_eval.py` reproduce offline scoring and control checks. The full residual arrays reside in the server run's `*_vis` directories.

From the repository root, with the MARDM environment active, run `python -m pytest -q tests/test_correlated_sticking.py`. The single-arm runner with movement monitoring is `sh research/correlated_sticking/run_with_gate.sh /new/output/path cuda:2`. The saved calibration is used by default. To reproduce calibration, run `python -m research.correlated_sticking.calibrate --device cuda:2 --out /new/calibration.json`. To regenerate summaries, run `python -m research.correlated_sticking.summarize --run /disk1/jaehoon/correlated_sticking_20261222 --out /new/summary` and `python -m research.correlated_sticking.physical_nll --run /disk1/jaehoon/correlated_sticking_20261222 --out /new/summary`. These commands require the pinned server assets. The comparison files in the runner's original server outcome also include older historical controls; the primary matched comparisons are in `paired_summary.json`.
