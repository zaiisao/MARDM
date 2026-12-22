# Empirical temporal covariance

## Result

The single matched 25-update arm completed on CUDA 2. **It does not establish movement-preserving correction.** On moving captions, raw sticking speed fell to 28.75 cm/s from 41.13 for reconstruction only and 36.68 for the previous covariance arm. Root speed fell to 0.334 m/s from 0.481 and 0.430, respectively. The original physics arm reached 25.96 cm/s with root speed 0.317 m/s. The new result is closer to that suppression trade-off than to reconstruction-only movement.

At step 10, moving root and swing speeds were 86.5% and 89.1% of initialization. At step 25 they were 77.4% and 80.5%. The sustained movement warning therefore triggered at the terminal evaluation. No further updates were run. EMA remained close to initialization.

## Covariance and validation

The original 1,024-motion panel was reused with the frozen AE, fixed SMPL geometry and recorded-motion Arm C posterior paths. Only contiguous same-state sticking transitions enter the position windows. Source IDs and their mirrors were grouped before the deterministic fit/validation split. The fit contained 5,379 episodes and 164,651 positions from 743 source clusters. Validation contained 1,333 episodes and 42,055 positions from 189 clusters. The 2D position errors had fit mean (2.29, 8.77) mm and covariance diagonal (0.000153, 0.000205) m². The fitted axis correlation was 0.018 [−0.074, 0.104], versus 0.120 [−0.008, 0.248] on validation. The means differ from zero. Last-minus-first episode-third means were +2.52 and +7.01 mm in the fit panel, with intervals [1.82, 3.02] and [5.98, 8.11] mm. Stationarity is questionable.

A pair-count lag estimate was not PSD. Its Toeplitz projection by diagonal loading required 0.000172 m² and badly inflated held-out velocity variance. It was rejected before training. Instead, the implementation estimates a full PSD sample covariance of position windows separately for each supported episode length, including cross-axis terms. Each window stays within one episode. This allows nonstationarity and avoids a covariance loading. It assumes overlapping windows are representative, and long windows have much less support. Complete pooled lag estimates and autocorrelations are also reported as descriptive statistics.

For each episode, the velocity covariance is σ_stick² I + D Σ_position Dᵀ with dt = 0.05 s. The Cholesky solve uses the full two-axis covariance and normalized Gaussian NLL. The historical loss omitted a fixed Gaussian normalizer; the full normalized value differs by a parameter-independent constant at zero positional covariance. Tests check both the historical offset convention and the full multivariate Gaussian. Other physical factors retain their historical reductions and constants.

Direct differencing and D Cov(position) Dᵀ agreed to floating-point precision on identical windows. Held-out velocity covariance traces generally fell within intervals from 2,000 source-cluster bootstrap draws. For one transition the predicted trace was 0.00380 versus 0.00409 [0.00231, 0.00661] (m/s)². At 128 transitions it was 0.0292 versus 0.0190 [0.0140, 0.0255]; the long-window prediction is high. Full matrices, means, lag counts and length histograms are in the calibration artifacts. The zero-mean velocity target remains a modeling assumption despite observed mean drift.

## Frozen diagnostics

Equal-RMS 5 cm/s trajectories retained the following fractions of the original quadratic penalty under empirical covariance: constant glide 0.847, parabolic return 0.837, brief return 0.956 and alternating jitter 0.876. Corresponding gradient-norm fractions were 0.854, 0.854, 0.956 and 0.881. The previous independent-position model retained 0.327, 0.100, 0.028 and 0.004 of the quadratic. The empirical model does not preferentially retain a penalty for constant glide over every jitter/return case.

On the identical first training batch, the raw physical-gradient suppression-to-sticking-energy ratios for root/swing/body were 1.144/9.015/1.706 for empirical covariance, 1.104/8.935/1.667 for original physics, and 2.168/14.833/2.852 for the previous covariance. Positive ratios mean movement energy decreases per unit decrease in sticking energy. These are local parameter-space derivatives, not training outcomes. Scratch first AdamW updates changed squared root/swing/body speeds by −0.00190/−0.02138/−0.00391 for empirical covariance and −0.00223/−0.02583/−0.00450 for original physics. The previous covariance gave −0.00026/−0.01054/−0.00152. All units are (m/s)². The new objective still couples correction to movement suppression.

## Matched generation

The table uses moving-caption sources, raw step 25. Root/body/travel use 32 sources, swing 31 and sticking/episode measures 30. Values are source means.

| Metric | Reconstruction | Original physics | Previous covariance | Empirical |
|---|---:|---:|---:|---:|
| Root speed, m/s | 0.481 | 0.317 | 0.430 | 0.334 |
| Root travel, m | 2.306 | 1.535 | 2.091 | 1.621 |
| Swing speed, m/s | 1.178 | 0.853 | 1.115 | 0.895 |
| Body speed, m/s | 0.789 | 0.558 | 0.727 | 0.597 |
| Sticking speed, cm/s | 41.13 | 25.96 | 36.68 | 28.75 |
| Peak excursion, cm | 20.04 | 11.85 | 17.59 | 13.09 |
| RMS from initial, cm | 11.32 | 6.74 | 9.85 | 7.22 |
| Max pairwise displacement, cm | 20.98 | 12.39 | 18.47 | 13.79 |
| Net displacement, cm | 18.81 | 11.53 | 16.56 | 12.79 |
| Excursion duration, s | 0.337 | 0.373 | 0.348 | 0.359 |
| Jitter RMS, cm | 1.274 | 0.756 | 1.134 | 0.863 |
| Penetration, cm | 0.345 | 0.297 | 0.269 | 0.288 |
| Contact event F1 | 0.306 | 0.281 | 0.302 | 0.284 |
| Text cosine | 0.537 | 0.518 | 0.527 | 0.512 |

Against reconstruction only, paired differences were root −0.1465 [−0.2045, −0.0971] m/s, swing −0.2831 [−0.3778, −0.1899] m/s, sticking −12.37 [−17.37, −7.70] cm/s and peak excursion −6.94 [−10.32, −3.98] cm. Against previous covariance, root was −0.0959 [−0.1307, −0.0657] m/s and sticking −7.93 [−11.16, −4.99] cm/s. Against original physics, root was +0.0178 [0.0113, 0.0259] m/s and sticking +2.80 [1.54, 4.36] cm/s. Intervals are paired source bootstrap 95% intervals.

The full 48-source raw panel had 23.88 versus 38.09 cm/s at initialization, with root 0.262 versus 0.367 m/s. The EMA had 37.94 cm/s and root 0.366 m/s. Raw generated empirical physical NLL was 9,267 versus 16,752 at initialization. Lower NLL and smaller excursions accompanied less movement. Held-out raw native VLB was −8304.7 versus −8327.1 for reconstruction only, paired +22.4 [−3.3, 54.8]; native MSE was 0.01191 versus 0.01309. VLB uses one matched native noise/mask draw per batch. Its sign reflects the implemented continuous-density convention.

## Episode interpretation and artifacts

Excursion is the maximum distance from the initial support point, RMS uses all episode frames, pairwise displacement is the maximum over all frame pairs, and net is the endpoint distance. Excursion duration is the span above half the peak of the five-frame-smoothed trajectory. Jitter is RMS deviation from that centered boxcar. These measurements detect outward-and-return motion even when net displacement is small. The evaluation-only episode labels use heuristic thresholds described in `results/episode_types.json`. In the raw empirical arm, 224 episodes were sustained, 2 outward-return, 41 jitter-dominated and 119 mixed. These counts are descriptive and short episodes are ambiguous. No such thresholds enter training.

`offline/` contains calibration, validation, assumptions, tests and frozen gradients. The 72 MB covariance and episode cache are stored on the server with hashes in `offline/artifacts.json`. `results/` contains per-source generation metrics, episode measurements, paired intervals, native VLB, training logs and movement gates. `figures/` contains fixed first-two-source matched raw contact sheets. The corresponding animations are on the server with checksums in `figures/manifest.json`. `checkpoint_manifest.json` records the final raw/EMA checkpoint.

From the repository root with the MARDM environment, the calibration is reproduced by `python -m research.empirical_temporal_covariance.fit_windows --device cuda:2 --out /new/calibration`. Use `python -m research.empirical_temporal_covariance.validate --dir /new/calibration` and the analogous `assumptions` command for validation. The gated single-arm command is `sh research/empirical_temporal_covariance/run_with_gate.sh /new/training /path/window_covariances.npz cuda:2`; the runner verifies the frozen covariance hash. The committed calibration hash must match the reproduced file. Existing controls were reused, with no additional training arms.
