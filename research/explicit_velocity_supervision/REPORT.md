# Explicit velocity supervision

**Conditioning verdict: FAIL.** The native root response increased modestly, but correct velocity did not reliably improve held-out native generation over incorrect velocity. The previous conditioning gate remains failed. No physics continuation or velocity prior was trained.

## Setup

Starting from 83fce3139667937b1559e93328f354bc11bc3dd5, the same pre-adaptation generator and zero velocity projection were used as in the archived joint reconstruction experiment. Only the diffusion MLP and velocity projection were trained. The AE, MAR, contact projection and upstream components stayed frozen. AdamW used learning rates 2e-5 and 2e-4, betas 0.9 and 0.99, zero weight decay and clipping at 1. The continuous optimizer ran 1,000 updates on CUDA device 2 with the same batch offset 2,000 and seed 53000 + step. The objective was derived reconstruction NLL plus the unweighted two-dimensional Gaussian velocity NLL.

World-space horizontal root velocity uses successive recovered positions at 20 Hz. Frame zero and padding are excluded. Each sequence sums valid observations, followed by batch and replica averaging. Cholesky solves include the Gaussian normalizer. The target error mean remains zero. The empirical covariance is a frozen representation-error estimate, not a validated conditional uncertainty model. The virtual observation and denoised point estimate do not constitute an exact conditional diffusion ELBO.

## Calibration and frozen diagnostics

The training-only calibration used 1,024 distinct motion IDs and 128 additional disjoint training IDs for calibration checking. The exact crop manifest is in [calibration.json](results/calibration.json). The fitted mean was (0.00024, 0.00158) m/s, with axis SDs 0.01089 and 0.01416 m/s. Covariance eigenvalues were 0.000114 and 0.000205 (m/s)², giving condition number 1.80. Held-out nominal 95% ellipse coverage was 95.9%. Lag-one axis autocorrelations were 0.43 and 0.31 in the fit panel. Errors were larger above 2 m/s, with only 591 frames in that bin. Full quantiles, lag statistics, speed bins and held-out results are in the calibration file.

The eight matched batches showed velocity/reconstruction gradient-norm ratios of 0.20–44.12, with median 3.10. The covariance is nonsingular but the velocity term can dominate the update. Its raw negative gradient reduced root-error energy on all eight batches. Actual scratch AdamW changes varied substantially and sometimes increased root error. The gradient also reduced sticking energy locally on eight batches, while swing and relative-body energy derivatives had mixed signs. These results establish a local signal and a scale risk, not sustained conditioning. [gradient.json](results/gradient.json) includes all five objective gradients, cosines, directional derivatives, speed strata and scratch updates.

## Held-out conditioning

The fixed 12-source panel used identical text, contact, masks and noise for paired conditions. Teacher forcing covers diffusion indices 0, 12, 25, 37 and 49. At index 49, zero minus correct root error was 0.212 cm/s (95% CI 0.088–0.349). Shifted minus correct relative-foot error was 0.142 cm/s (0.009–0.339). Other-source minus correct relative-foot error was 0.141 cm/s (0.016–0.300). Zero minus correct reconstruction NLL was −0.022 (−0.062 to 0.005). The teacher advantage is small and not consistent across measures. All milestone, timestep and condition results are in [summary.json](results/summary.json) and the compressed per-source files.

### Native generation at step 1,000

Means below use eligible sources. Difference intervals are paired against the archived joint reconstruction-only model.

| Metric | Joint reconstruction | Explicit velocity | Difference, 95% CI |
|---|---:|---:|---:|
| Root speed (m/s) | 0.230 | 0.237 | +0.007 [−0.016, 0.029] |
| Root travel (m) | 1.617 | 1.643 | +0.025 [−0.164, 0.198] |
| Swing speed (m/s) | 0.946 | 1.053 | +0.107 [−0.091, 0.369] |
| Body speed (m/s) | 0.394 | 0.375 | −0.019 [−0.047, 0.011] |
| Root velocity error (cm/s) | 45.202 | 45.305 | +0.102 [−2.717, 4.119] |
| Relative support error (cm/s) | 45.541 | 45.549 | +0.008 [−4.130, 3.807] |
| Sticking speed (cm/s) | 18.574 | 17.171 | −1.403 [−4.620, 1.242] |
| Peak contact excursion (cm) | 8.816 | 8.833 | +0.017 [−1.165, 1.347] |
| Penetration (cm) | 0.580 | 0.614 | +0.034 [−0.030, 0.095] |
| Contact event F1 | 0.120 | 0.112 | −0.008 [−0.092, 0.087] |
| Text cosine | 0.526 | 0.589 | +0.063 [−0.002, 0.148] |

The paired counts are 12 except swing speed with 10 and event F1 with 11. Against initialization, body speed fell 0.107 m/s [−0.205, −0.013] and penetration rose 0.244 cm [0.151, 0.348]. Sticking speed changed −2.440 cm/s [−8.528, 3.694]. Against projection-only, relative error changed −2.756 cm/s [−11.322, 6.875]. No reliable physical improvement is established.

Within the explicit model, zero minus correct relative error was −0.107 cm/s [−1.570, 1.098] and shifted minus correct was +0.212 [−2.048, 1.944]. The old gate requires a positive zero-minus-correct lower confidence bound, positive shifted mean and positive directional projection lower bound. It fails on the first requirement. The relative compensatory projection was 2.77% [0.40%, 5.22%] and the root projection was 3.66% [−0.11%, 7.23%] of the supplied change. The paired root-projection increase versus joint reconstruction was 2.48 percentage points [−1.44, 5.72]. Relative to correct input, root speed changed −0.0228 m/s for zero, −0.0116 for half and +0.0132 for 1.5×. This is measurable sensitivity, with weak evidence of accurate vector following.

The 12-source bootstrap uses 10,000 paired source resamples. Directional projections use sticking transitions and compare matched counterfactual outputs. Independently generated motion can differ in phase from the reference, so reference-relative errors also reflect timing mismatch. The small panel and single run limit conclusions. Contact-shift and side-swap response scores were 0.088 and 0.023 on ten eligible sources. The inherited post-generation enforced-root view is included only as a diagnostic. It never contributes to training or native generation and is not evidence of learned adherence.

## Artifacts and reproduction

[Checkpoint manifest](results/checkpoint_manifest.json) identifies the final server checkpoint and SHA-256. The [training log](results/train_log.jsonl) records every update, with component gradient norms at the first step and milestones. The [matched plots](figures/) show the first three fixed sources. The server run also contains `visual_examples.npz`.

The first storage attempt completed 25 updates before its checkpoint write failed on a full filesystem. Its log is retained in `failed_storage_attempt.jsonl`. The reported run restarted from initialization on storage with sufficient space. Seeds matched, though floating-point GPU results were not bitwise identical. No alternative arm or weight search was run.

From the repository root, using the MARDM environment and a new output directory

```bash
PYTHONPATH=. python -m research.explicit_velocity_supervision.calibrate --device cuda:2 --out /path/to/calibration.json
PYTHONPATH=. python -m research.explicit_velocity_supervision.diagnose --device cuda:2 --calibration /path/to/calibration.json --out /path/to/gradient.json
PYTHONPATH=. python -m research.explicit_velocity_supervision.run --device cuda:2 --calibration /path/to/calibration.json --out /path/to/new/run
PYTHONPATH=. python -m research.explicit_velocity_supervision.other_generation --device cuda:2 --run /path/to/new/run
PYTHONPATH=. python -m research.explicit_velocity_supervision.visualize --device cuda:2 --run /path/to/new/run --out /path/to/figures
```

Copy compact run outputs and the supplemental generation file into the results directory before running `research.explicit_velocity_supervision.summarize` on that directory. The initial batched-decoder optimization failed parity before training and was replaced with the established per-sequence decoder.
