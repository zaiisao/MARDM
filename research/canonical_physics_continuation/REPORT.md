# Canonical physics continuation

**Stopped at 250 updates.** The single native-MSE plus physical-NLL continuation reduced fixed-plan sliding, but substantially suppressed meaningful movement. It did not demonstrate the requested motion-preserving improvement. Updates 500, 1000, 3000 and 5000 were not run.

The disposable optimizer smoke passed. Training and native DDPM/MAR generation used GPU 2. A separate read-only proxy evaluator used GPU 0. The pinned initialization and frozen artifact hashes were verified unchanged. Checkpoint and animation paths and SHA256 hashes are in [checkpoint_manifest.json](checkpoint_manifest.json).

## Native generation

Matched 48-source panel, fixed contact plans, CFG=1, MAR=18, identical seeds. Means below use available sources for each metric. Paired source-bootstrap intervals are in the corresponding `results/step_*.summary.json`. Raw and EMA share the initialization.

| Metric | Initial | 250 raw | 250 EMA |
|---|---:|---:|---:|
| Sticking speed, cm/s | 38.09 | 15.80 | 31.20 |
| Episode drift, cm | 17.86 | 6.50 | 14.99 |
| Event F1 | 0.177 | 0.111 | 0.187 |
| Event error, s | 0.409 | 0.432 | 0.408 |
| Root travel, m | 1.886 | 0.819 | 1.633 |
| Root speed, m/s | 0.368 | 0.149 | 0.312 |
| Swing speed, m/s | 1.053 | 0.653 | 0.951 |
| Penetration, cm | 0.405 | 0.303 | 0.433 |
| Text cosine | 0.445 | 0.447 | 0.441 |

Sticking speed differences at 250 were −22.29 cm/s (raw, CI −30.13 to −15.51, n=46) and −6.89 cm/s (EMA, CI −8.76 to −5.12, n=46). Raw event F1 fell 0.078 (CI −0.133 to −0.026, n=44); event error rose 0.029 s (CI 0.010 to 0.050). EMA event F1 changed +0.010 (CI −0.024 to +0.048, n=47). Text cosine alone does not establish preserved motion.

The moving-caption subset showed raw root speed −23.1% at 100 and −57.7% at 250 (250 CI −65.3% to −47.5%, n=32). Raw swing speed fell 32.1% at 250 (CI −46.5% to −17.0%, n=31). EMA root speed fell 15.3% at 250 (CI −23.0% to −9.1%); swing fell 9.4% (CI −15.4% to −4.0%). Sustained raw root suppression triggered the stop. See `moving_*.json` for paired ratio intervals and `movement_00250.json` for the runner's warning.

Timing, side-swapped and slide-swapped response means changed from 0.158, 0.110 and 30.86 at initialization to 0.101, 0.054 and 12.47 raw, and 0.137, 0.097 and 25.94 EMA. These are directional response scores from the existing evaluator, not event F1. Their denominators are 38, 37 and 46.

## Training proxy

The `proxy_*.json` files report per-batch native MSE and separate sequence-summed height, pitch and velocity NLL on fixed plans. Gradients and cosine are measured on the first batch. These are teacher-forced production-proxy observations, distinct from native generation.

Mean height / pitch / velocity NLL at initialization was 425.41 / 34.89 / 12076.19. At 250 it was −247.32 / −137.89 / 353.15 raw and 293.00 / −13.56 / 7566.94 EMA. Negative continuous NLL values are possible with the retained Gaussian normalizers. The large residual reduction coincides with movement collapse. First-batch native/physical gradient cosine was −0.030 initially, −0.019 raw and −0.037 EMA at 250. These diagnostics do not establish objective incompatibility.

## Artifacts and limitations

The `results/` directory contains per-source native results, paired summaries, proxy metrics, training logs and movement reviews. Raw/EMA states and optimizer/RNG cursors are preserved in the server checkpoint manifest. Matched skeleton and foot-close-up GIFs are on server storage, with paths and hashes in the manifest. Source bootstrap intervals describe this panel and one training run. No independent training-seed uncertainty is estimated. The initial raw and EMA are identical. The experiment stopped before the later requested milestones, leaving their outcomes unknown.
