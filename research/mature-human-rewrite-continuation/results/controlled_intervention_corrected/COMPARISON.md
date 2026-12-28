# Controlled contact intervention audit

## Part 1: corrected historical intervention

This is an offline reevaluation of the existing `controlled_contact_generation_32.npz`, using its original 32 panel indices, both generation seeds, posterior plans, geometries and generated world-coordinate arrays. No motion was regenerated. For every edge, the before and after classes are computed separately; only exact `SLIDE → STICK` and `STICK → SLIDE` class changes are included. Mixed same-region stick/slide edges are excluded.

The paired quantity is intervened minus original horizontal support-point speed (m/s). Per-source values aggregate both seeds before source-level bootstrap resampling (20,000 draws). “Unique edges” counts planned foot/time edges once; evaluated edges counts both seeds.

| Arm / weights | Exact transition | Sources | Unique edges | Original speed | Intervened speed | Difference (95% source-bootstrap CI) |
|---|---|---:|---:|---:|---:|---:|
| A / raw | slide → stick | 19 | 617 | 0.834 | 0.862 | +0.028 [−0.122, +0.192] |
| A / EMA | slide → stick | 19 | 617 | 0.743 | 0.769 | +0.026 [−0.027, +0.106] |
| B / raw | slide → stick | 19 | 617 | 0.822 | 1.032 | +0.210 [−0.072, +0.544] |
| B / EMA | slide → stick | 19 | 617 | 0.738 | 0.737 | −0.001 [−0.015, +0.009] |
| A / raw | stick → slide | 32 | 8,136 | 0.410 | 0.623 | +0.213 [+0.152, +0.281] |
| A / EMA | stick → slide | 32 | 8,136 | 0.302 | 0.309 | +0.007 [+0.002, +0.012] |
| B / raw | stick → slide | 32 | 8,136 | 0.397 | 0.646 | +0.248 [+0.172, +0.330] |
| B / EMA | stick → slide | 32 | 8,136 | 0.297 | 0.303 | +0.007 [+0.004, +0.010] |

In the corrected historical data, switching stick→slide increases support speed in both arms and both weight sets. Switching slide→stick does not produce a statistically resolved decrease in any arm/weight set. This corrects the previous classification that counted mixed same-region edges as intervention transitions.

## Part 2: current update-2,000 localized intervention

Not run. At the time of this request the project Python environment reports `torch.cuda.is_available() == False` and `torch.cuda.device_count() == 0`; `nvidia-smi` reports: “couldn't communicate with the NVIDIA driver.” I did not substitute CPU motion generation. The current historical-optimizer directory has update-2,000 generated arrays for its 9-prompt routine, but no matched localized intervention arrays for the existing 32-motion/two-seed plan set. Consequently, localized target-foot, opposite-foot, outside-interval and root responses for current raw/EMA A/B are unavailable. No training or inference was launched.

## Artifacts

`historical_corrected.json`, `historical_corrected.csv` and `historical_corrected_per_source.csv` contain the corrected offline results. The original 32-motion array remains on the server. The evaluation script now applies exact before/after edge classification both in offline audit mode and in its generation-time local summary.
