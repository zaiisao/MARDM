# PIDM-style ground nonpenetration restoration

## Restored likelihood

`B_penetration` is a state-independent probit virtual-observation likelihood over all four HumanML3D ankle/toe joint-center heights (joints 7, 10, 8, 11), with floor `y=0 m`:

`-log Phi((foot_y - bias) / (sigma / sqrt(alpha_bar_t)))`.

The recovered calibration is `bias = -0.001482228 m`, `sigma = 0.0017036806 m`. Valid frame/foot contributions are summed per sequence and averaged over sequences. It shares the same decoded motion estimate and timestep as existing `B_contact`; contact states do not mask it. `c_PIDM` and inverse diffusion-variance weighting were not restored. Height, pitch and velocity likelihoods, tolerance detachment, full geometry gradients and architecture are unchanged.

The manuscript's optional Eq. (31) describes a squared hinge over anatomical support points. The historical production `ground_penetration_nll` is instead a calibrated probit over ankle/toe joint-center proxies; that production formulation is restored here. These proxies are not mesh surfaces.

## Training

One 1,000-update J3 experiment ran on an NVIDIA RTX A6000 (`cuda:0`) with the full-geometry-gradient run's seed, data, batch size, initialization, AdamW groups/rates, warmup and EMA. Checkpoint binaries remain outside Git at `/disk4/jaehoon/physmard_pidm_penetration_20261217/J3/`; hashes for steps 0, 100, 300 and 1,000 are in `results/run_manifest.json`.

All 1,000 updates and 101 gradient samples were finite, with no gradient clipping. Mean terms were `A=-18,562.81`, `B_contact=-1,195.03`, `B_penetration=13.67`, combined `B=-1,181.37`, `C=551.20`, `D=8.95`, total `-20,286.43` nats; final-step `B_penetration=0.281`. Native reconstruction MSE averaged `0.00587` and was `0.00280` at the final update. Penetration gradient norms (generator / geometry posterior) were `193.95 / 0.001274` at initialization and `28.73 / 0.000498` at update 1,000; across sampled updates their means were `220.65 / 0.003541`. The term produces a measurable generator gradient and a small but nonzero geometry-posterior gradient.

## Fixed-panel evaluation

The trained step-1,000 EMA generated ordinary text-conditioned motions from its learned geometry population and contact prior. The fixed 256-entry panel used matched captions, lengths, paired seeds, MAR 18, CFG 4.5 and temperature 1. Ground truth, AE, released MARDM, 48k initializer and full-geometry J3 arrays were reused. The same historical and expanded evaluators ran on all six arrays. B6 inferred plantar-proxy quantities and geometry-derived quantities below are reported separately; neither is anatomical mesh collision ground truth.

| Metric | Released MARDM | 48k initializer | Full-geometry J3 | PIDM J3 |
|---|---:|---:|---:|---:|
| B6 contact coverage | 0.709 | 0.716 | 0.776 | 0.777 |
| B6 contact motion speed (cm/s) | 31.39 | 30.30 | 28.86 | 28.88 |
| B6 fixed-floor positive separation (mm) | 18.63 | 12.15 | 9.28 | 8.23 |
| B6 grounded-probability-weighted support proxy below -5 mm | 43.64% | 46.15% | 48.75% | 49.92% |
| Joint-center penetration rate >5 mm | 0.371% | 0.697% | 1.072% | 1.142% |
| Joint-center mean penetration depth (mm) | 0.075 | 0.109 | 0.209 | 0.224 |
| Joint-center maximum depth (mm) | 211.8 | 77.4 | 336.5 | 345.7 |
| Geometric near-ground penetration fraction | 0.00021 | 0.00042 | 0.00408 | 0.00380 |
| Low-frequency contact drift (cm/s) | 28.56 | 28.91 | 28.08 | 28.18 |
| Contact high-frequency jitter (cm) | 0.671 | 0.700 | 0.709 | 0.712 |
| Contact episode displacement (cm) | 9.78 | 9.85 | 10.65 | 10.75 |
| Root-foot cancellation | 0.573 | 0.572 | 0.521 | 0.518 |
| Motion amplitude (m) | 0.0853 | 0.0885 | 0.0852 | 0.0851 |
| Motion encoder FID ↓ | 1.221 | 0.810 | 1.107 | 1.144 |
| R-precision top 1 | 0.152 | 0.137 | 0.156 | 0.145 |
| Matching distance ↓ | 3.072 | 3.054 | 3.099 | 3.097 |
| CLIP alignment ↑ | 0.651 | 0.656 | 0.645 | 0.646 |
| Diversity | 9.663 | 9.617 | 9.266 | 9.347 |

Additional B6-inferred support-speed metrics: persistent-sticking mean speed was `0.0354 / 0.0378 / 0.0383 / 0.0387 m/s` and 95th percentile was `0.0645 / 0.0659 / 0.0666 / 0.0670 m/s` for released / 48k / full-geometry / PIDM J3, respectively. Mean contact-support speed was `0.269 / 0.288 / 0.283 / 0.282 m/s`; the fraction above `0.15 m/s` was `55.6% / 61.7% / 61.4% / 61.3%`. These are B6 posterior-derived labels and speeds, not independent contact annotations.

Compared with full-geometry J3, the new model has nearly identical B6 coverage, contact speed, low-frequency drift, jitter, movement amplitude, and diversity. Persistent-sticking speed did not decrease. Geometric near-ground penetration fraction decreased slightly (`0.00408` to `0.00380`), while the evaluator's near-plane >5 mm rate increased from `23.09%` to `23.44%`. The historical ankle/toe joint-center >5 mm rate and average depth also increased slightly (`1.072%` to `1.142%`, `0.209` to `0.224 mm`). Rare extreme joint-center depth outliers occur in both generated sets (max `336.5` vs `345.7 mm`); this proxy metric includes generated outlier frames and is not a surface-intersection measurement. Overall, this single run does not show a consistent reduction in penetration across independent proxies or a material change in motion quality.

The B6 grounded-probability-weighted support proxy is a classifier-derived statistic, not ground-truth contact or mesh collision. It is reported separately from the independent ankle/toe joint-center and geometric near-floor measurements. Caption-stratified results and all per-motion fields are retained in the JSON deliverables. `evaluation_summary.json` includes paired differences against released MARDM, the 48k initializer and full-geometry J3. The separate `historical_physical_metrics_256.json` includes joint-center penetration distributions and B6 inferred plantar-proxy measures. Generated motions and checkpoint binaries remain outside Git; exact paths and SHA-256 identities are in `results/run_manifest.json`.

One initial launch exited before any optimizer update because the diffusion schedule is stored as a NumPy array. The minimal conversion fix was pushed as `930eab4`; the completed single run then started from the common initialization and completed all 1,000 updates.
