# Corrected endpoint checkpoint: physical panel at update 9,958

The corrected-run EMA checkpoint was evaluated on the established 256-prompt panel (18 DDPM steps, CFG 4.5, temperature 1.0). Training remained on GPU 0; panel inference ran on GPU 1. All contact values below are **geometric proxies** from decoded feet; this panel does not provide generated-motion contact labels. The sliding proxy selects low distal-foot height and low vertical speed, then measures horizontal speed. Jitter is the existing joint jerk RMS metric.

Checkpoint SHA-256: `f33a794cc560932423c14cb9c1a9d324a952749375c423cf651f83190ce1cfca`
Saved generated motions: `/disk2/janine/mardm_geometric_losses_clean_endpoint_20270101/physical_latest_saved/generated_motion_tensors.npz` (SHA-256 `c776250197c589f73b17ea95aecabbd71c9720f6bbad168396ea1d7821723e7a`)
Panel prompts/seeds/sampler matched the existing update-8,809 and vanilla evaluations. The update-8,809 checkpoint came from the earlier run with the incorrect clean-latent endpoint; this is a descriptive comparison across different run stages, not an isolated endpoint-fix causal estimate.

| Metric | Corrected update 9,958 | Prior update 8,809 | Change | Vanilla update 191,500 | Change |
|---|---:|---:|---:|---:|---:|
| Root horizontal speed (cm/s) | 35.088 | 43.863 | -20.0% | 53.294 | -34.2% |
| Root horizontal path length (m) | 2.453 | 3.137 | -21.8% | 3.491 | -29.7% |
| Mean joint speed (m/s) | 0.695 | 0.943 | -26.3% | 0.771 | -9.9% |
| Mean joint acceleration (m/s²) | 13.185 | 19.487 | -32.3% | 5.900 | +123.5% |
| Low-and-slow foot sliding proxy speed (cm/s) | 81.099 | 104.937 | -22.7% | 33.792 | +140.0% |
| Geometric contact proxy fraction (%) | 17.474 | 10.741 | +62.7% | 50.044 | -65.1% |
| Geometric contact proxy duration (s) | 0.063 | 0.061 | +4.5% | 0.497 | -87.3% |
| Foot-joint-center penetration fraction (%) | 4.611 | 4.347 | +6.1% | 1.221 | +277.6% |
| Jerk RMS jitter proxy (m/s³) | 507.312 | 778.604 | -34.8% | 168.581 | +200.9% |


## Paired source-cluster changes

These are source-weighted paired mean differences (update 9,958 minus reference); 95% bootstrap intervals resample the 247 motion IDs, retaining repeated prompts within each source. Contact and penetration differences are percentage points.

| Metric | vs update 8,809: difference [95% CI] | vs vanilla: difference [95% CI] |
|---|---:|---:|
| Root horizontal speed | -8.790 [-9.471, -8.084] cm/s | -18.385 [-25.581, -11.953] cm/s |
| Root path | -0.686 [-0.742, -0.629] m | -1.045 [-1.401, -0.707] m |
| Mean joint speed | -0.249 [-0.255, -0.242] m/s | -0.076 [-0.149, -0.008] m/s |
| Mean joint acceleration | -6.309 [-6.428, -6.191] m/s² | +7.329 [+6.815, +7.801] m/s² |
| Foot sliding proxy speed | -23.738 [-25.417, -22.014] cm/s | +47.503 [+43.730, +50.962] cm/s |
| Geometric contact proxy fraction | +6.719 [+6.333, +7.103] percentage points | -32.911 [-36.049, -29.648] percentage points |
| Geometric contact proxy duration | +0.003 [+0.002, +0.004] s | -0.446 [-0.580, -0.331] s |
| Foot-joint-center penetration fraction | +0.256 [+0.103, +0.412] percentage points | +3.364 [+3.050, +3.668] percentage points |
| Jerk RMS jitter proxy | -271.619 [-277.166, -265.929] m/s³ | +339.434 [+323.101, +354.031] m/s³ |

The paired CSV contains mean differences and 95% source-cluster bootstrap intervals (10,000 resamples). Repeated prompt rows were averaged within each motion ID before resampling; 247 source IDs and 256 matched prompt rows were available. The summary metrics themselves are means across the 256 panel rows.

## Interpretation

At this saved checkpoint, root speed/path, joint speed, joint acceleration, jerk RMS, and the conditional foot-sliding proxy are all lower than the prior update-8,809 run. The geometric low-and-slow proxy fraction is higher, while its mean episode duration remains about 0.06 s. Compared with vanilla, root and joint speed are lower, but joint acceleration, jerk RMS, sliding speed, and foot-joint-center penetration are higher; the geometric contact proxy fraction is lower. These are descriptive panel metrics, not evidence that contact labels or contact-state compliance improved.

The joint velocity term logged during training is a separate decoded 22-joint frame-displacement matching loss. This panel instead measures generated world-space motion after sampling. Neither metric alone establishes state-correct foot execution.
