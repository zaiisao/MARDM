# Complete root-velocity oracle

## Decision

**Conditioning did not pass the preregistered generation check.** Physics training and the two matched continuations were not started. The new projection changes outputs slightly, but correct velocity did not improve relative-foot velocity over zero or shifted velocity on the fixed 12-source check. This result applies to the tested projection-only reconstruction adaptation and budget. It does not establish that every velocity-conditioned model must fail.

## Implementation

The direct diffusion condition retains the existing 56 ordered contact features and adds a zero-initialized linear projection of eight values, the four ordered frame velocities in each latent token. The MAR contact pathway remains disabled. Velocities are recovered from recorded world-space horizontal root positions at 20 Hz, with frame zero set to zero. No velocity prior is trained.

The optional decoded-world operation integrates supplied horizontal velocity from the predicted initial root. It translates all joints horizontally, preserving relative pose, orientation and vertical motion. The original independent physical factors can consume this same corrected world. The latent reconstruction target remains unchanged, so this is not an exact conditional ELBO. The original latent and the externally imposed trajectory must be interpreted separately.

Initialization uses the raw step-25 checkpoint from the preceding oracle experiment. The zero projection reproduced the original prediction and loss exactly. The synthetic integration contract and three focused unit tests passed.

## Conditioning adaptation

Only the new velocity projection was trained, using derived reconstruction NLL. The generator and upstream components remained frozen. AdamW used learning rate 2e−4, betas (.9,.99), zero weight decay, batch size 16 and clipping at 1. The initial 250 updates did not pass the gate. A bounded continuation reached 1,000 total updates with the same settings. The extension used fresh AdamW moments because the first phase saved projection weights only.

Fixed-panel teacher-forced reconstruction NLL at steps 0/25/100/250/500/1000 was −9605.49/−9604.98/−9604.57/−9605.12/−9609.04/−9612.30. Native MSE was .004028 at both endpoints. These values average three fixed batches and are not generation scores.

On 12 fixed sources, with matched text, contact plans, noise and sampler settings, the step-1000 relative-foot velocity RMS errors were

| Velocity condition | Error, cm/s | Change in relative velocity from correct, cm/s |
|---|---:|---:|
| Correct | 48.305 | 0 |
| Zero | 48.263 | 3.751 |
| Half | 48.286 | 1.716 |
| Increased 1.5× | 48.281 | 1.753 |
| Shifted 12 frames | 48.150 | 2.976 |

The paired zero-minus-correct error was −.042 [−.607, .449] cm/s. Shifted-minus-correct was −.155 [−.556, .115] cm/s. The projection of the correct-minus-zero relative velocity change onto negative recorded root velocity was .0055 [−.0083, .0185]. At 250 updates the zero-minus-correct error was .067 [−.089, .246] cm/s. The fixed gate required positive zero-control confidence bounds, a positive shifted-control mean advantage and a positive directional-projection confidence bound. Neither checkpoint passed. No physics update or scratch optimizer diagnostic was run after the failed gate.

## Full-panel native versus enforced views

The 48-source evaluation uses matched CFG 1, 18 MAR iterations and 50 DDPM steps. Both views share the generated latent. The enforced view integrates the recorded velocity during decoding. Root preservation is guaranteed by construction.

| Moving-caption sources | Initial native | Adapted native | Adapted enforced |
|---|---:|---:|---:|
| Root speed, m/s | .418 | .446 | .450 |
| Swing speed, m/s | 1.037 | 1.092 | 1.303 |
| Body speed, m/s | .665 | .691 | .742 |
| Root-relative body speed, m/s | .305 | .311 | .311 |
| Sticking speed, cm/s | 33.858 | 34.724 | 48.942 |
| Peak excursion, cm | 16.941 | 17.439 | 20.054 |
| Temporary return, cm | .783 | .705 | 2.893 |
| Penetration, cm | .301 | .309 | .309 |
| Contact event F1 | .293 | .279 | .279 |
| Native latent text cosine | .533 | .534 | .534 |

There are 32 moving sources, 30 with sticking and 31 with swing measurements. Adapted-minus-initial native sticking was +.866 [−.020, 1.992] cm/s. Enforcing the root on the adapted output changed sticking by +14.218 [8.827, 20.102] cm/s and temporary return by +2.188 [.509, 5.075] cm. Relative-foot error stayed 65.539 cm/s. The enforced root velocity matched the supplied velocity to a maximum absolute error of 9.54e−6 m/s across the full panel. The native root velocity error was 59.609 cm/s on moving sources.

Across all 48 sources, adapted native/enforced sticking was 28.078/39.980 cm/s, a paired difference of +11.902 [7.949, 16.129]. This intervention can disrupt root–foot cancellation. It cannot demonstrate how a successfully conditioned, physics-trained generator would behave.

Text scores use the native decoded feature sequence for both views; the translated world has no separate semantic-encoder score. Bone lengths and root-relative movement are invariant to horizontal translation. At state changes, support-selection jumps averaged 2.468 cm across 43 sources with boundaries, with a maximum 12.831 cm. These are differences between selected support points at the same frame, not skeletal discontinuities.

## Evidence and limitations

`results/` contains adaptation logs, checkpoint hashes and projection weights, conditioning checks, per-source full-panel results, paired bootstrap summaries and boundary measurements. Bootstrap intervals use 10,000 source resamples with seed 91019. `figures/` shows the first three fixed sources. Full example arrays are stored under `/disk3/jaehoon/complete_root_velocity_oracle_20261222/evaluation/`.

The matched continuation runner is present behind the passing-gate requirement. Its physics branch was not executed or validated. The initial 250-update status in `outcome.json` is superseded by `final_status.json`. No claim is made about the physical-training hypothesis or the need for enforced translation after successful conditioning.
