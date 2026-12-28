# Raw versus EMA contact-conditioning diagnostic

## Scope and checkpoint availability

The continuation was still active at update 4,810 when this inference-only request arrived. I sent its existing command a graceful interrupt; it exited with status 130. The final training record is update 4,810. The last resumable checkpoint is update 2,000, which preserves raw weights, EMA, optimizer, scheduler, and RNG/data position. The interrupted process did not emit an update-4,810 interruption checkpoint. No training was resumed or launched. Two experiment-specific waiters for unavailable update-5,000 artifacts were stopped; no unrelated worker was targeted.

This diagnostic uses the existing A and B update-0, 100, 500, 1,000 and 2,000 checkpoints. Exact SHA256 values are in `raw_ema_parameter_audit.json`. The checkpoint files and larger motion arrays remain on the server.

## Stage 1: parameter inspection

The physical projection has 68 input columns: 0–55 are 2 feet × 4 temporal slots × 7 contact states, and 56–67 are 2 × 6 geometry values. At update 0, `physical_embed.weight` is exactly zero in both raw and EMA states, so raw/EMA ratios and cosine are undefined. It is present in both state dictionaries at every checkpoint and becomes nonzero after update 0.

| Arm | Update | Raw physical norm | EMA physical norm | Raw/EMA norm ratio | Raw state norm | EMA state norm | Raw geometry norm | EMA geometry norm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 100 | 0.02670 | 0.0000978 | 273.0 | 0.02472 | 0.0000895 | 0.01009 | 0.0000394 |
| A | 500 | 0.33166 | 0.006162 | 53.8 | 0.32308 | 0.005951 | 0.07496 | 0.001600 |
| A | 1,000 | 0.96683 | 0.03489 | 27.7 | 0.94176 | 0.03405 | 0.21873 | 0.007636 |
| A | 2,000 | 2.58594 | 0.19142 | 13.5 | 2.48448 | 0.18517 | 0.71726 | 0.04855 |
| B | 100 | 0.02692 | 0.0000987 | 272.8 | 0.02494 | 0.0000903 | 0.01013 | 0.0000398 |
| B | 500 | 0.33959 | 0.006293 | 54.0 | 0.33134 | 0.006088 | 0.07440 | 0.001593 |
| B | 1,000 | 0.99647 | 0.03594 | 27.7 | 0.97238 | 0.03513 | 0.21776 | 0.007562 |
| B | 2,000 | 2.67904 | 0.19867 | 13.5 | 2.57516 | 0.19257 | 0.73880 | 0.04885 |

At update 2,000, raw-to-EMA cosine is 0.9560 for A and 0.9572 for B. The raw physical projection has moved much farther from its zero initialization than its EMA copy, consistent with substantial EMA lag. This is a parameter-space result, not proof that raw contact conditioning is useful. At update 2,000 the raw/EMA Frobenius norms of `cond_embed.weight` are 36.1/35.6 (A) and 36.1/35.6 (B); for `input_proj.weight` they are 69.8/68.2; for `res_blocks.0.mlp.0.weight` they are 78.0/77.7. Their raw/EMA cosines remain 0.9902/0.9897, 0.9981/0.9981 and 0.9971/0.9970, respectively. Full RMS, displacement-from-initialization, controls and every checkpoint are in the CSV/JSON tables.

The near-identical early A/B magnitudes and the sizeable raw/EMA gap motivate the functional tests below. They do not establish either successful contact adherence or motion suppression.

## Stage 2 status

Functional sensitivity is being measured on the first 32 motions from the existing update-2,000 validation panel, with matched latent inputs, masks, text context, timesteps, and diffusion noise. It compares posterior, one-token-shifted, left/right-swapped, STICK/SLIDE-swapped, zero-state-with-geometry, and disabled-physical-conditioning inputs for both raw and EMA checkpoints at updates 0, 100, 500, 1,000 and 2,000.

## Stage 2: matched denoiser sensitivity

Completed on the first 32 rows of the saved panel. The replayed unnormalized ground-truth world motions match the saved panel to maximum absolute error `9.54e-7 m`; captions and valid lengths match exactly. Each plan intervention uses the same AE latent, mask, MAR input, timestep, and fixed diffusion noise. The two mask cases are a deterministic half-valid-token mask and a full-valid-token mask; diffusion indices 2, 25 and 47 are the low, middle and high noise cases in this 50-step training diffusion.

At update 0, all contact-plan interventions produce exactly zero change in predicted clean latent (`max RMS delta = 0`). At update 2,000, the raw model has materially larger response than EMA:

| Arm / weights | State projection RMS | Geometry projection RMS | MAR projection RMS | State / MAR RMS | STICK↔SLIDE swap Δx0 RMS | Shift Δx0 RMS | Left/right swap Δx0 RMS | Zero-state vs disabled Δx0 RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A raw | 0.04759 | 0.03030 | 0.82499 | 5.90% | 0.01707 | 0.01077 | 0.01489 | 0.00611 |
| A EMA | 0.00345 | 0.00205 | 1.77087 | 0.20% | 0.00061 | 0.00028 | 0.00034 | 0.00018 |
| B raw | 0.04844 | 0.03121 | 0.90713 | 5.44% | 0.01867 | 0.01215 | 0.01712 | 0.00611 |
| B EMA | 0.00353 | 0.00206 | 1.76920 | 0.20% | 0.00062 | 0.00028 | 0.00036 | 0.00018 |

Values average the six mask/timestep combinations. `Δx0 RMS` is measured against the original posterior-plan output. The last column compares the zeroed-state/kept-geometry prediction directly with the fully disabled prediction. Thus the update-2,000 raw models respond to contact-state edits, and geometry also has a smaller distinct contribution. The update-2,000 EMA responses are around 28–50 times smaller for the plan edits shown. This supports A as a parameter and denoiser-sensitivity finding: EMA has substantially attenuated learned contact conditioning.

Response is not the same as successful adherence. For the STICK/SLIDE swap, latent RMSE to the recorded target rises from 0.12453 to 0.12612 for A raw and from 0.13447 to 0.13678 for B raw; EMA changes are much smaller (A 0.11294 to 0.11300, B 0.11292 to 0.11299). These are reconstruction-error effects, not physical measurements. Stages 3–4 test whether the raw response moves generated support points in the instructed direction and how that affects physical execution and motion quality.

Full checkpoint-by-mask-by-timestep-by-intervention rows and configuration are in `raw_ema_contact_sensitivity.{json,csv}`. The reproducible script is `raw_ema_contact_sensitivity.py`.
