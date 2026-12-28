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
