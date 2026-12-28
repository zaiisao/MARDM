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

## Stage 3: raw-weight four-way generation audit

The raw update-2,000 A/B generators were evaluated on the same 256 prompts and source motions as the saved EMA A1/A2/B1/B2 panels. Prior and posterior plans, geometry, seed 58021, CFG 1, 18 MAR iterations, 50 DDPM steps, AE and normalizer were held fixed. The evaluator verified matching source motion, caption, length and geometry across all four raw conditions. Generated arrays remain in the server's `contact_panels` directory; compact results and source-paired intervals are in `prior_posterior_contact_step_2000_raw.{json,csv}` and `raw_minus_ema_contact_step_2000.json`.

### Generation quality (256-motion point estimates)

| Condition | Weights | FID | Diversity | R-Precision top 1 | Matching distance | CLIP |
|---|---|---:|---:|---:|---:|---:|
| A1 prior | EMA | 1.230 | 8.523 | 0.301 | 4.396 | 0.521 |
| A1 prior | raw | 2.874 | 8.270 | 0.301 | 4.564 | 0.514 |
| A2 posterior | EMA | 1.261 | 8.536 | 0.301 | 4.401 | 0.522 |
| A2 posterior | raw | 2.907 | 8.496 | 0.281 | 4.501 | 0.523 |
| B1 prior | EMA | 1.247 | 8.517 | 0.320 | 4.435 | 0.520 |
| B1 prior | raw | 7.224 | 7.949 | 0.211 | 5.369 | 0.437 |
| B2 posterior | EMA | 1.258 | 8.519 | 0.309 | 4.441 | 0.517 |
| B2 posterior | raw | 6.402 | 8.036 | 0.227 | 5.211 | 0.452 |

These are fixed-panel point estimates. The raw physics-trained generator has a large quality regression relative to its EMA; the raw reconstruction-only generator also has higher FID. The EMA generator's quality therefore cannot be read as simply hiding an otherwise equivalent raw generator.

### Physical motion and contact

At 2 SD height tolerance, paired source means are:

| Condition | Weights | Near-ground support speed (m/s) | Ground-contact coverage | Root travel (m) | Root-relative joint speed (m/s) | Airborne foot speed (m/s) | Airborne clearance (m) | Penetration (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A1 prior | EMA | 0.314 | 0.962 | 1.845 | 0.212 | 1.047 | 0.114 | 5.1 |
| A1 prior | raw | 0.514 | 0.761 | 2.641 | 0.323 | 1.268 | 0.115 | 8.9 |
| A2 posterior | EMA | 0.314 | 0.962 | 1.849 | 0.212 | 1.062 | 0.112 | 5.1 |
| A2 posterior | raw | 0.525 | 0.760 | 2.782 | 0.330 | 1.355 | 0.136 | 8.9 |
| B1 prior | EMA | 0.314 | 0.962 | 1.834 | 0.212 | 1.065 | 0.116 | 5.3 |
| B1 prior | raw | 0.485 | 0.782 | 2.932 | 0.345 | 0.999 | 0.074 | 5.5 |
| B2 posterior | EMA | 0.316 | 0.963 | 1.842 | 0.213 | 1.076 | 0.115 | 5.3 |
| B2 posterior | raw | 0.490 | 0.786 | 3.053 | 0.346 | 1.023 | 0.077 | 5.6 |

The corresponding 2-SD near-ground high-frequency jitter RMS is 0.144–0.158 m/s for EMA and 0.258–0.269 m/s for raw. The recorded-motion reference is 0.187 m/s. Sustained root speed, root displacement, penetration frequency and joint ROM are available per source in the same audit tables.

Prescribed-STICK measures at the 2-SD tolerance are:

| Condition / plan | Weights | Prescribed support speed (m/s) | Speed on realized-contact edges (m/s) | Mean net / path per STICK interval (m) | Ground-contact coverage |
|---|---|---:|---:|---:|---:|
| A1 / prior | EMA | 0.326 | 0.287 | 0.223 / 0.388 | 0.962 |
| A1 / prior | raw | 0.493 | 0.443 | 0.280 / 0.506 | 0.761 |
| A2 / posterior | EMA | 0.311 | 0.286 | 0.234 / 0.412 | 0.962 |
| A2 / posterior | raw | 0.423 | 0.394 | 0.234 / 0.502 | 0.760 |
| B1 / prior | EMA | 0.325 | 0.288 | 0.223 / 0.388 | 0.962 |
| B1 / prior | raw | 0.508 | 0.429 | 0.359 / 0.606 | 0.782 |
| B2 / posterior | EMA | 0.309 | 0.286 | 0.234 / 0.414 | 0.963 |
| B2 / posterior | raw | 0.428 | 0.382 | 0.320 / 0.583 | 0.786 |

The recorded-motion references at the same 2 SD tolerance are 0.252 m/s near-ground support speed, 2.287 m root travel, 0.261 m/s root-relative joint speed and 1.210 m/s airborne foot speed. Raw weights are not a physical improvement over EMA in absolute sticking: raw contact-conditioned support speed is about 0.38–0.50 m/s versus about 0.286–0.291 m/s for EMA. Raw has substantially more motion and lower near-ground coverage, so its reduced compliance cannot be attributed to an across-the-board loss of movement. It also has higher near-ground jitter and penetration, and its lower contact coverage leaves open how much is airborne execution versus missing support.

Physics versus its matched raw control is mixed. On geometry-selected near-ground support speed, B1−A1 is −0.0271 m/s (95% paired CI −0.0565 to +0.0008, n=253); B2−A2 is −0.0376 m/s (−0.0682 to −0.0089, n=254). Root travel moves in the opposite direction: +0.291 m (95% CI +0.100 to +0.475) and +0.271 m (+0.069 to +0.474). Root-relative joint speed rises by +0.0220 m/s (+0.0098 to +0.0340) and +0.0165 m/s (+0.0043 to +0.0283). Thus this raw B-vs-A change is not general motion suppression. However, airborne foot speed falls by 0.170/0.218 m/s and clearance by 3.8/5.6 cm, with paired intervals excluding zero; this is a material swing-foot trade-off, not evidence of preserved gait.

For prescribed sticking intervals, B−A raw differences in support speed conditioned on realized contact are −0.0131 m/s on prior plans (95% CI −0.0449 to +0.0163) and −0.0171 m/s on posterior plans (−0.0490 to +0.0108): neither resolves from zero. Mean net displacement per prescribed STICK interval increases by 7.9 cm (+5.1 to +10.9) and 8.6 cm (+5.7 to +11.6). B raw also reduces mean penetration by about 3.4 mm relative to A raw. The evidence does not show reliable sticking improvement, even though the plan-independent speed point estimates are lower.

Raw-versus-EMA paired source intervals are included for both height tolerances and all conditions. At 2 SD, raw-minus-EMA near-ground speed is +0.171 to +0.209 m/s, root travel +0.795 to +1.211 m, and ground-contact coverage −0.177 to −0.202 (all 95% CIs exclude zero). The complete raw and EMA four-way contrasts and source-paired raw-minus-EMA contrast interactions are retained in the JSON artifacts. No confidence interval is reported for FID or other aggregate evaluator metrics.

## Stage 4: controlled generated-motion plan edits

Actual motions were regenerated from update-2,000 A/B raw and EMA weights for 32 representative panel indices previously used by the direct contact-intervention study, under two fixed seeds (2026121501 and 2026121502). Each output used identical caption, length, geometry and generation randomness across the original posterior, one-token temporal shift, left/right swap, and support-region-preserving STICK/SLIDE swap. The two seed outputs were averaged per motion source before bootstrap; arrays are in the server-side `controlled_contact_generation_32.npz`. Per-motion metrics and source-paired plan contrasts are in `controlled_contact_generation.{json,csv}` and `controlled_contact_plan_paired.json`.

The clearest directional test is on edges that were SLIDE in the original plan and became STICK after the swap. If the model followed the edited contact instruction, horizontal support speed should fall on these same edges. Instead, its mean change is positive: A raw +0.123 m/s (95% CI −0.006 to +0.288, n=26 sources) and B raw +0.163 m/s (+0.035 to +0.303, n=26). EMA changes are near zero: A +0.0065 m/s (−0.0044 to +0.0176) and B +0.0045 m/s (−0.0033 to +0.0126). The reciprocal original-STICK-to-SLIDE edges do speed up as expected under raw weights (+0.309/+0.320 m/s, CIs +0.215 to +0.413 and +0.236 to +0.408, n=32), but that one-sided response does not demonstrate sticking. Under the complete STICK/SLIDE swap, plan-independent near-ground speed rises by +0.107 m/s for A raw and +0.100 m/s for B raw, with source-paired intervals excluding zero; root travel and root-relative joint speed also rise. This is contact sensitivity with poor directionality for the sticking objective, not successful foot locking.

The left/right swap does not show a reliable exchange of foot-specific sticking behavior. A coarse cross-foot test asks whether left/right support speeds after the swap match the opposite foot's pre-swap speed better than the same foot's. Cross-minus-same absolute error is +0.050 m/s for A raw (95% CI −0.018 to +0.137) and +0.041 m/s for B raw (−0.017 to +0.108), n=32; the intervals include zero and do not indicate a transfer. This measure is only a diagnostic of symmetry, not a ground-truth label-transfer test.

## Conclusions

1. **EMA lag is real.** Raw `physical_embed` parameters and the direct clean-latent response are much larger than EMA at update 2,000. Stage 3/4 show that this extra raw sensitivity is not useful sticking: it worsens absolute slip and generation quality, and STICK/SLIDE edits do not reliably reduce speed on the newly prescribed sticking edges.
2. **Raw physics is not just suppressing all motion.** In the 256-panel raw B-vs-A comparison, root travel and root-relative joint speed increase, while near-ground support speed and penetration decrease slightly. However, airborne foot speed and clearance also fall substantially, and prescribed-STICK interval displacement grows. This is a mixed articulation trade-off with weak or absent sticking improvement, not a clean win.
3. **EMA improves the generator's overall quality and physical stability at this checkpoint.** It also has far less contact sensitivity. The present results cannot tell whether a differently timed/decayed EMA would retain the raw model's useful non-contact behavior without its severe generation-quality regression; changing EMA was outside this audit.
4. **Neither raw nor EMA satisfies the contact objective.** EMA largely ignores local plan edits and retains high slipping; raw responds but often in the wrong direction and has worse absolute contact execution. The one clear raw response is that STICK-to-SLIDE edits increase speed. The inverse edit fails to reduce it.
5. **No production change is warranted from this diagnostic.** The next investigation should preserve the current mathematical corrections and focus on the learned conditioning path and physical objective. This audit does not establish whether the problem is primarily loss calibration, training duration/EMA timing, conditioning representation, or an interaction among them.

## Interim interpretation

The evidence supports A for parameter magnitude and direct denoiser sensitivity: raw weights have learned a contact-dependent pathway that EMA has substantially attenuated by update 2,000. Stage 3 does not show that raw responsiveness is physically successful. Raw weights sharply degrade generation quality and, despite higher overall root/articulation motion, still have worse absolute near-ground support speed and contact coverage than EMA. The raw physics arm lowers penetration and slightly lowers near-ground speed versus its raw control, but sticking-interval displacement rises and swing-foot motion/clearance fall. This rules out simple whole-body motion suppression as the only explanation, but leaves a plausible local swing-motion trade-off. Stage 4 tests the contact edits on matched generated clips and checks whether a STICK instruction changes the requested foot at the requested times.
