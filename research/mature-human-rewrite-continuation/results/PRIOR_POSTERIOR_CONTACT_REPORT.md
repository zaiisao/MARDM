# Prior versus posterior contact conditioning at update 2,000

## Design and provenance

This is an inference-only four-way comparison on the existing 256-motion HumanML3D panel. The common valid checkpoints were update 2,000 EMA: A `/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/reconstruction/step_2000.pt` (SHA256 `f11d3662950d3d0b7d46832703613482088c9aa3c8b4215d90525b9bbe01f47a`) and B `/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/physics_c_0.0003890523122530724/step_2000.pt` (SHA256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`). The panel uses seed 58021, CFG 1, temperature 1, 18 MAR iterations and 50 DDPM steps. The fixed AE and normalization are those used by the existing panel audit.

The posterior schedule is a single FFBS sample per recorded reference motion from the current frozen training posterior, checkpoint SHA256 `d3ad55d42fc491ee0ae9a4147f49edbbece3b62d2ac681bb2c0266b59350b434`, using posterior-plan seed 71000. It is shared exactly by A2 and B2. Only contact states are taken from the posterior. Geometry remains the fixed deployment geometry. In each condition the deployment prior sampler still runs before its states are optionally replaced, so it consumes the same random stream as A1/B1. An A1 replay with its saved prior states reproduced the existing A1 world array exactly (maximum absolute difference 0); A2 and B2 have identical posterior state arrays.

| Condition | Generator | Supplied plan |
|---|---|---|
| A1 | reconstruction-only | deployment prior |
| A2 | reconstruction-only | recorded-motion posterior sample |
| B1 | physics-trained | deployment prior |
| B2 | physics-trained | same recorded-motion posterior sample as A2 |

## Generation quality

| Condition | FID | Diversity | R-Precision top 1 | Matching score | CLIP |
|---|---:|---:|---:|---:|---:|
| A1 | 1.2301 | 8.5231 | 0.3008 | 4.3962 | 0.5215 |
| A2 | 1.2613 | 8.5362 | 0.3008 | 4.4013 | 0.5217 |
| B1 | 1.2470 | 8.5165 | 0.3203 | 4.4349 | 0.5196 |
| B2 | 1.2583 | 8.5187 | 0.3086 | 4.4409 | 0.5173 |

These are single fixed-panel point estimates; no uncertainty is available for FID or the evaluator metrics here. None indicates a large quality separation among the four conditions.

## Contact-plan measures

At the 2-SD height tolerance (4.06 cm), prescribed sticking speed, speed conditioned on realized contact, net interval displacement, cumulative interval path, fraction below the 2-SD sticking-speed tolerance (6.53 cm/s), support-height compliance, and prescribed AIR incompatibility are:

| Condition | Plan | Prescribed STICK speed (m/s) | Speed on realized-contact edges (m/s) | Net / path per STICK interval (m) | Within speed tolerance | Support-height compliance | AIR frames with near-ground support |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | prior | 0.3258 | 0.2865 | 0.2230 / 0.3880 | 31.6% | 91.5% | 94.2% |
| A2 | posterior | 0.3107 | 0.2860 | 0.2338 / 0.4125 | 32.2% | 91.7% | 94.9% |
| B1 | prior | 0.3250 | 0.2877 | 0.2225 / 0.3878 | 32.0% | 91.6% | 94.5% |
| B2 | posterior | 0.3093 | 0.2858 | 0.2340 / 0.4139 | 32.4% | 91.7% | 95.1% |

Prior schedules prescribe 13.50% AIR, 70.88% STICK transitions and 7.98% SLIDE transitions, with 8.99 sticking intervals per source averaging 1.82 s. Posterior schedules prescribe 14.28% AIR, 70.40% STICK and 7.66% SLIDE, with 9.55 intervals averaging 2.16 s. These posterior paths are inferred plans, not ground-truth annotations. Both masks have high realized contact coverage; prescribed AIR often fails to correspond to a lifted support point.

Source-paired 95% intervals show no physics benefit on prescribed sticking speed conditioned on realized contact: B1−A1 on prior masks is +0.119 cm/s [−0.535,+0.840], n=256; B2−A2 on posterior masks is −0.024 cm/s [−0.330,+0.260], n=251. Net sticking-interval displacement changes are −0.047 cm [−0.392,+0.376], n=256 and +0.018 cm [−0.424,+0.625], n=253, respectively. Cross-evaluation against the same prior and posterior masks is also included in the JSON/CSV artifact.

## Plan-independent physical motion

The primary physical contact measure selects one anatomical support point from the paired endpoint heights and measures horizontal velocity only when the lowest support is within the stated tolerance at both endpoints. It has no velocity cutoff. This avoids treating a prescribed state as proof of contact and avoids apparent jumps from switching between support points within one edge. Reference values use the same geometry-based selection on the recorded motions.

| Height tolerance | Metric | GT reference | A1 | A2 | B1 | B2 |
|---|---|---:|---:|---:|---:|---:|
| 1 SD | Near-ground support speed (m/s) | 0.2350 | 0.2786 | 0.2764 | 0.2831 | 0.2839 |
| 1 SD | Near-ground high-frequency jitter RMS (m/s) | 0.1828 | 0.1440 | 0.1438 | 0.1454 | 0.1442 |
| 2 SD | Near-ground support speed (m/s) | 0.2522 | 0.3142 | 0.3145 | 0.3142 | 0.3159 |
| 2 SD | Near-ground high-frequency jitter RMS (m/s) | 0.1868 | 0.1578 | 0.1579 | 0.1571 | 0.1575 |
| 2 SD | Root travel (m) | 2.2867 | 1.8452 | 1.8486 | 1.8344 | 1.8425 |
| 2 SD | Root-relative joint speed (m/s) | 0.2607 | 0.2122 | 0.2123 | 0.2120 | 0.2126 |
| 2 SD | Airborne ankle/toe speed (m/s) | 1.2095 | 1.0467 | 1.0620 | 1.0646 | 1.0763 |
| 2 SD | Airborne clearance (m) | 0.1391 | 0.1142 | 0.1124 | 0.1159 | 0.1147 |

At 1 SD, the physics effect on no-velocity-threshold support speed is +0.454 cm/s under prior conditioning [ +0.145,+0.767], n=256, and +0.746 cm/s under posterior conditioning [+0.392,+1.138], n=256. Their interaction is +0.292 cm/s [+0.035,+0.620], n=256: physics is not more effective with posterior plans; the small difference points in the adverse direction. At 2 SD, the interaction is +0.148 cm/s [+0.043,+0.263], n=256, again small and adverse. Physics changes near-ground jitter little: the 2-SD interaction is +0.019 cm/s [−0.061,+0.089]. Root-travel changes are also small: B1−A1 −1.07 cm [−2.37,+0.14], n=256; B2−A2 −0.61 cm [−2.01,+0.75], n=256. The posterior schedule does not materially change A's plan-independent near-ground speed at either tolerance.

The generated panel has less high-frequency near-ground jitter than the recorded reference, while its geometry-selected near-ground speed is higher. This distinguishes the residual sliding signal from high-frequency noise. Root travel and root-relative articulation speed are lower than reference in all four conditions, so the generator has a pre-existing movement-amplitude gap; the four-way changes do not show that posterior conditioning or physics materially closes it.

## Conclusion and limits

On this fixed panel, posterior conditioning slightly lowers the prescribed-plan sticking speed, but the reduction does not carry over to the geometry-selected plan-independent contact measure. Physics training does not improve actual sticking under either plan source. The interaction is small, statistically positive for near-ground support speed at both height tolerances, and practically adverse; high-frequency jitter, root travel and airborne movement do not show a meaningful favorable interaction. The evidence supports conclusion 4: neither conditioning source yields satisfactory contact execution on this panel. It also supports conclusion 5 in part: comparing plan-relative speed alone overstates the posterior-plan benefit because intervals differ, and both schedules have frequent AIR labels while supports remain near ground.

The earlier 44.00 versus 22.19 cm/s result used an older implementation and different panel/checkpoint context; these update-2,000 figures are not a direct reproduction. One posterior sample and one generation stream per source do not establish seed-averaged effects. Posterior states may be wrong or poorly calibrated, so these results cannot distinguish posterior inference error from insufficiently responsive contact conditioning. Arrays and the posterior-plan realization remain on the server at `/disk2/janine/mardm_mature_human_rewrite_20261225_recovery_from_2000/contact_panels/`.

The complete per-motion rows, both tolerance levels, all four requested paired contrasts, the difference-in-differences and exact hashes are in [`prior_posterior_contact_step_2000.json`](prior_posterior_contact_step_2000.json) and [`prior_posterior_contact_step_2000.csv`](prior_posterior_contact_step_2000.csv). The minimal inference code is `infer_posterior_plans.py`, `evaluate_quality.py` (optional saved-state override) and `evaluate_contact_conditioning.py`. No videos were generated and no production or training code was modified for this diagnostic.
