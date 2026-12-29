# Prescribed contact execution: matched mature physics checkpoint pair

## Milestone 1 — identity and inference setup

This comparison uses the matched update-2,000 historical pair. The original directory names in the task brief had moved: the files are now `A_reconstruction/step_2000.pt` and `B_physics/step_2000.pt` under `/disk2/janine/mardm_historical_optimizer_recovery_2k/`. Their SHA-256 values match the existing `controlled_intervention_corrected/current_localized_2000.json` record exactly. Both checkpoint dictionaries report `total_it=2000` and contain raw `mardm` and EMA `ema_mardm` weights.

| Property | R — reconstruction only | P — reconstruction + physical likelihood |
|---|---|---|
| Checkpoint | `A_reconstruction/step_2000.pt` | `B_physics/step_2000.pt` |
| Checkpoint SHA-256 | `edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787` | `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1` |
| Update | 2,000 | 2,000 |
| Shared initialization SHA-256 | `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec` | same |
| Generator | text-conditioned MARDM-DDPM-XL | same |
| Contact conditioning | direct physical state/geometry input | same |
| Dual conditioning | no | no |
| Prediction target | x-start | same |
| Reconstruction objective | same direct x-start VLB/reconstruction path | same |
| `c_PIDM` | 0 | `0.0003890523122530724` |

The two on-disk training configs are otherwise identical; their only differences are `c_pidm` and the assigned device. Config hashes and asset provenance are in `checkpoint_manifest.json`.

P used the historical `physical_nll` implementation, with the clipped posterior variance for the sampled diffusion timestep and `variance_scale=sqrt(posterior_variance/c_PIDM)`. Its active components were grounded contact height, flat-contact pitch for flat sticking/sliding states, horizontal support velocity on STICK transitions, and minimum-landmark penetration. It did **not** train with AIR-height likelihood, non-flat contact pitch, vertical velocity, or SLIDE velocity terms. Contact-observation scales loaded from the matched posterior were contact-height SD `0.0202876180 m`, flat-pitch SD `0.0940244123 rad`, and STICK horizontal-speed SD `0.0326435044 m/s`. The posterior AIR-height SD is an inference-model scale and was not an active generator likelihood term in P.

The frozen AE hash is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`. The canonical HumanML3D `Mean.npy` and `Std.npy` hashes match the training configs exactly. Generation uses the historical model definition/checkpoint key contract from `controlled_contact_generation.py`; CPU compatibility checks loaded both raw and EMA states for R and P with no unexpected keys. The only missing model keys were the 302 `clip_model.*` weights, which the historical loader intentionally permits. `AE.decode` is treated as canonical-normalized RIC and is denormalized once before world-coordinate reconstruction.

The evaluator and plan source is the corrected prescribed-contact experiment at `0390662`, including its per-foot state masks, matched target/opposite clearance windows, destination-frame support region, and transition-edge handling. All 16 plan texts, state sequences, durations, groups, and eight seeds were validated against its committed manifest. The generation adapter passes each prescribed state tensor into the historical generator's `contact_condition` call and checks exact equality during replay. It resets Python, NumPy, PyTorch, and CUDA RNGs for every plan/seed, uses CFG 1, 18 MAR iterations, 50 DDPM steps, temperature 1, and temporal stride 4. It does not sample the contact prior or alter generated feet after sampling.

## Completed inference and evaluation

The user authorized stacked GPU use. Four inference workers ran one per A6000; all 512 outputs completed (128 each for R/raw, P/raw, R/EMA, P/EMA). CUDA inference was used. No existing GPU process was stopped. No training or optimizer updates were performed. Every output was checked for checkpoint hash, plan, seed, prescribed state tensor, normalizer hashes and decoded world-motion shape. Full arrays are retained on the server at `/disk2/janine/mardm_prescribed_contact_physics_comparison/`; the repository contains compressed per-frame measurements and compact summaries, not checkpoints or motion archives.

The evaluator defines clearance as the minimum of all three support landmarks, with vertical coordinate y and horizontal x/z. Speeds are in m/s in the CSVs (multiply by 100 for cm/s); lengths are in metres. Grounded uses the established 0.020287618 m tolerance. R/P intervals below use the existing paired bootstrap over the eight matched seeds, with plan/foot/window pairing retained; frames are not treated as independent replicates. This is a fixed plan panel and one matched training pair, not evidence across independent training seeds.

### Raw weights: primary results

| Prescribed per-foot state / metric | R | P | P−R (95% paired CI) |
|---|---:|---:|---:|
| STICK horizontal support speed, left | 23.46 cm/s | 21.83 | −1.63 [−2.61, −0.76] |
| STICK horizontal support speed, right | 27.05 | 25.20 | −1.85 [−4.36, +0.25] |
| STICK absolute vertical support speed, left | 7.62 | 7.22 | −0.40 [−0.79, −0.16] |
| STICK grounded fraction, left / right | 81.28% / 72.65% | 81.54% / 73.61% | +0.26 pp [−1.52,+2.50] / +0.96 pp [−0.59,+2.69] |
| Grounded STICK horizontal speed, left / right | 34.25 / 24.95 cm/s | 30.84 / 23.40 | −3.41 [−6.67,−0.66] / −1.55 [−3.84,+0.55] |
| STICK net episode displacement, left / right | 19.75 / 25.60 cm | 18.05 / 21.33 | −1.71 [−2.90,−0.36] / −4.27 [−12.28,+1.18] |
| SLIDE horizontal speed, left / right | 43.18 / 40.51 cm/s | 38.17 / 38.90 | −5.00 [−23.47,+9.72] / −1.61 [−4.51,+0.95] |
| SLIDE absolute vertical speed, left / right | 10.22 / 9.59 cm/s | 9.19 / 8.33 | −1.03 [−3.56,+1.30] / −1.26 [−2.21,−0.36] |
| SLIDE grounded fraction, left / right | 76.85% / 62.96% | 79.17% / 66.20% | +2.31 pp [−3.70,+9.26] / +3.24 pp [0,+7.87] |
| AIR minimum-support clearance, left / right | −0.512 / +0.090 cm | −0.669 / +0.037 | −0.157 [−0.420,+0.009] / −0.053 [−0.184,+0.061] |
| AIR airborne fraction, left / right | 14.08% / 14.35% | 11.96% / 12.39% | −2.12 pp [−5.25,−0.22] / −1.96 pp [−5.67,+0.45] |
| AIR absolute vertical speed, left / right | 18.35 / 19.04 cm/s | 17.59 / 18.13 | −0.76 [−1.57,−0.18] / −0.91 [−2.03,−0.12] |
| AIR penetration fraction, left / right | 73.35% / 69.75% | 75.29% / 69.96% | +1.94 pp [+0.25,+5.02] / +0.20 pp [−1.88,+2.25] |

State-specific apparent STICK speed is not mostly an airborne-mask artifact: prescribed STICK is grounded on about 81% of left and 73% of right frames, but when grounded its speed remains 34.2 and 24.9 cm/s in R (30.8 and 23.4 in P). In R, above-tolerance STICK speed is much higher (164 and 145 cm/s), so incorrect airborne execution is a distinct additional failure. P reduces the left grounded and above-tolerance speeds modestly; it does not make planted execution stationary. The existing evaluator does not define a binary STICK or SLIDE speed-success threshold, so this report does not invent one.

For prescribed AIR, the corrected matched-window lift analysis finds no fully successful all-frame lift in either model for early or late unilateral lift plans (0/8 seed pairs for each checkpoint/plan). Mean clearance and airborne fraction do not improve; left AIR penetration fraction increases. AIR onset/landing event metrics remain low and show no consistent P advantage (see `event_summary.csv` and paired event table). The withdrawn zero-percent right-foot result from the old evaluator is not used.

### Walking, contact recovery and motion preservation

Walking remains poorly phase matched. In raw walking plans, the R/P mean root speed is 61.64/59.13 cm/s and root travel 2.928/2.808 m; root-relative joint speed is 25.69/24.67 cm/s. For left prescribed STICK, horizontal support speed drops from 64.13 to 50.41 cm/s, but prescribed STICK grounding is 72.8% in R versus 79.7% in P and grounded-only speed is still 114.4 versus 48.4 cm/s. On the right, STICK speed is 63.35 versus 52.08 cm/s, while grounded-only speed is 67.3 versus 43.3 cm/s. The distinct STICK airborne/slipping components and event timing are saved per motion. AIR liftoff, landing, and wrong-foot behavior remain unreliable; overall walking motion is also somewhat slower, so the reductions cannot be described as purely selective contact correction.

| Raw posterior recovery (equal motion/foot aggregation) | R | P | Paired P−R, 95% CI |
|---|---:|---:|---:|
| P1 full seven-state accuracy, left | 38.16% | 39.40% | +1.24 pp [+0.31,+2.36] |
| P1 full seven-state accuracy, right | 33.80% | 35.26% | +1.46 pp [−0.30,+3.41] |
| P1 behavior (AIR/STICK/SLIDE), left / right | 55.10% / 48.00% | 57.00% / 49.69% | +1.90 [+0.99,+3.19] / +1.69 [+0.35,+3.36] pp |
| P2 behavior, left / right | 51.45% / 46.42% | 53.23% / 48.14% | +1.78 [+0.25,+3.54] / +1.72 [+0.69,+2.77] pp |
| P1 ground/air accuracy, left / right | 87.63% / 85.32% | 88.22% / 86.26% | +0.60 [+0.03,+1.25] / +0.94 [−0.02,+2.03] pp |

Posterior gains are small and do not establish physical execution. Full per-state confusion, precision/recall/F1, supported balanced accuracy, event timing and plan identification are in the result files. The seven-state metric is far above a majority-flat accuracy baseline because the prescribed sequences contain many flat frames, but balanced and per-class values remain low. Plan identification is mixed by family rather than uniformly improved.

Whole-motion raw root speed changes 20.40→19.28 cm/s (Δ −1.12, CI −2.73 to +0.11), travel 0.887→0.841 m (−0.046, −0.109 to +0.003), root-relative joint speed 19.52→18.81 cm/s (−0.72, −1.33 to −0.15), and joint range 25.59→24.91 cm (−0.68, −1.43 to +0.04). Overall penetration fraction increases 80.12→81.52% (+1.40 pp, +0.54 to +2.39). These support modest broad motion reduction alongside mixed physical changes, not a clean isolated contact benefit.

### Matched sequence counterfactuals

The sequence-response test reuses identical caption, seed and evaluation windows for the paired plans. For raw early lift inside the target window, intended-foot clearance response is 2.88 mm in R and 2.95 mm in P (P−R +0.07 mm, 95% CI −0.09 to +0.03); opposite-foot response has the opposite sign by construction of the contrast. Late lift is 4.31 versus 3.91 mm. These are small condition-dependent changes, not successful lift execution. Alternating-foot inside-window intended-minus-opposite clearance response is −29.3 mm in R and −23.1 mm in P (difference +6.2 mm, CI −2.6 to +21.6), where the sign indicates the observed response is opposite the desired clearance contrast. Slide inside-window support-speed response is 10.26 versus 9.44 cm/s, without a robust P improvement. Full inside/outside, root and opposite-foot contrasts appear in `response_localization_paired.csv`; movement direction, magnitude, timing and physical success are deliberately reported separately.

### EMA weights: secondary comparison

EMA confirms the broad result, with some point estimates differing from raw. For STICK, left/right horizontal support speed changes from 19.06/22.26 to 17.37/19.76 cm/s; grounded-only left/right speed is 18.84/17.72 to 16.92/16.81 cm/s. Grounded fraction rises by 1.37 pp left and 3.43 pp right. For SLIDE, left/right horizontal speed changes 24.42/25.53 to 23.67/25.10 cm/s; the left interval is broad, while right decreases modestly. AIR remains poor: airborne fraction is 9.48%/6.51% in R and 9.99%/6.64% in P; clearance does not show a consistent improvement and penetration changes are mixed. P1 full-seven accuracy rises by 1.76 pp left (44.67→46.43%, CI +0.64 to +2.85) and 4.01 pp right (35.79→39.79%, +2.41 to +5.70). EMA lift all-frame success is also 0/8 for each early/late unilateral plan. See `results/ema/` for complete paired intervals, event and counterfactual tables.

### Answers and limits

1. **STICK:** P modestly lowers horizontal speed; grounded fraction is nearly unchanged for raw weights and rises a little for EMA. Grounded slipping remains substantial, so this is not successful sticking.
2. **Grounded slipping versus airborne STICK:** The corrected split confirms both matter. P reduces grounded-only speed in most comparisons, but residual speed is far above a stationary regime and intervals often overlap zero. Raw left above-tolerance STICK speed also declines; right is uncertain.
3. **AIR:** No. P does not raise minimum support clearance or improve airborne fraction. Raw left AIR penetration worsens; lift execution is not successful.
4. **SLIDE:** Grounded fraction and vertical speed improve slightly in some feet, while horizontal motion often decreases or is uncertain. There is no consistent evidence of better sliding execution.
5. **Timing:** No consistent timing improvement. Event-level precision and recall are weak; small posterior/physical onset changes do not amount to reliable prescribed timing.
6–7. **Response and selectivity:** Both models respond measurably to altered plans, especially in the intended window, but responses are millimetric and selectivity is mixed. P does not robustly increase intended-foot response over R.
8. **Motion preservation:** P has small reductions in root and root-relative movement on the walking panel. This fixed comparison cannot call that desirable locomotion suppression or selective improvement; motion-family tables show it is not confined to STICK.
9. **Remaining failures:** AIR lift/clearance, high grounded STICK slip, inconsistent SLIDE speed, poor seven-state and event recovery, and imperfect localization persist.
10. **Attribution:** The matched R/P contrast supports small effects associated with the historical physical-likelihood training condition, including reduced STICK speeds and modest coarse recovery gains. AIR failure persists because this historical P did not include AIR-height likelihood. The recent four-arm models had different conditioning arms and lacked physical-likelihood training; cross-experiment differences cannot isolate that cause. P is not dual-conditioned and did not use the newer revised PDF likelihood family.

No absolute generated-motion ground truth exists for these manually prescribed plans, so no FID or ground-truth trajectory claim is made. The P checkpoint used the historical active likelihood set listed above; no inference-time physical guidance or foot correction was applied. Bootstrap intervals describe matched seeds for this fixed panel, not training-run uncertainty. The results support **a limited STICK/coarse-state effect but no broad prescribed-contact execution improvement**. No further training campaign is recommended or performed in this task.

## Artifacts

- `checkpoint_manifest.json`: checkpoint/config/asset hashes and identity.
- `results/raw/`, `results/ema/`: per-motion metrics, compressed per-frame measurements, confusion matrices, event timing, plan identification, paired bootstrap differences, walking decomposition and localized counterfactual response.
- Generated motions and exact per-plan/seed provenance remain on the server under `/disk2/janine/mardm_prescribed_contact_physics_comparison/`.
