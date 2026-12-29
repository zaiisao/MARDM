# Externally prescribed contact execution audit

## Findings

The generator can use externally prescribed contact information; the deployment contact prior is not needed for this experiment. This is directly shown by above-chance recovery of many same-caption alternative plans from the generated motion, and by matched plan interventions changing generated motion. Execution is incomplete and strongly action-dependent. The strongest reproducible behavior is plan-sensitive walking/alternating movement and increased movement for many prescribed slide intervals. Lifting laterality and event timing remain unreliable; sticking feet still move appreciably; and contact-region identity is only partly expressed. Posterior agreement is a measurement, not independent ground truth.

No single architecture dominates. At update 2,000, B (direct + MAR conditioning) has the highest pooled AIR/STICK/SLIDE classification agreement and plan identification for SLIDE; D (dual + paired supervision) does best on LIFT identification and has several favorable left-lift / event results. A and D are similar on pooled physical behavior. C (direct + paired supervision without MAR-side conditioning) is a severe outlier: generated movement and contact-state measurements are abnormal, and the existing 256-motion quality panel is substantially worse. The evidence supports dual conditioning as useful in some tasks but does not establish a uniform benefit or a clean factorial effect on physical execution.

## Evaluator correction and recomputed lift results

Commit `38c11fe` fixes a confirmed indexing bug in `summarize_prescribed_contact.py`. `foot_measurements` in `models/foot_contact/geometry.py` returns `[foot, frame, support_point, xyz]`; the old `points[:,:,1,:].min(-1)` selected only the pad and minimized its X/Y/Z coordinates. The corrected expression `points[:,:,:,1].min(-1)` takes minimum Y over heel, pad, and toe-tip landmarks. The repository search found no other matching defect in this experiment. The analogous pattern search outside this experiment found no confirmed instance; unrelated code was not changed.

The saved-motion sanity check used a real update-2,000 motion. It verified the `[2,80,3,3]` tensor layout, agreement with minimum landmark Y to 0 m, zero clearance change under X/Z translation, a +0.1 m clearance change for +0.1 m vertical translation (error 1.4e-17 m), and exact left/right swapping. In the lift comparison, the same boolean frame mask (`target prescribed AIR AND opposite prescribed STICK`) indexes both feet. For slide comparisons, both feet use the same valid edge mask (persistent target SLIDE AND persistent opposite STICK). No height-based filtering enters either plan mask. Grounded means `abs(h) <= 0.020287618041038513 m` (20.2876 mm).

Before applying the corrected minimum-Y and matched-window calculation, the historical pad-height comparison with the old unmatched averaging was reproduced exactly: update 1,000 left 54/64 and right 52/64; update 2,000 A 15/16, 14/16; B 14/16, 13/16; C 11/16, 14/16; D 15/16, 14/16. This is only the requested intermediate sanity check, not the final result.

**What is invalidated:** the prior report’s zero-percent right-lift conclusion, its left/right lift success rates, its AIR grounded/penetration/clearance numbers, and every support-height or penetration aggregate derived from the faulty expression. In particular, the published update-2,000 AIR grounded fractions 25.0%, 28.9%, 12.5%, 27.4% (A–D) are corrected to 69.8%, 69.8%, 26.4%, 67.8%; corrected AIR-above-tolerance fractions are 13.1%, 12.6%, 72.2%, 15.6%. The posterior classifications, posterior event timing, candidate-plan identification, STICK/SLIDE/AIR speed values, root speed/travel, and existing FID/semantic quality are unaffected. Recalculated posterior/event/plan rows match the previous compact artifacts exactly; unaffected speed fields match with maximum absolute difference 0. The changed paired summaries are due only to height-dependent fields and the deliberately corrected temporal pairing; the unilateral SLIDE-versus-opposite-STICK speed contrast now uses common persistent-state edges, so its per-pair fractions can change even though the underlying per-motion horizontal speeds are identical. Original artifacts remain available in Git history at `49044f6`.

### Per-condition lift execution (corrected)

Each row uses eight matched seeds. `target` and `opposite` clearances are mean/median minimum-Y over exactly the prescribed target-AIR/opposite-STICK frames. `delta` is target minus opposite. Percent columns are: positive delta, delta >2 cm, delta >5 cm, target above the grounding tolerance, opposite grounded, and both framewise conditions simultaneously. The 2 cm and 5 cm thresholds are descriptive only. Bootstrap intervals for the continuous and frame-fraction means are in `results/lift_execution.csv.gz`; seed, not frame, is the resampling unit.

| Update | Arm | Window | Side | n | Target mean / median cm | Opposite mean / median cm | Δ mean / median cm | Δ>0 / >2 / >5 cm % | Target above tol % | Opposite grounded % | Both % |
|---:|:---:|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000 | A | early | left | 8 | -0.71 / -0.37 | -1.52 / -1.56 | 0.80 / 0.76 | 75.0 / 25.0 / 0.0 | 1.9 | 55.6 | 1.9 |
| 1000 | A | early | right | 8 | -0.95 / -1.10 | -1.33 / -1.27 | 0.37 / 0.22 | 62.5 / 25.0 / 0.0 | 3.8 | 67.5 | 3.8 |
| 1000 | A | late | left | 8 | 1.99 / -0.17 | -1.64 / -1.30 | 3.64 / 1.80 | 87.5 / 50.0 / 12.5 | 13.8 | 59.4 | 13.1 |
| 1000 | A | late | right | 8 | -0.68 / -0.37 | -1.59 / -1.48 | 0.91 / 1.11 | 62.5 / 25.0 / 0.0 | 7.5 | 60.6 | 3.1 |
| 2000 | A | early | left | 8 | -0.41 / -0.08 | -1.60 / -1.60 | 1.19 / 1.43 | 87.5 / 25.0 / 0.0 | 3.8 | 56.2 | 3.1 |
| 2000 | A | early | right | 8 | -0.91 / -1.21 | -1.29 / -1.34 | 0.38 / -0.02 | 50.0 / 12.5 / 0.0 | 6.9 | 66.3 | 3.1 |
| 2000 | A | late | left | 8 | 2.67 / 0.03 | -1.70 / -1.18 | 4.37 / 1.96 | 100.0 / 50.0 / 12.5 | 13.8 | 56.9 | 12.5 |
| 2000 | A | late | right | 8 | 1.13 / -0.63 | -1.19 / -0.89 | 2.32 / 0.41 | 62.5 / 25.0 / 12.5 | 14.4 | 76.2 | 10.6 |
| 1000 | B | early | left | 8 | -0.84 / -0.50 | -1.48 / -1.51 | 0.64 / 0.76 | 75.0 / 0.0 / 0.0 | 2.5 | 61.9 | 2.5 |
| 1000 | B | early | right | 8 | -0.92 / -0.98 | -1.36 / -1.23 | 0.43 / 0.31 | 62.5 / 12.5 / 0.0 | 3.1 | 67.5 | 3.1 |
| 1000 | B | late | left | 8 | 2.05 / -0.30 | -1.62 / -1.18 | 3.67 / 1.61 | 100.0 / 37.5 / 12.5 | 13.8 | 61.9 | 13.1 |
| 1000 | B | late | right | 8 | -0.77 / -0.64 | -1.56 / -1.52 | 0.79 / 0.52 | 50.0 / 25.0 / 0.0 | 6.2 | 65.0 | 0.6 |
| 2000 | B | early | left | 8 | -0.48 / -0.28 | -1.74 / -1.95 | 1.26 / 1.68 | 75.0 / 37.5 / 0.0 | 1.9 | 49.4 | 1.9 |
| 2000 | B | early | right | 8 | -0.85 / -0.70 | -1.38 / -1.33 | 0.53 / 0.13 | 50.0 / 12.5 / 0.0 | 3.1 | 61.3 | 3.1 |
| 2000 | B | late | left | 8 | 2.38 / -0.13 | -1.89 / -1.76 | 4.27 / 2.05 | 100.0 / 50.0 / 12.5 | 15.0 | 52.5 | 13.8 |
| 2000 | B | late | right | 8 | -0.14 / 0.12 | -1.32 / -1.13 | 1.17 / 0.75 | 62.5 / 37.5 / 0.0 | 20.6 | 75.0 | 15.6 |
| 1000 | C | early | left | 8 | 16.18 / 11.18 | 3.25 / 1.10 | 12.93 / 8.18 | 87.5 / 87.5 / 62.5 | 64.4 | 50.0 | 28.1 |
| 1000 | C | early | right | 8 | 7.54 / 2.62 | 4.40 / 1.09 | 3.14 / 0.73 | 50.0 / 37.5 / 12.5 | 55.6 | 48.1 | 23.1 |
| 1000 | C | late | left | 8 | 15.69 / 3.31 | 7.26 / 0.38 | 8.43 / 2.78 | 87.5 / 62.5 / 25.0 | 63.1 | 46.9 | 28.7 |
| 1000 | C | late | right | 8 | 7.21 / 2.05 | 4.78 / 0.35 | 2.43 / 0.99 | 75.0 / 37.5 / 25.0 | 44.4 | 51.9 | 15.0 |
| 2000 | C | early | left | 8 | 15.99 / 14.35 | 2.45 / 1.47 | 13.53 / 10.96 | 87.5 / 87.5 / 50.0 | 70.6 | 53.8 | 33.8 |
| 2000 | C | early | right | 8 | 9.37 / 4.43 | 6.43 / 0.82 | 2.94 / 2.54 | 62.5 / 50.0 / 25.0 | 61.3 | 55.6 | 28.7 |
| 2000 | C | late | left | 8 | 12.19 / 3.55 | 7.33 / 1.19 | 4.86 / 2.17 | 87.5 / 62.5 / 25.0 | 65.0 | 46.2 | 30.0 |
| 2000 | C | late | right | 8 | 8.53 / 2.75 | 4.49 / 0.33 | 4.04 / 2.46 | 87.5 / 50.0 / 37.5 | 46.9 | 61.3 | 20.0 |
| 1000 | D | early | left | 8 | -0.33 / -0.08 | -1.10 / -1.04 | 0.76 / 0.58 | 75.0 / 12.5 / 0.0 | 5.0 | 71.9 | 3.8 |
| 1000 | D | early | right | 8 | -0.45 / -0.34 | -0.89 / -0.95 | 0.44 / 0.81 | 62.5 / 12.5 / 0.0 | 5.6 | 77.5 | 5.6 |
| 1000 | D | late | left | 8 | 2.32 / 0.35 | -1.31 / -1.22 | 3.63 / 2.18 | 87.5 / 50.0 / 12.5 | 15.0 | 67.5 | 12.5 |
| 1000 | D | late | right | 8 | -0.46 / -0.06 | -1.05 / -0.88 | 0.59 / 0.61 | 62.5 / 12.5 / 0.0 | 5.0 | 76.2 | 1.2 |
| 2000 | D | early | left | 8 | 1.77 / 0.20 | -1.56 / -1.43 | 3.34 / 1.39 | 75.0 / 37.5 / 12.5 | 20.0 | 68.8 | 16.2 |
| 2000 | D | early | right | 8 | -0.65 / -0.65 | -0.95 / -0.88 | 0.30 / 0.04 | 50.0 / 12.5 / 0.0 | 2.5 | 69.4 | 0.0 |
| 2000 | D | late | left | 8 | 3.76 / 0.65 | -1.68 / -1.21 | 5.44 / 2.73 | 87.5 / 62.5 / 12.5 | 16.9 | 62.5 | 14.4 |
| 2000 | D | late | right | 8 | -0.46 / -0.71 | -1.09 / -0.96 | 0.63 / 0.00 | 50.0 / 25.0 / 0.0 | 11.2 | 76.9 | 10.0 |

For update zero, all four arms have identical matched execution values because their conditioning projections are zero. Early-plan target/opposite mean clearances are -0.62/-0.95 cm for the left-plan target and -0.95/-0.62 cm for the right-plan target; late values are -0.76/-1.08 cm and -1.08/-0.76 cm. These are small baseline asymmetries, not plan effects. The same-foot causal effects are exactly 0.00 cm for every seed/timing pair. Full update-zero mean/median and fractions are in `results/lift_execution.csv.gz`; the matched causal null is the useful control.

### Same-window causal plan response

The left-foot effect is left clearance under the left-lift plan minus left clearance under the right-lift plan; the right-foot effect is right clearance under the right-lift plan minus right clearance under the left-lift plan. Each uses the same prescribed AIR frames (20 frames for early and 20 for late) within its pair, same caption, seed, checkpoint, and RNG replay. Values are mean centimetres with source/seed bootstrap 95% intervals in parentheses; the last column is the fraction of matched seeds for which both signed effects are positive.

| Update | Arm | Timing | Left effect cm (95% CI) | Right effect cm (95% CI) | Both effects positive |
|---:|:---:|:---:|---:|---:|---:|
| 1000 | A | early | 0.61 (0.22, 0.88) | 0.56 (0.23, 0.94) | 75.0% |
| 1000 | A | late | 3.59 (0.59, 9.10) | 0.96 (0.42, 1.55) | 87.5% |
| 2000 | A | early | 0.87 (0.36, 1.25) | 0.70 (0.26, 1.27) | 75.0% |
| 2000 | A | late | 3.86 (0.50, 10.23) | 2.83 (0.56, 7.01) | 100.0% |
| 1000 | B | early | 0.52 (0.20, 0.76) | 0.55 (0.27, 0.85) | 75.0% |
| 1000 | B | late | 3.61 (0.58, 9.12) | 0.86 (0.37, 1.40) | 87.5% |
| 2000 | B | early | 0.90 (0.31, 1.40) | 0.89 (0.41, 1.45) | 75.0% |
| 2000 | B | late | 3.70 (0.28, 9.85) | 1.75 (0.78, 2.86) | 87.5% |
| 1000 | C | early | 11.78 (3.63, 22.02) | 4.29 (0.69, 9.98) | 75.0% |
| 1000 | C | late | 10.91 (2.21, 22.71) | -0.04 (-9.84, 7.04) | 87.5% |
| 2000 | C | early | 9.56 (2.51, 19.22) | 6.92 (2.16, 15.22) | 100.0% |
| 2000 | C | late | 7.70 (2.35, 14.68) | 1.20 (-6.92, 7.65) | 87.5% |
| 1000 | D | early | 0.56 (0.02, 1.12) | 0.65 (0.26, 1.09) | 62.5% |
| 1000 | D | late | 3.36 (0.64, 8.28) | 0.85 (0.53, 1.22) | 100.0% |
| 2000 | D | early | 2.72 (0.28, 6.91) | 0.92 (0.34, 1.57) | 75.0% |
| 2000 | D | late | 4.85 (0.65, 12.56) | 1.22 (0.53, 2.18) | 87.5% |

These paired effects demonstrate that the prescribed side changes both feet’s vertical trajectories in the intended direction in most seed pairs. They do **not** show sufficient lift height: for all A/B/D conditions at updates 1,000 and 2,000, the target is above tolerance in only about 2–21% of prescribed AIR frames, and no matched seed pair has both left- and right-lift generations satisfy the strict all-AIR-frames target-above-tolerance plus opposite-grounded criterion. C often produces much larger relative/absolute height, but its severe motion-quality deterioration and non-grounded support make that unsuitable evidence of better control. Strict bilateral pair results are in `results/lift_bilateral_success.csv.gz`.

### Corrected geometric aggregates and architecture comparison

At update 2,000, corrected prescribed AIR rows have mean minimum-Y clearance of 0.0073 m (A), 0.0065 m (B), 0.1610 m (C), and 0.0221 m (D). The fraction within the ±20.2876 mm grounding band is 69.8%, 69.8%, 26.4%, and 67.8%; the fraction above the positive tolerance is only 13.1%, 12.6%, 72.2%, and 15.6%. AIR penetration fraction (minimum Y < 0) is 58.8%, 60.4%, 14.3%, and 57.3%. A foot can be both below zero and still inside the tolerance band, so these are distinct quantities. Global minimum-support mean height is -1.02 cm, -1.14 cm, +7.42 cm, and -0.72 cm; global penetration fractions are 85.3%, 86.7%, 39.0%, and 84.8%. The former AIR grounded values in the initial report are withdrawn.

The apparent right-foot failure does **not** survive as a zero-response result. Under the corrected matched window, early right target-minus-opposite advantage is positive in 50% of A/B/D seeds and 62.5% of C; late right advantage is positive in 62.5% of A/B/C and 50% of D. Early left values are 75–87.5%, late left 87.5–100%. Thus a left/right asymmetry remains, especially for early lifts, but it is much smaller than the previous “all right lifts fail” claim. Relative advantage should not be confused with successful clearance: absolute above-tolerance frame fractions remain low for A/B/D.

On paired architecture contrasts at update 2,000, the 95% intervals for B−A relative-clearance changes all include zero across the four early/late-by-side cells. D−B and D−A are mixed across cells, not a consistent dual-conditioning win. Some D−C contrasts are negative because C has unusual high clearances amid poor quality. These 8-seed intervals are broad; they do not establish equivalence. The exact paired differences and bootstrap intervals for B−A, D−C, C−A, D−B, and D−A at updates 1,000 and 2,000 are in `results/lift_architecture_differences.csv.gz`.

### Primary update-2,000 measurements

Pooled frame confusion matrices (both feet, all 16 plans and eight seeds; proportions are frame-weighted; unsupported full-state classes are not silently treated as correct):

| Arm | P1 full-7 accuracy | P1 AIR/STICK/SLIDE accuracy | P2 AIR/STICK/SLIDE accuracy | P1 binary-ground accuracy |
|---|---:|---:|---:|---:|
| A | 48.6% | 64.3% | 60.7% | 90.9% |
| B | 49.8% | 66.7% | 62.8% | 91.1% |
| C | 13.3% | 15.7% | 17.2% | 65.9% |
| D | 48.5% | 64.5% | 60.7% | 90.4% |

P1 is the trained text/geometry prior plus motion observation factors. P2 uses uniform initial and transition potentials and the same observation factors. P1-to-P2 differences are small relative to the cross-arm/action pattern, so these results are not explained solely by the learned text prior. Neither readout is ground truth. The seven-state confusion is notably weaker than binary grounding; full-7 accuracy also cannot be used to claim region-specific execution. States 4 and 6 (forefoot-slide, toe-tip-slide) are absent from the deliberately limited panel.

Length-normalized candidate-plan identification uses summed marginal log probabilities, not exact joint path likelihood. Chance is 25% LIFT, 50% ALTERNATE, 33.3% SLIDE, and 50% TOE/WALK. P1 top-1 at update 2,000:

| Arm | LIFT | ALTERNATE | SLIDE | TOE | WALK |
|---|---:|---:|---:|---:|---:|
| A | 46.9% | 56.3% | 54.2% | 50.0% | 87.5% |
| B | 43.8% | 56.3% | 66.7% | 56.3% | 87.5% |
| C | 43.8% | 81.3% | 29.2% | 56.3% | 75.0% |
| D | 56.3% | 75.0% | 58.3% | 50.0% | 87.5% |

P2 scores give broadly similar rankings (full values in `results/plan_identification_summary.csv`). Walk is most identifiable; toe alternatives are near chance. High plan identification is not equivalent to physical compliance, and related plans can share large parts of their sequence.

Independent prescribed-state physical measures at update 2,000 (means over the panel, prescribed masks, no generated-height filtering; support speeds m/s):

| Arm | STICK support speed | SLIDE support speed | AIR ankle horizontal speed | root horizontal speed | root travel |
|---|---:|---:|---:|---:|---:|
| A | 0.157 | 0.337 | 0.611 | 0.161 | 0.704 m |
| B | 0.147 | 0.290 | 0.580 | 0.155 | 0.679 m |
| C | 0.542 | 0.849 | 0.899 | 0.325 | 1.365 m |
| D | 0.151 | 0.271 | 0.515 | 0.145 | 0.629 m |

A/B/D have substantial residual movement during prescribed sticking. Sliding support speeds exceed sticking speeds, but are not by themselves proof of successful slide execution. Grounded coverage for prescribed STICK is 87.8%, 88.8%, 47.0%, and 88.5% for A–D; for SLIDE it is 73.8%, 77.5%, 34.6%, and 74.0%. Corrected AIR grounded fractions are reported in the evaluator-correction section above; the prior AIR fractions are invalid. Minimum support height, penetration, and above-tolerance clearance are now distinct outputs. Grounding uses the exact ±20.2876 mm tolerance and no AIR state is height-filtered from the primary prescribed mask.

### Matched causal comparisons and timing

Paired same-caption / same-seed lift results are corrected above: positive target-minus-opposite clearance occurs for both sides, but early right responses are less frequent than left responses. Causal within-foot comparisons show that changing the prescribed side changes the corresponding foot height in most seeds. Nonetheless absolute target clearance and strict bilateral physical execution remain poor. For the temporally matched persistent SLIDE-versus-opposite-STICK edges (27 valid edges per full slide interval), target support speed exceeds the opposite support in left/right cases at rates A 75%/100%, B 87.5%/100%, C 87.5%/50%, and D 75%/62.5%. These differences are now interval-matched; C’s unusually high movement and poor broad quality still make its speed contrast unreliable as successful contact execution. These are seed-level frequencies, not independent frame counts.

Timing is not robust. For the left slide early-versus-delayed comparison (requested +16 frames), the event matcher found comparable events in only 37.5% of A, 25% of B, 0% of C and 50% of D seeds at update 2,000. Conditional timing gains were A .75, B .94, D .94; C is unavailable. The unconditional correct-direction fractions equal the match rates. Lift event matching was 0 for the corresponding update-2,000 comparisons, so no lift timing-gain estimate is warranted. Event F1 and unmatched/missing/extra counts are in `results/events.csv.gz`; do not read conditional timing error without the low match rate.

Root/relative-foot decomposition uses the same world-space support points and subtracts world root translation before differences, retaining heading effects. Matched summaries in `results/counterfactual_summary.csv.gz` retain root and relative support components separately. They show that responses cannot be summarized as left/right label changes alone: common root translation contributes to both feet, while some intended-side differences are relative-limb changes. No aggregate evidence supports a single root-only or limb-only explanation. Use signed component rows rather than subtracting speed magnitudes.

### Training update and architecture comparison

The 1k-to-2k comparison is mixed, not a monotone rise in execution. B improves pooled behavior-three accuracy slightly and its SLIDE plan-identification score rises, while lift event timing remains mostly unmatched. D improves some left-lift and alternate identification measures, but its slide timing match rate changes and physical measures do not uniformly improve. A changes little on several measures. C remains the clear failure at both checkpoints. The paired update/arm CSV provides the exact per-family comparisons and source/seed resampling; a small number of action families and a single training seed limit inference. Nonsignificance is not evidence of equivalence.

The existing 256-motion update-2,000 quality panel (same raw checkpoints and inference family; not recomputed on this small hand-authored panel) is:

| Arm | FID ↓ | R-Prec @1 ↑ | Matching ↓ | CLIP ↑ | Diversity |
|---|---:|---:|---:|---:|---:|
| A | 2.044 | .293 | 4.371 | .5035 | 9.899 |
| B | 2.714 | .285 | 4.501 | .4936 | 9.948 |
| C | 28.525 | .156 | 7.016 | .2589 | 6.000 |
| D | 3.791 | .309 | 4.758 | .4911 | 9.657 |

B/D do not show a clear quality win over A; C's prescribed-plan measurements are confounded by severe broad quality/motion deterioration. Full values and original JSON locations are in `results/quality_panel_2000.csv`.

## Answers to the research questions

1. **Can explicit plans affect output without the deployment prior? Demonstrated, yes, for trained arms.** Matched plans produce differentiable motion changes and plan identification exceeds chance in several families. The update-zero control is exactly invariant across same-caption alternatives (max native/world difference 0 across 256 paired comparisons), confirming that learned conditioning is required.
2. **Can the posterior recover the supplied plan? Partly.** Binary grounding is high but partly reflects long grounded intervals; AIR/STICK/SLIDE is moderate; full region-and-behavior agreement is weak. P2 retains most of the same pattern. Posterior limitations and geometric approximation prevent treating this as truth.
3. **Left/right and timing? Incomplete.** The previous zero-percent right-lift measurement is invalid. Corrected matched height advantages and causal side effects occur for both feet, with a residual early-lift asymmetry and low absolute clearance. Posterior event timing remains unreliable. Sliding shows a detectable speed contrast, not reliable timing or guaranteed ground contact.
4. **STICK versus SLIDE? Supported but incomplete.** Mean slide speed exceeds stick speed for A/B/D and most matched slide target-versus-opposite cases, with about three-quarters grounded coverage. This panel supports some behavior distinction, not exact selected-point compliance.
5. **Support regions? Supported but incomplete.** The forefoot/toe plans alter heel-versus-tip heights and pitch in the intended broad direction in many examples, but seven-state accuracy is low and 22-joint reconstructed geometry limits region certainty.
6. **Does the uninstructed foot remain unchanged? Not reliably.** Root motion is shared, and relative contralateral movement also occurs. Matched component data show both pathways; attribution varies by plan and source.
7. **Which architecture wins? No universal winner.** B leads pooled behavior classification and slide identification; D leads LIFT and ALTERNATE plan identification. A is competitive and has the best FID. C is unacceptable on the measured panel and broad quality metrics. The evidence does not establish statistically reliable factorial superiority.
8. **Does ability to execute establish a generator-side limitation independently of the prior? Demonstrated in a bounded sense.** A/B/D still miss physical execution with the plan supplied directly, so the learned deployment prior cannot be the only limitation. The plans are kinematic and may not uniquely determine a feasible body motion; posterior errors and action coverage remain caveats.

## Protocol and provenance

- Base implementation: `research/four-arm-contact-conditioning` at `0494beb2185f06d999066d606204e50544fbdd72`; audit branch is separate. All A–D checkpoints are raw; paths and hashes, initialization, AE, posterior and normalization hashes are recorded in `checkpoint_manifest.json`.
- Native 67D motion, frozen native AE, canonical normalization, fixed mean SMPL geometry; lengths exactly 80 or 96 frames; 20 Hz; CFG 1, 18 MAR iterations, native stochastic 50-step DDPM, temperature 1. No length estimator, prior sampling, physical correction or postprocessing.
- 16 supplied schedules × 8 seeds × 4 arms × 2 trained checkpoints = 1,024 primary generations, plus 512 update-zero controls. Seeds: 2026122901–2026122908. Corresponding one-example calls reset the full RNG before generation. The matched update-zero arrays were exactly identical for same-caption/length plan alternatives.
- Prescribed schedules go directly to every enabled conditioning path. After generation, P1 and P2 use exact node/edge marginal routines; the plan is never input to posterior inference. Marginals were recalculated in float64 score arithmetic. Max node/edge normalization deviations after correction: P1 nodes 1.79e-7, P2 nodes 1.79e-7, P1 edges 2.38e-7, P2 edges 2.38e-7.
- Decoder output is denormalized exactly once before `recover_from_ric`. The corrected support height is the minimum Y of three support landmarks. Prescribed masks remain fixed and height-independent; grounding is reported separately using the 0.020287618041038513 m tolerance.
- Full per-motion world/native arrays remain on the server at `/disk2/janine/mardm_prescribed_contact_execution/step_{0,1000,2000}/...`; full synchronized GIFs are on server at `/disk2/janine/mardm_prescribed_contact_execution/visuals_step2000/` and are not committed. Eight frame previews are included below/in `results/visuals/`.

Reproduce validation and the panel summary with `PYTHONPATH=.` and the MARDM environment:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/run_prescribed_contact.py validate
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/summarize_prescribed_contact.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/counterfactual_summary.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/prescribed-contact-execution/render_examples.py
```

Compact CSVs are gzip-compressed in this branch. The generation source can regenerate saved panels, but should only be run against the recorded checkpoint manifest and fixed seeds; it refuses CPU generation.

## Scope and decision

The audit isolates contact-prior bypass from generator execution. It establishes that the generator can receive and sometimes express prescribed contact plans, but it does not establish physically correct full-body dynamics, arbitrary-contact coverage, or statistical superiority of one conditioning architecture. There is no unique ground-truth trajectory for these plans. The largest remaining issues are insufficient absolute lift clearance, early-lift asymmetry, unreliable posterior event timing, residual sticking drift, and poor support-region/event precision. The prior zero-right-foot claim is withdrawn. The existing results justify keeping dual conditioning as a candidate, not declaring it the winner. Further work should target the specific lift/timing and physical-support failures under matched plans while retaining broad quality checks; no training was launched in this audit.

## Representative synchronized previews

Each preview shows all four raw update-2,000 arms with the same plan family and seed, fixed world-axis camera, ground plane, and desired state ribbon. Ankle is a circle and toe a triangle; colors indicate prescribed AIR/STICK/SLIDE.

![Left versus right lift](results/visuals/lift_left_vs_right_frame24.jpg)

![Early versus late lift](results/visuals/lift_early_vs_late_frame24.jpg)

![Left versus right slide](results/visuals/slide_left_vs_right_frame32.jpg)

![Alternating support](results/visuals/alternate_side_frame24.jpg)

![Toe support](results/visuals/toe_left_vs_right_frame32.jpg)

![Bilateral forefoot support](results/visuals/bilateral_forefoot_frame32.jpg)

![Jump](results/visuals/jump_frame36.jpg)

![Opposite first walking side](results/visuals/walk_first_side_frame18.jpg)
