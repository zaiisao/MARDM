# Historical dual-conditioning reevaluation

## Result

The four saved generation arms were reevaluated on CPU with the supplied corrected per-foot masks and world-space ankle/toe joints. All 48 matched sources and reference motions were read. The saved joints were used as-is; nothing was denormalized. The source panel uses 20 fps, root joint 0, foot joint assignment `[7, 10, 8, 11]` (left ankle/toe, right ankle/toe), and the same prescribed `[2,T]` state plans in all four arms.

| Plan | A horizontal | B horizontal | C horizontal | D horizontal | Reference | B−D, paired mean [95% bootstrap CI], n |
|---|---:|---:|---:|---:|---:|---:|
| STICK | 0.399 | 0.366 | 0.405 | 0.373 | 0.037 | −0.0067 [−0.0487, +0.0291], 46 |
| AIR | 0.853 | 1.183 | 0.802 | 1.030 | 2.009 | +0.1527 [+0.0738, +0.2369], 38 |
| SLIDE | 0.540 | 0.604 | 0.507 | 0.524 | 0.389 | +0.0800 [−0.0484, +0.2568], 34 |
| MIXED | 0.564 | 0.590 | 0.520 | 0.545 | 0.287 | +0.0450 [−0.0248, +0.1187], 40 |
| ALL | 0.519 | 0.593 | 0.515 | 0.563 | 0.505 | +0.0297 [−0.0051, +0.0636], 48 |

Speeds are m/s. Each source contributes its mean over that plan’s eligible foot-time edges and ankle/toe points; feet were not averaged before eligibility. The reported B−D interval resamples the matched source differences (20,000 draws, seed 3407). Positive win counts mean B exceeds the comparator. Full mean, median, n, win/loss/tie counts and paired intervals for horizontal, vertical, 3D, acceleration, root, non-foot and contrast metrics are in `results/bootstrap_summary.json`.

The principal B−D secondary values are: STICK absolute vertical +0.0081 m/s [−0.0032, +0.0243], 3D −0.0019 m/s [−0.0471, +0.0392]; AIR absolute vertical +0.0403 [+0.0186, +0.0629], 3D +0.1644 [+0.0848, +0.2483]. B−D STICK horizontal wins were 20 vs 26 losses; AIR wins were 29 vs 9 losses.

For AIR horizontal speed, mean absolute error to the reference is 0.866 m/s for B and 1.021 for D; B−D error is −0.155 [−0.237, −0.078] over 38 sources, with B closer on 30. AIR 3D error is 0.977 vs 1.157 m/s; B−D −0.179 [−0.256, −0.109], B closer on 30/38. Thus B's increased AIR speed is toward recorded motion for these speed endpoints, while still undershooting its average horizontal speed.

## AIR versus STICK

Within-source AIR minus STICK horizontal speed used sources containing both states (n=36 for each arm): A 0.367 m/s (median 0.195), B 0.751 (0.541), C 0.343 (0.240), D 0.593 (0.534), reference 1.972 (1.968). B−D separation was +0.158 m/s, median +0.112, 95% bootstrap CI [+0.080, +0.246], with 27 wins and 9 losses. B−A was +0.384 [+0.231, +0.546]; B−C was +0.408 [+0.279, +0.540]. B differentiates prescribed AIR and STICK more strongly, although all generated arms remain well below the reference separation because reference STICK movement is very small and AIR movement is much faster.

## Geometry and historical reproduction

The NPZ files contain `world`, `reference`, `states`, and `lengths` (plus plan variants), but no original `[2,6]` geometry. No matching geometry cache was available in the existing worktrees. Therefore the geometry-derived support-point speed, historical support-point reproduction, observed-grounding/clearance strata, and their eligibility coverage are unavailable. No invented geometry was used. Primary ankle/toe and all geometry-independent results are complete.

The earlier report’s support-point anchors were STICK A/B/C/D = 40.993/37.269/41.462/38.091 cm/s and AIR = 86.043/121.152/81.918/105.274 cm/s. Corrected ankle/toe horizontal means are STICK 39.885/36.643/40.522/37.317 cm/s and AIR 85.261/118.303/80.241/103.030 cm/s. They are close but not identical; this is not a reproduction of support-point metrics, which require the missing geometry. It does show the movement contrast in the saved arrays without height-based eligibility.

All 15 B, 24 A/D, and 12 C generation files present in the historical manifests matched their recorded byte sizes and SHA-256 hashes. Across arms, all 12 four-source batches had identical lengths and prescribed state arrays; source IDs match the 48-row historical panel. Reference motions were evaluated once from the shared recorded-reference arrays under the matched inferred plans. The generation files share the historical 20 fps and 22-joint convention; the evaluator uses the same fixed root and ankle/toe indices for every arm.

## Interpretation

1. **Prescribed sticking:** B has 0.0067 m/s lower horizontal ankle/toe speed than D, but the paired CI crosses zero. B is also numerically below A and C, with both intervals crossing zero. Evidence for reduced sticking movement is inconclusive, and sticking movement remains far above reference.
2. **Airborne movement:** B preserves and increases horizontal and 3D AIR movement relative to D; both paired CIs are positive. This moves toward reference behavior, but B remains below the reference AIR speed (1.183 vs 2.009 m/s horizontally).
3. **Differentiation:** B has a larger AIR-minus-STICK gap than D, A, and C, with all three paired intervals positive. This is an improvement in actual ankle/toe movement as well as the historical support-point result.
4. **Corrected evaluator:** The AIR increase and larger AIR/STICK separation survive. The sticking reduction does not have a conclusive corrected interval. Geometry-dependent historical and observed-grounding metrics could not be rerun.
5. **Global suppression:** There is no sign of global suppression. B−D ALL horizontal speed is +0.030 m/s (CI −0.005 to +0.064); 3D is +0.035 (CI +0.002 to +0.069). Root speed is effectively unchanged (−0.001, CI −0.045 to +0.037), and non-foot speed is effectively unchanged (+0.005, CI −0.034 to +0.043).
6. **Inconclusive changes:** STICK speed, pure SLIDE speed, STICK 3D speed, root travel, and non-foot movement are inconclusive. Slide B−D horizontal speed is +0.080 m/s but has a wide interval [−0.048, +0.257]. These are one fixed generation stream and one training seed.

These results describe only the historical paired-difference-supervised model that retained geometry attention. They do not establish transfer to the human-rewrite model.

## Files

- `evaluate.py`: minimal NumPy adapter and exact corrected primary calculations.
- `panel_manifest.json`: source panel copied from the historical source commit.
- `results/per_source.csv`: source/arm/plan metrics, including reference rows.
- `results/bootstrap_summary.json`: arm means/medians, counts, source-paired bootstrap intervals and directional wins.
