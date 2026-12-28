# Controlled contact intervention audit

## Corrected historical global intervention

Offline reevaluation of the existing `controlled_contact_generation_32.npz` on the mature-human-rewrite checkpoint pair. No motions were regenerated. Exact before/after edge classes exclude mixed same-region transitions. Differences are intervened minus original horizontal support-point speed; per-source values aggregate both seeds before bootstrap (20,000 draws).

| Transition | Arm / weights | Sources | Unique edges (2-seed evaluations) | Original → intervened speed (m/s) | Difference (95% source-bootstrap CI) |
|---|---|---:|---:|---:|---:|
| SLIDE→STICK | A raw | 19 | 617 (1,234) | 0.834 → 0.862 | +0.028 [−0.122, +0.192] |
| SLIDE→STICK | A EMA | 19 | 617 (1,234) | 0.743 → 0.769 | +0.026 [−0.027, +0.106] |
| SLIDE→STICK | B raw | 19 | 617 (1,234) | 0.822 → 1.032 | +0.210 [−0.072, +0.544] |
| SLIDE→STICK | B EMA | 19 | 617 (1,234) | 0.738 → 0.737 | −0.001 [−0.015, +0.009] |
| STICK→SLIDE | A raw | 32 | 8,136 (16,272) | 0.410 → 0.623 | +0.213 [+0.152, +0.281] |
| STICK→SLIDE | A EMA | 32 | 8,136 (16,272) | 0.302 → 0.309 | +0.007 [+0.002, +0.012] |
| STICK→SLIDE | B raw | 32 | 8,136 (16,272) | 0.397 → 0.646 | +0.248 [+0.172, +0.330] |
| STICK→SLIDE | B EMA | 32 | 8,136 (16,272) | 0.297 → 0.303 | +0.007 [+0.004, +0.010] |

The corrected historical data show no resolved speed decrease for SLIDE→STICK; STICK→SLIDE increases support speed in both arms. The former evaluation had included mixed same-region transitions in its class masks.

## Current update-2,000 localized contact interventions


Generated matched original/localized motions with current reconstruction-only A and physics B checkpoints, raw and EMA, on GPU 0. The two existing generation seeds, captions, valid lengths, geometries, posterior plans and inference settings (CFG 1, 18 MAR iterations, temperature 1) were identical across each intervention pair. The sole conditioning change was one foot’s state within one selected episode; flat/forefoot/toe-tip region was preserved. No training was run.

Episode rule: one longest same-state persistent run per motion, minimum four frames; when a sliding run was available it was selected to retain both intervention directions, otherwise a sticking run was selected. The selected segment is centered and capped at 20 frames. This produced 19 STICK→SLIDE and 13 SLIDE→STICK sources, all used for each arm and weight set. Interior edges require both frames inside the segment; boundary edges are reported separately; outside excludes both interior and boundary edges. Prescribed masks are used without height filtering. Per-source measurements aggregate the two seeds before the source bootstrap (20,000 draws).

## Target foot, intervention interior

Cells show original→localized followed by paired change and 95% source-bootstrap CI. Speeds are m/s; support height and net horizontal support displacement are metres.

| Direction | Arm / weights | Sources / interior edges | Support speed | Ankle speed | Toe speed | Support height | Net support displacement |
|---|---|---:|---|---|---|---|---|
| STICK→SLIDE | A / raw | 19 / 352 | 0.453→0.491; Δ+0.038 [+0.013, +0.072] | 0.460→0.493; Δ+0.034 [+0.012, +0.061] | 0.476→0.517; Δ+0.041 [+0.015, +0.074] | 0.004→0.007; Δ+0.002 [+0.001, +0.004] | 0.369→0.396; Δ+0.027 [+0.006, +0.056] |
| STICK→SLIDE | A / ema | 19 / 352 | 0.394→0.416; Δ+0.023 [+0.005, +0.050] | 0.400→0.424; Δ+0.024 [+0.005, +0.050] | 0.412→0.436; Δ+0.024 [+0.006, +0.052] | 0.007→0.009; Δ+0.002 [+0.001, +0.005] | 0.322→0.339; Δ+0.017 [+0.001, +0.041] |
| STICK→SLIDE | B / raw | 19 / 352 | 0.433→0.474; Δ+0.041 [+0.016, +0.073] | 0.440→0.475; Δ+0.035 [+0.015, +0.061] | 0.455→0.498; Δ+0.043 [+0.018, +0.076] | 0.004→0.006; Δ+0.002 [+0.001, +0.003] | 0.351→0.377; Δ+0.026 [+0.006, +0.052] |
| STICK→SLIDE | B / ema | 19 / 352 | 0.373→0.393; Δ+0.020 [+0.004, +0.043] | 0.379→0.398; Δ+0.019 [+0.005, +0.037] | 0.391→0.412; Δ+0.021 [+0.005, +0.043] | 0.006→0.007; Δ+0.002 [+0.000, +0.003] | 0.304→0.319; Δ+0.015 [+0.001, +0.035] |
| SLIDE→STICK | A / raw | 13 / 64 | 1.041→0.953; Δ-0.089 [-0.217, -0.008] | 0.967→0.896; Δ-0.070 [-0.166, -0.007] | 1.063→0.969; Δ-0.095 [-0.232, -0.009] | 0.011→0.008; Δ-0.003 [-0.005, -0.001] | 0.186→0.172; Δ-0.014 [-0.033, -0.001] |
| SLIDE→STICK | A / ema | 13 / 64 | 1.001→0.931; Δ-0.069 [-0.278, +0.075] | 0.984→0.923; Δ-0.061 [-0.245, +0.066] | 1.089→1.028; Δ-0.061 [-0.260, +0.082] | 0.045→0.042; Δ-0.003 [-0.007, -0.000] | 0.168→0.158; Δ-0.011 [-0.042, +0.010] |
| SLIDE→STICK | B / raw | 13 / 64 | 1.063→0.977; Δ-0.086 [-0.223, -0.008] | 0.984→0.910; Δ-0.074 [-0.189, -0.006] | 1.085→0.996; Δ-0.089 [-0.228, -0.008] | 0.011→0.009; Δ-0.002 [-0.004, -0.001] | 0.189→0.175; Δ-0.014 [-0.035, -0.001] |
| SLIDE→STICK | B / ema | 13 / 64 | 0.877→0.898; Δ+0.020 [-0.011, +0.076] | 0.871→0.890; Δ+0.019 [-0.009, +0.070] | 0.965→0.987; Δ+0.023 [-0.011, +0.084] | 0.045→0.042; Δ-0.002 [-0.006, -0.000] | 0.150→0.153; Δ+0.002 [-0.002, +0.010] |

## Localization and root response

Cells show paired localized−original changes and 95% source-bootstrap CIs. The support-speed and root-speed units are m/s; root travel is metres.

| Direction | Arm / weights | Target outside support speed | Opposite foot interior support speed | Root interior speed | Root interior travel | Root outside speed | Root outside travel |
|---|---|---|---|---|---|---|---|
| STICK→SLIDE | A / raw | -0.001 [-0.006, +0.002] | -0.003 [-0.027, +0.025] | +0.012 [+0.001, +0.028] | +0.011 [+0.000, +0.026] | +0.001 [-0.001, +0.004] | +0.008 [-0.003, +0.021] |
| STICK→SLIDE | A / ema | +0.007 [-0.002, +0.020] | +0.001 [-0.003, +0.006] | +0.010 [+0.002, +0.021] | +0.009 [+0.002, +0.019] | +0.007 [-0.001, +0.020] | +0.018 [-0.006, +0.052] |
| STICK→SLIDE | B / raw | -0.001 [-0.004, +0.001] | -0.010 [-0.030, +0.006] | +0.008 [+0.000, +0.019] | +0.008 [+0.000, +0.018] | +0.001 [-0.000, +0.004] | +0.008 [-0.000, +0.020] |
| STICK→SLIDE | B / ema | +0.003 [-0.005, +0.014] | -0.006 [-0.015, +0.001] | +0.005 [+0.001, +0.010] | +0.004 [+0.001, +0.009] | +0.006 [-0.001, +0.017] | +0.012 [-0.006, +0.039] |
| SLIDE→STICK | A / raw | -0.001 [-0.003, -0.000] | +0.037 [+0.000, +0.100] | -0.022 [-0.057, -0.001] | -0.004 [-0.009, -0.000] | -0.002 [-0.003, -0.000] | -0.012 [-0.023, -0.002] |
| SLIDE→STICK | A / ema | +0.000 [-0.002, +0.004] | -0.002 [-0.014, +0.007] | -0.006 [-0.017, +0.001] | -0.001 [-0.003, +0.000] | -0.001 [-0.004, +0.000] | -0.013 [-0.038, +0.001] |
| SLIDE→STICK | B / raw | +0.001 [-0.003, +0.006] | +0.006 [-0.000, +0.016] | -0.002 [-0.013, +0.010] | -0.001 [-0.002, +0.001] | +0.000 [-0.002, +0.003] | -0.003 [-0.017, +0.014] |
| SLIDE→STICK | B / ema | -0.001 [-0.002, -0.000] | +0.002 [-0.003, +0.007] | -0.001 [-0.003, +0.000] | -0.000 [-0.001, -0.000] | -0.000 [-0.000, +0.000] | -0.001 [-0.004, +0.001] |

Boundary transition edges are separately represented by `target_boundary` and `root_boundary` rows in the summary CSV. These include only the single edge entering or leaving the selected interval; they are excluded from interior and outside measurements. The per-source CSV provides values and eligible-edge counts for every location and metric.

## Physics response relative to reconstruction-only

The following is the paired B−A difference in the intervention response (change in B minus change in A), bootstrapped by matched source. Positive means B’s response is larger in the indicated direction.

| Direction | Weights | Target interior support speed | Target outside support speed | Opposite interior support speed | Root interior speed |
|---|---|---|---|---|---|
| STICK→SLIDE | raw | +0.003 [-0.001, +0.009] | +0.000 [-0.003, +0.003] | -0.008 [-0.021, +0.000] | -0.004 [-0.011, +0.001] |
| STICK→SLIDE | ema | -0.002 [-0.009, +0.003] | -0.004 [-0.009, -0.000] | -0.007 [-0.014, -0.001] | -0.006 [-0.012, -0.001] |
| SLIDE→STICK | raw | +0.002 [-0.032, +0.039] | +0.002 [-0.001, +0.007] | -0.031 [-0.091, +0.000] | +0.021 [-0.001, +0.061] |
| SLIDE→STICK | ema | +0.090 [-0.003, +0.272] | -0.001 [-0.004, +0.000] | +0.004 [-0.001, +0.012] | +0.005 [-0.001, +0.015] |

## Findings

In the 19 STICK→SLIDE sources, target-foot interior support speed increased for all four arm/weight conditions (+0.021 to +0.041 m/s). The paired interval excludes zero for A EMA, B raw and B EMA; A raw is borderline and includes zero. Ankle/toe speeds and net support displacement move in the same direction. The change in root motion is small; most root-outside intervals include zero.

In the 13 SLIDE→STICK sources, target-foot interior support speed decreases for A raw, A EMA and B raw (−0.069 to −0.089 m/s); those intervals exclude zero except A EMA. B EMA instead increases by +0.021 m/s with an interval spanning zero. Ankle/toe speeds and net support displacement generally follow the support-speed response. Opposite-foot and target-outside changes are much smaller than the target-interior response, though several raw/EMA comparisons have nonzero intervals.

B does not show a consistent larger localized response than A. For STICK→SLIDE, B−A target-support response is +0.003 m/s raw [−0.002, +0.009] and −0.002 m/s EMA [−0.009, +0.003]. For SLIDE→STICK, it is +0.002 m/s raw [−0.032, +0.039] and +0.090 m/s EMA [−0.003, +0.272]. The EMA slide→stick estimate is imprecise; these panels do not establish a physics-training advantage in response magnitude or selectivity.

## Artifacts

Generated world-coordinate arrays are saved on the server at `/disk2/janine/mardm_historical_optimizer_recovery_2k/controlled_localized_2000_32.npz`. The prior uncapped episode run was preserved separately as `controlled_localized_2000_32_full_episode_v1.npz`.

`current_localized_2000.json` records checkpoint/panel/plan/normalizer hashes, the generated-array SHA-256, GPU device, inference configuration, episode metadata, source-bootstrap summaries and per-source values. Adjacent files contain the compact summary CSV, per-motion paired CSV, and B−A response-contrast CSV.
