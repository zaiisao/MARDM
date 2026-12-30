# Dual contact and oracle foot-velocity conditioning

## Result

The ten-update screen does not establish that routing contact or oracle velocity through MAR improves selective velocity correction. In the fixed held-out subset, the correctly aligned dual input changed AIR/SLIDE absolute amplitude error by **−0.029 cm/s** in B versus its zero-input condition (10 source motions; source bootstrap 95% CI **[−0.098, +0.017]**). The same input was **+0.014 cm/s** worse in C (CI **[−0.014, +0.047]**). B's correct input was **−0.038 cm/s** better than its shuffled input (CI **[−0.116, +0.019]**), a small and inconclusive difference. The direct-only matched experiment had a similarly negligible correct-versus-zero response on its larger validation panel.

The MLP-only velocity intervention in B improved error by **−0.040 cm/s** versus zero (CI **[−0.098, −0.004]**), while the MAR-only intervention worsened error by **+0.011 cm/s** (CI **[−0.001, +0.028]**). Supplying both improved by less than the MLP alone (**−0.029 cm/s** vs zero). Arm C did not show a correct-input advantage. These changes are tiny relative to the held-out subset's absolute error (about **10.2–10.3 cm/s**) and do not demonstrate a selective policy.

Update-2000 fixed categories show why the aggregate result is not a successful correction. In B, correct dual input changed predicted speed by **−0.087 cm/s** on previously overpredicted blocks, but also by **−0.036 cm/s** on underpredicted blocks. Only 3/10 source-level underpredicted groups accelerated; 7/10 slowed. The effect slightly decelerated fast blocks while also tending to slow already slow blocks.

## Matched training

- All arms started from the raw and EMA state of `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`, recorded at `(total_it=2000, epoch=6, offset=5440)`.
- A, B and C completed exactly ten updates each, global 2001–2010. A supplied zero velocity, B the aligned recorded support velocity, and C the existing frame-wise shuffle. Each arm retained dual contact conditioning and the unchanged reconstruction + physical likelihood + native C2 objective (`c_PIDM=0.0003890523122530724`, nominal C2 precision 1×).
- The original direct velocity projection has 28,672 parameters; the shared MAR contact/velocity adapter has 5,688,768. The saved update-2010 checkpoints include raw and EMA states and are on the research server, not in Git. Their hashes and logs are in `results/training_summary.json`.
- Preflight verified exact zero-residual prediction/objective parity against update 2000. Per-update examples, timesteps, states, geometry, and RNG digests match across arms. At update 2010 the total preclip norms were about 34,000–34,300, so global clipping applied a multiplier near `2.9e-5` once. The MAR and MLP velocity pathways received finite gradients; the direct velocity projection stayed exactly zero in A and became nonzero in B/C.
- GPU used: NVIDIA RTX A6000. No optimizer step was run during evaluation; no checkpoint was modified after the ten-update runs.

## Contact and velocity interventions

The compact secondary evaluation used 16 fixed validation examples from the existing seed-7319 draw. Ten had eligible persistent AIR/SLIDE blocks, yielding 212 overpredicted, 320 underpredicted, and 52 near-stationary blocks in the C2 evaluator's fixed update-2000 classification. Every paired interval and bootstrap resample is clustered by source motion. This is a small, single-training-seed diagnostic, not a generalization estimate.

| Arm | Condition | Mean absolute amplitude error (cm/s) | Paired difference vs zero (cm/s, 95% CI) |
|---|---|---:|---:|
| A | zero | 10.283 | — |
| A | MAR velocity only | 10.297 | +0.015 [ +0.005, +0.028 ] |
| A | both correct | 10.297 | +0.015 [ +0.005, +0.028 ] |
| A | both shuffled | 10.289 | +0.007 [ −0.003, +0.017 ] |
| B | zero | 10.272 | — |
| B | MAR velocity only | 10.283 | +0.011 [ −0.001, +0.028 ] |
| B | MLP velocity only | 10.232 | −0.040 [ −0.098, −0.004 ] |
| B | both correct | 10.243 | −0.029 [ −0.098, +0.017 ] |
| B | both shuffled | 10.280 | +0.008 [ −0.004, +0.020 ] |
| C | zero | 10.287 | — |
| C | MAR velocity only | 10.312 | +0.025 [ +0.005, +0.048 ] |
| C | MLP velocity only | 10.277 | −0.009 [ −0.024, +0.002 ] |
| C | both correct | 10.300 | +0.014 [ −0.014, +0.047 ] |
| C | both shuffled | 10.271 | −0.016 [ −0.075, +0.032 ] |

Velocity input changes the MAR adapter's final contextual output, but the relative L2 differences versus zero input are only **0.39%** in B and **1.01%** in C for the correct dual input. Correct versus shuffled outcomes change sign across arms. The MAR-only path therefore shows measurable numerical sensitivity without evidence of useful, aligned physical correction. The MLP-only path was at least as effective in B, and adding MAR velocity did not improve on it.

To probe state use independently, MAR and MLP conditioning sequences were shifted by ±4 frames without changing the physical likelihood's original posterior states. In B, shifting MAR states changed the adapter output by **0.060%** (L2 relative to correct dual input) and changed absolute error by **−0.001 cm/s** for +4 frames (paired CI **[−0.004, +0.003]**) and **−0.001 cm/s** for −4 (CI **[−0.005, +0.002]**). Disabling MAR conditioning changed error by **−0.035 cm/s** (CI **[−0.079, +0.006]**). These interventions show small but detectable MAR-state sensitivity, not a behavioral benefit. Shifting the direct MLP state condition by +4 frames changed error by about **+0.49 cm/s**, with a wide interval; the MLP state pathway is more influential in this probe.

The prior direct-only +10 output was reused from `/disk2/janine/mardm_oracle_foot_velocity_c2/oracle_probe_blocks.csv.gz`. On the ten matched eligible sources, dual versus direct-only zero-input error was **−1.85 cm/s** (CI **[−7.12, +3.51]**) for B, and dual versus direct-only correct-input error was **−1.86 cm/s** (CI **[−7.06, +3.40]**). This descriptive cross-experiment comparison is too imprecise to attribute the difference to MAR conditioning. The previous direct-only report's full 46-source result remains the primary direct-only reference: correct versus zero input changed error by **−0.0001 cm/s** and speed by **−0.044 cm/s**.

## Gradient evidence and limitations

The native logs show that the full objective was strongly clipped at every final update. The direct MLP velocity projection's update norm in B was about **0.0114**, while the MAR adapter update norm was about **0.821**. These norms do not identify whether a C2 correction was reversed by other source motions. This run did **not** compute the requested `P(batch wrong | individual correct)` or a disposable AdamW replay for individual C2 targets, so it provides no measured evidence that gradient interference decreased. That limitation is material; larger MAR parameter movement or a changed decoded speed is not proof of reduced interference.

Raw weights were used for the primary +10 evaluation. EMA states were preserved in the server checkpoints but were not separately evaluated in this compact screen. No FID, full native generation, contact-posterior evaluation, or quality panel was run, consistent with the short inference-only scope.

## Answers to the experiment questions

1. **Does MAR use contact states?** The adapter output responds to ±4-frame state shifts, but the +4 intervention in B changes its output by only 0.060% relative L2 and physical amplitude error by about −0.001 cm/s. There is no demonstrated physical benefit.
2. **Does MAR use oracle velocity?** Its adapter output changes by 0.39% in B, but MAR-only worsens amplitude error by 0.011 cm/s. Detectable sensitivity is not useful utilization.
3. **More effectively than the MLP?** No. In B, MLP-only improves error by 0.040 cm/s; MAR-only worsens it by 0.011 cm/s, and both are less effective than MLP-only.
4. **Do both paths outperform either alone?** No. The combined result is small and does not outperform MLP-only in B; A/C are neutral or inconsistent.
5. **Does correct timing beat shuffled velocity?** B has a small correct-input advantage of 0.038 cm/s in error over shuffled, but the paired CI includes zero; C favors shuffled. No robust timing advantage is established.
6. **Do fast feet decelerate and slow feet accelerate?** B decelerates overpredicted blocks slightly, but underpredicted blocks also slow on average. This is not selective correction.
7. **Does interference decrease?** Not measured by a per-source gradient attribution or shadow AdamW replay; do not infer it from the training logs.
8. **Are effects held out?** The probe is validation-only and shows the values above on ten eligible source motions. It is too small to establish generalization.
9. **Is further work justified?** This ten-update screen does not justify extending these arms. It does not prove that longer learning cannot make MAR conditioning useful.

## Artifacts

- [`experiment.json`](experiment.json): fixed design and checkpoint provenance.
- [`results/preflight.json`](results/preflight.json): exact initialization, optimizer, and pathway checks.
- [`results/training_summary.json`](results/training_summary.json): all ten-update logs summarized, checkpoint hashes, and matched-stream hashes.
- [`results/compact_validation_summary.json`](results/compact_validation_summary.json): held-out absolute metrics and input metadata.
- [`results/paired_conditioning_summary.json`](results/paired_conditioning_summary.json): source-paired contrasts and fixed-category directional changes.
- [`results/compact_validation_blocks.csv.gz`](results/compact_validation_blocks.csv.gz): per-source/per-foot/per-episode block outputs and contact/velocity interventions.

The update-2010 model and optimizer checkpoints remain at `/disk2/janine/mardm_dual_oracle_foot_velocity_c2/{A,B,C}/` and are not committed.
