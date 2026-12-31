# Frozen five-objective gradient correction

## Verdict

The five objectives admitted a well-conditioned selected-layer direction with all five predicted first-order derivatives negative in all three training replays. Finite application did **not** produce a reliable simultaneous correction that transferred to the fixed validation batch.

The strongest selective result was Arm E, the joint direction applied to the final linear output projection alone. On the held-out panel, averaged over the three training-derived displacements, it improved AIR overspeed absolute error relative to ordinary AdamW by **0.060 cm/s** (source-bootstrap 95% CI **[0.021, 0.097]**) while worsening AIR underspeed error by **0.108 cm/s** (**[-0.142, -0.076]**). It therefore traded one AIR direction for the other. Arms C and D did not show a reliable broad held-out improvement. **No arm demonstrated simultaneous, selective, held-out improvement of the five objectives. No training was started.**

## Exact replay

The experiment used raw weights and saved AdamW state from `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`, at update 2,000, epoch 6, offset 5,440. It retained the direct-x0 generator, original AE and normalization, original mixed-timestep replay, contact paths, MAR masks, DDPM noise, `c_PIDM=0.0003890523122530724`, B+C2 objective and native C2 precision 1. Each of the three 64-source training batches generated a separate disposable update. Each resulting displacement was applied to the same independent 64-source validation replay. Every run reports the exact checkpoint hash, unchanged model digest, unchanged optimizer state and NVIDIA RTX A6000 device.

The selected parameter subset was exactly:

- `DiffMLPs.net.final_layer.linear.weight`
- `DiffMLPs.net.final_layer.linear.bias`

The subset has 918,016 parameters. It excludes the other AdaLN parameters in the containing module. The five detached edge masks used persistent equal-state edges and the original prediction: persistent STICK; AIR or SLIDE with speed error above +0.05 m/s; and AIR or SLIDE with error below −0.05 m/s. Edges within ±0.05 m/s remained in the saved evaluation rows but not the four directional AIR/SLIDE objectives. Left and right feet were kept separate.

### Eligible edges

| Replay | STICK | AIR fast | AIR slow | SLIDE fast | SLIDE slow | AIR within ±5 cm/s | SLIDE within ±5 cm/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train 0 | 50,452 | 3,149 | 3,164 | 480 | 345 | 5,123 | 471 |
| Train 1 | 48,564 | 3,574 | 3,791 | 965 | 880 | 3,723 | 1,111 |
| Train 2 | 51,124 | 2,452 | 3,915 | 450 | 549 | 4,085 | 745 |
| Validation | 52,872 | 2,212 | 3,793 | 604 | 626 | 3,483 | 786 |

The validation counts are identical in each of the three applications because all three use the same validation panel. AIR/SLIDE eligible source counts on validation were 37/41/32/32 for fast AIR, slow AIR, fast SLIDE and slow SLIDE; 63 sources had persistent STICK edges.

## First-order solve and finite checks

The selected-layer AdamW displacement norm (R) was 0.004167, 0.004256 and 0.004242 across training batches; full AdamW displacement norms were 0.070524, 0.070753 and 0.072293. The full preclip gradient norms were 29,831–38,430 and the existing clipping factors were 2.60e-5–3.35e-5.

| Train batch | Normalized Gram condition | Effective rank | Regularized solve residual | Predicted (g_i^T d), range at R |
|---|---:|---:|---:|---:|
| 0 | 4.25 | 4.22 | 1.79e-15 | −4.542e-4 to −4.542e-4 |
| 1 | 4.97 | 4.20 | 1.79e-15 | −5.229e-4 to −5.229e-4 |
| 2 | 7.65 | 3.84 | 1.79e-15 | −5.230e-4 to −5.230e-4 |

The five selected-gradient norms by batch, full pairwise cosine matrices, eigenvalues and solve coefficients are preserved in each `five_objective_summary_*.csv`. A prominent conflict was AIR-fast versus AIR-slow gradient cosine: −0.583, −0.657 and −0.744. The linear solve therefore produced a mathematically feasible first-order direction; the finite response is the more important result.

The symmetric finite-difference check was not uniformly accurate. Across 15 objective/batch checks, the median relative discrepancy from the predicted derivative was **14.3%** at 0.05R (range 0.05%–57.9%, no sign mismatches) and **47.0%** at 0.025R (range 0.39%–136.4%, one sign mismatch). The discrepancy did not decrease consistently with the smaller perturbation. Its source is unresolved, so the linear solve is not treated as verified finite behavior. Direct full-arm finite responses below are reported independently.

## Displacements and simultaneous finite response

Arms A, C and D had the same selected-layer norm R and matched full displacement norms to numerical precision. Arm D retained ordinary AdamW outside the selected layer. Arm E used only the selected-layer displacement, so its full norm was about 5.9% of ordinary AdamW. Arms D/E at 0.25R and 2R are included in the compact summaries.

At the five group-objective level, C and E reduced all five objective means in all three training batches. D reduced all five in batches 0 and 1; in batch 2 it increased AIR-fast loss by 4.81e-4 and SLIDE-fast loss by 9.13e-5. These are means over each frozen edge group, not evidence that every edge improved. On validation, none of C, D or E reduced all five finite objective means in any of the three applications.

Mean speed change from the frozen prediction is shown below. Positive values mean the foot sped up. For overspeed groups, a negative change is desired; for underspeed groups, a positive change is desired. Values are source-balanced means across the three training batches, or across the three training-derived applications to the same validation panel, in cm/s.

| Arm | Split | AIR fast | AIR slow | SLIDE fast | SLIDE slow |
|---|---|---:|---:|---:|---:|
| A ordinary AdamW | Train | +0.068 | +0.114 | +0.021 | +0.007 |
| C arithmetic | Train | −0.023 | +0.156 | −0.316 | +0.289 |
| D joint + outside AdamW | Train | +0.042 | +0.153 | −0.006 | +0.069 |
| E selected layer only | Train | −0.025 | +0.044 | −0.027 | +0.063 |
| A ordinary AdamW | Validation | +0.063 | +0.106 | +0.004 | +0.025 |
| C arithmetic | Validation | +0.066 | +0.106 | −0.021 | +0.033 |
| D joint + outside AdamW | Validation | +0.063 | +0.101 | −0.005 | +0.030 |
| E selected layer only | Validation | +0.004 | −0.002 | −0.014 | +0.004 |

Thus C’s large training SLIDE speed corrections did not appear at similar magnitude on validation. D retained the ordinary AIR-fast acceleration on validation. E nearly held AIR-fast speed fixed but also removed the ordinary AIR-slow acceleration.

## Source-paired error response versus ordinary AdamW

Positive values mean the candidate reduced mean absolute speed error more than Arm A. Units are cm/s. Training rows are shown separately for each replay. The held-out row averages each source’s paired difference across the three training-derived updates before a 5,000-draw source bootstrap; it is one fixed validation panel, not three independent validation sets.

| Candidate | Data | AIR fast | AIR slow | SLIDE fast | SLIDE slow |
|---|---|---:|---:|---:|---:|
| C arithmetic | Train 0 | +0.167 [0.066, 0.324] | +0.012 [−0.012, 0.037] | +0.416 [0.258, 0.611] | +0.390 [0.219, 0.589] |
| C arithmetic | Train 1 | +0.048 [0.011, 0.090] | +0.088 [0.054, 0.124] | +0.311 [0.213, 0.421] | +0.194 [0.141, 0.257] |
| C arithmetic | Train 2 | +0.056 [0.020, 0.101] | +0.026 [−0.005, 0.062] | +0.284 [0.216, 0.360] | +0.262 [0.146, 0.413] |
| D joint | Train 0 | +0.021 [−0.002, 0.044] | +0.025 [0.002, 0.048] | +0.022 [−0.012, 0.054] | +0.065 [0.025, 0.106] |
| D joint | Train 1 | +0.034 [0.012, 0.056] | +0.044 [0.013, 0.077] | +0.022 [−0.012, 0.057] | +0.085 [0.046, 0.135] |
| D joint | Train 2 | +0.026 [−0.010, 0.081] | +0.049 [0.016, 0.094] | +0.036 [0.015, 0.060] | +0.036 [−0.030, 0.128] |
| E isolated | Train 0 | +0.050 [0.007, 0.090] | −0.083 [−0.133, −0.036] | +0.033 [−0.024, 0.096] | +0.049 [−0.027, 0.130] |
| E isolated | Train 1 | +0.110 [0.077, 0.143] | −0.061 [−0.108, −0.016] | +0.045 [0.002, 0.088] | +0.082 [0.040, 0.133] |
| E isolated | Train 2 | +0.119 [0.066, 0.183] | −0.068 [−0.117, −0.013] | +0.064 [0.015, 0.110] | +0.037 [−0.033, 0.131] |
| C arithmetic | Held-out mean | −0.002 [−0.013, 0.008] | −0.001 [−0.011, 0.010] | +0.025 [0.002, 0.052] | +0.008 [−0.012, 0.029] |
| D joint | Held-out mean | +0.001 [−0.014, 0.014] | −0.005 [−0.017, 0.008] | +0.009 [−0.012, 0.030] | +0.004 [−0.014, 0.024] |
| E isolated | Held-out mean | +0.060 [0.021, 0.097] | −0.108 [−0.142, −0.076] | +0.018 [−0.022, 0.055] | −0.022 [−0.059, 0.014] |

The pattern is not just a speed increase: E’s AIR-fast absolute error improved relative to A while its AIR-slow error worsened. But E did not reduce absolute AIR-fast error relative to the frozen prediction on average; it mostly prevented the ordinary update from accelerating those already-fast feet. D’s held-out contrasts all include zero. C had a modest held-out SLIDE-fast advantage but no consistent AIR effect or broad five-objective gain.

The held-out E effect occurred on both sides: AIR-fast error reduction versus A was +0.078 cm/s on left (95% CI [0.040, 0.115]) and +0.052 on right ([0.009, 0.090]); AIR-slow error reduction was −0.142 left ([−0.184, −0.102]) and −0.089 right ([−0.127, −0.054]). The complete left/right output is in `results/aggregated/heldout_mean_update_by_foot.csv`.

## Other movement and objective effects

Arm D’s mean STICK speed change relative to the frozen prediction was −0.043 cm/s on training batches, versus −0.025 for A. On validation D was −0.357 cm/s, versus +0.358 for A. Source-balanced STICK absolute-error improvement relative to A on held-out data was +0.006 cm/s (95% CI [−0.002, 0.012]); this is small and uncertain. Arm E improved held-out STICK error by +0.012 cm/s ([0.005, 0.017]) but had the AIR trade-off above.

Root-travel, whole-body-speed, vertical-speed, clearance and jitter changes from the frozen predictions were small in absolute units. For example, D’s average held-out root-travel change was +0.072 cm per motion, whole-body-speed change +0.012 cm/s, and jitter change +2.3e-5 m/s². The corrected edge outcomes and all available movement metrics remain in the per-replay summaries. This replay is not a native generation/FID panel and provides no claim about text-motion quality.

The sum-reduced reconstruction objective fell more under ordinary AdamW than under D on the three training batches (mean changes −151.84 for A versus −121.51 for D, raw summed replay units); E changed it by only −2.61 because E omits all outside-parameter displacement. On validation, A’s corresponding mean change was +31.98, D +31.36 and E −1.70. These are batch-summed one-step loss changes, not normalized quality scores. They show a training-side reconstruction-progress trade-off for D and a substantially smaller full update for E; neither provides a reason to call E an unconditional improvement.

## Answers

1. **A simultaneous first-order descent direction exists in the selected parameters.** The regularized Gram solve found one in all three batches with small residual and no empty objective group.
2. **Finite simultaneous improvement is batch-limited.** Arithmetic C and isolated joint E lowered all five group means on all training batches; D did so on two of three. None lowered all five group means in any held-out application, and improvement of group means did not imply individual-edge success.
3. **Arithmetic averaging did not transfer broadly.** It produced the largest training SLIDE changes, but held-out source-level gains were limited to SLIDE-fast error (+0.025 cm/s versus A; CI [0.002, 0.052]).
4. **The selected-layer-only joint update was selective but not simultaneous.** It mitigated AIR-fast worsening on held-out sources and consistently worsened AIR-slow error relative to ordinary AdamW. It was only 5.9% of the ordinary total displacement norm.
5. **Keeping the outside AdamW update (D) largely erased the held-out difference.** D’s held-out source-paired contrasts were small and intervals included zero. That is consistent with interference from outside updates in this one-step comparison, but does not prove those parameters are the sole cause.
6. **STICK error was not sacrificed by the measured mean:** D was slightly better but uncertain; E improved it modestly. The AIR underspeed regression for E is the clear trade-off.
7. **The finite-difference check was unstable.** First-order predictions were uniformly negative, but finite differences had sizable discrepancies and one sign mismatch at the smaller step. The actual full-arm response, rather than the linear solve, supports the conclusion that useful held-out simultaneous correction was not established.
8. **No continuation is justified by this frozen result.** No arm met the requested held-out selective criterion across AIR fast/slow and SLIDE fast/slow while preserving comparable updates and other objectives. This does not establish that the method cannot work with training; it says this one-step diagnostic did not support starting it.

## Reproduction and artifacts

See [README.md](README.md). The large training-derived displacement payloads and per-edge tables remain on the server under `/disk2/janine/mardm_five_objective_gradient_correction/{train_r0,train_r1,train_r2,heldout_r0,heldout_r1,heldout_r2}`. Their SHA-256 values are recorded in `results/server_artifact_sha256.txt`; payload hashes are also embedded in the training summary rows. Compact per-source/foot/group rows are committed under `results/aggregated/`. Training-replay paired intervals use 5,000 source-bootstrap draws; held-out contrasts averaged across the three training-derived displacements use 10,000 draws with each validation source kept as the resampling unit.

Implementation diff from base `78589b09b0e16f160af2ad9b4f4d49e1c31a2bbd`: `run_replay.py` +236/−3 lines; two compact aggregation scripts +136 lines; report/data are separate. No production trainer, model, likelihood, checkpoint or inference code was changed.
