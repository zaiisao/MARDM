# Physical-likelihood continuation

## Conclusion

Restoring the production physical likelihood reduced native sticking speed, but did not establish better contact execution or root–foot coordination. The run stopped after 500 additional updates under the predeclared movement-collapse rule. The raw weights show substantial movement suppression. The EMA has a smaller movement decrease and retains the influence of the starting checkpoint.

## Protocol

The run resumed the raw weights, EMA, AdamW moments, random state and data schedule from the 10,000-update reconstruction run. The frozen Arm C posterior and prior, fixed side-specific SMPL geometry, AE, text encoder and generator conditioning interface were unchanged. The previous in-memory FFBS cache was unavailable. Crops encountered after resumption therefore received newly cached draws from the frozen posterior.

Native reconstruction calls `MARDM.forward_loss` explicitly with `diffusion_objective="native"`. The separate production `differentiable_physics_proxy` invokes `physics_nll` with the frozen Arm C scales. The proxy uses full masking and the production two-call DDIM clean estimate. Height, pitch and velocity NLLs retain their sequence-summed reduction.

The coefficient was fixed at **1.19467286e-7**. It is the median native-to-physical full-generator gradient L2 ratio on eight evenly spaced batches in the shuffled length-bucketed training schedule. Calibration used evaluation mode and no optimizer updates. The training optimizer retained the original learning rate 2e-5, betas 0.9 and 0.99, batch size 16, clipping at 1 and EMA 0.999. No other loss or training arm was introduced.

The stopping screen used eight fixed validation sources, the raw model and a fixed full-mask t=25 proxy every 250 updates. Either root or swing speed below half its initial value on two consecutive checks triggered a stop. The planned 1k, 3k and 5k milestones were not reached.

| Additional updates | Root m/s | Swing m/s | Stick cm/s | Event F1 | Physical NLL |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.237 | 1.757 | 16.54 | 0.144 | 3645.7 |
| 250 | 0.131 | 0.585 | 6.42 | 0.127 | -1260.2 |
| 500 | 0.117 | 0.463 | 5.28 | 0.127 | -1379.6 |

Continuous density NLL can be negative. The proxy is not native generation. [Monitor](monitor.json), [gradient and loss log](train_log.jsonl), [monitor plot](figures/monitor.png) and [calibration](CALIBRATION.json) retain the measurements. At the first logged update, velocity gradient norm was 240,101 versus 1,136 for height and 3,796 for pitch. Native–physical gradient cosine was -0.064. The log records components and cosines every 100 updates.

## Native generation

The matched panel has 18 held-out source motions. Evaluation uses the same prompts, lengths, fixed geometry, posterior draws and sampling seeds as the preceding run, with 18 MAR iterations and native DDPM. CFG 1 is primary. Contact metrics use the supplied plan and a 4 cm geometric ground proxy for events. They are not independent pressure annotations. Means are per source, with undefined values omitted.

| Model | Stick cm/s | Drift cm | Penetration cm | Height abs cm | Pitch abs rad | Event F1 | Root m/s | Swing m/s | Text cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Recorded | 2.73 | 0.90 | 0.462 | 1.29 | 0.158 | 0.712 | 0.355 | 1.904 | 0.666 |
| AE | 13.47 | 4.76 | 0.470 | 2.35 | 0.175 | 0.561 | 0.361 | 1.893 | 0.550 |
| P0 | 44.36 | 24.15 | 0.488 | 3.84 | 0.172 | 0.115 | 0.367 | 0.591 | 0.543 |
| Historical J3 | 17.89 | 9.23 | 0.763 | 7.18 | 0.134 | 0.083 | 0.176 | 0.301 | 0.399 |
| Reconstruction 10k EMA | 35.10 | 15.24 | 0.430 | 3.93 | 0.166 | 0.125 | 0.301 | 0.618 | 0.438 |
| Physics 500 EMA | 26.16 | 11.86 | 0.411 | 2.70 | 0.145 | 0.148 | 0.279 | 0.591 | 0.440 |
| Physics 500 raw | 17.48 | 7.95 | 0.422 | 1.38 | 0.111 | 0.118 | 0.202 | 0.378 | 0.437 |
| Reconstruction 10k raw | 28.52 | 12.75 | 0.341 | 3.39 | 0.154 | 0.172 | 0.276 | 0.583 | 0.470 |
| Physics 500 EMA, CFG 4.5 | 64.47 | 25.43 | 0.514 | 4.90 | 0.195 | 0.150 | 0.404 | 0.654 | 0.602 |

Paired source bootstrap intervals use 2,000 resamples. Physics EMA minus reconstruction EMA gives -8.94 cm/s sticking [−16.08, −4.14], -3.38 cm drift [−5.56, −1.56], and +0.016 event F1 [−0.023, 0.064]. Root speed changed by -0.0215 m/s [−0.0405, −0.0014] and swing speed by -0.0269 m/s [−0.1165, 0.0637]. Text cosine changed by +0.002 [−0.051, 0.062]. The swing comparison has 16 sources and event F1 has 17. Other listed contrasts have 18.

Raw-to-raw comparison shows a larger sticking reduction of 11.04 cm/s [5.59, 16.96], alongside root speed reduction of 0.075 m/s [0.019, 0.136] and swing reduction of 0.205 m/s [0.047, 0.376]. Raw swing speed uses 16 sources. The EMA movement changes are smaller than those of the raw weights.

On prescribed sticking transitions, the EMA root–relative-foot cancellation score changed from 0.461 to 0.473, a paired difference of +0.012 [−0.002, 0.029]. Root speed on those transitions fell from 0.251 to 0.211 m/s and relative-foot speed from 0.409 to 0.323 m/s. The cancellation score is one minus foot speed divided by the sum of root and relative-foot speeds. These results support a movement-suppression contribution and do not establish improved coordination. They do not quantify a unique causal share of the sliding reduction.

CFG 4.5 adds 38.31 cm/s [18.53, 61.76] of sticking speed relative to CFG 1, while text cosine rises by 0.163 [0.066, 0.269]. The result remains sensitive to guidance.

## Contact response

At CFG 1, event F1 for correct, shifted, shuffled, state-absent, prior and side-swapped plans was 0.148, 0.134, 0.075, 0.137, 0.149 and 0.188. Each is scored against its supplied plan. Geometry remains present in the state-absent control.

The grounding response projected onto the requested change was 0.107 [0.029, 0.192] for a cyclic timing shift, 0.147 [0.065, 0.244] for a reversed plan and -0.0005 [−0.0016, 0] for a side swap, each with 16 sources having changed frames. The timing projection changed by +0.002 [−0.044, 0.050] from reconstruction-only. A value of one indicates complete aligned response under this proxy. The cyclic shift can create a boundary seam. The reversed plan has a reversed recorded kinematic witness.

The existing targeted Jacobian audit was repeated on the stopped EMA. [Paired comparisons](JACOBIAN_COMPARISON.json) retain matched source, edit and context. For teacher q25, median air-to-flat height effect was 0.01038 m versus 0.01014 m before continuation, n=7. The side-swap effect was -0.000032 m versus -0.000198 m, n=5. At native MAR 0 reverse 25, side-swap effects remained negative in both paired cases. These are local fixed-input derivatives and endpoint edits, not derivatives through a full rollout. The small case counts limit interpretation.

## Artifacts and reproduction

[RESULTS.json](RESULTS.json) contains per-metric source means and paired intervals. The compressed metric files contain per-source results. [COORDINATION_COMPARISON.json](COORDINATION_COMPARISON.json) and [RESPONSES.json](RESPONSES.json) contain coordination and response estimates. [Standardized residual plots](figures/standardized_residuals.png) compare empirical residuals to the fitted virtual Gaussian targets. Their displayed range is ±5 standard deviations and histogram weights retain out-of-range mass. A virtual likelihood is not a claim that generated marginals must be Gaussian.

[CHECKPOINT_MANIFEST.json](CHECKPOINT_MANIFEST.json) gives hashes and paths for the source, raw, EMA and resumable state. [ARTIFACT_MANIFEST.json](ARTIFACT_MANIFEST.json) indexes generated arrays, Jacobian maps and animations on server storage. [Animation index](figures/animation_manifest.json) links matched side-view skeleton GIFs. The compact Jacobian results are in [jacobian](jacobian).

Use the MARDM Python environment and run from the repository root. The commands below describe the executed stages. Redirect the output storage and use a separate worktree before reproducing training to protect the saved artifacts.

```sh
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" -m research.physical_likelihood_continuation.calibrate
"$PY" -m research.physical_likelihood_continuation.train
for cfg in 1 4.5; do
  "$PY" -m research.physical_likelihood_continuation.evaluate --step 500 --count 18 --cfg "$cfg"
  "$PY" -m research.physical_likelihood_continuation.evaluate --step 500 --count 18 --cfg "$cfg" --controls reversed --suffix _reversed
done
"$PY" research/condition_input_jacobian/physmard_condition_input_jacobian.py --repo . --device cuda:0 --checkpoint /disk1/jaehoon/physical_likelihood_continuation_20261221/step_00500.pt --output /disk1/jaehoon/physical_likelihood_continuation_20261221/jacobian
```

Raw-to-raw evaluations used the explicit `--checkpoint` option. The plotting, summary, hashing and Jacobian-copy scripts are in the experiment directory. Evaluation uncertainty is conditional on one training run and one generation draw per source. No additional training was launched after the stop.
