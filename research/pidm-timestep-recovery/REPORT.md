# PhysMARD timestep-dependent likelihood recovery

## Answers

1. **Yes, the high-noise gradient excess is removed.** At initialization the median inferred constant-variance B/A ratio at timestep 49 was 1.38, versus 0.00222 after calibration. The schedule strongly downweights high noise and leaves timestep 0 dominant.
2. **Motion suppression is alleviated but persists.** At timestep 49 root speed rose from 0.0146 to 0.0649 m/s and local velocity RMS from 0.0206 to 0.0362 m/s. Recorded root speed is 0.308 m/s.
3. **Full-generation adherence worsened.** Fixed-plan CFG=1 sticking speed rose from 20.2 to 23.8 cm/s, a paired increase of 3.59 [1.47, 5.60] cm/s.
4. **The training-time movement recovery did not transfer as a physical gain.** Timestep-49 sticking speed rose from 2.73 to 8.12 cm/s. Full generation also worsened under both fixed and text-prior plans.
5. **Movement and semantic scores improved on several measures.** Fixed-plan CFG=1 root speed rose from 0.161 to 0.194 m/s and local velocity RMS from 0.141 to 0.169 m/s. Text-prior CFG=1 matching distance and CLIP cosine improved, as shown below. These metrics cannot establish naturalness alone.
6. **The fixed coefficient did not maintain the initial gradient balance.** Median calibrated B/A fell from 0.0114 to 0.00367 by step 1,000.
7. **The motion increase is clear.** Fixed-plan root travel rose from 1.08 to 1.35 m. Cancellation changed by only 0.0133 with a confidence interval spanning zero. The physical deterioration accompanies increased movement; this experiment cannot assign the change uniquely to movement.

## Method

Starting point a617375, verified Scheme 1 J3. GPU RTX A6000. Same P0/P3/AE, seed 2026121601, batch 4, AdamW, 75-update warmup, EMA 0.99 and 1,000 updates.
The fixed coefficient is 0.0016104331. The maximum criterion selected it over the median candidate 0.010589874.
B uses the clipped reverse posterior variance, including the positive timestep-zero endpoint. Each sequence receives its own variance before summation. A, C, D, the two-call estimator and gradient ownership remain unchanged. The c-pidm option selects the new B; omission selects constant variance.
Four fixed training batches were measured at nine timesteps. A and B use the same trainable generator parameter group. Component norms and cosines are recorded in the calibration JSONs. Direct coefficient checks are in variance_schedule.json. Training logs include unweighted NLL and standardized quadratic energy.
The 64-motion panel and two seeds follow the archived transfer protocol. Teacher conditions are posterior draws from recorded motion and are shared across checkpoints. They are not independently verified contact labels. Text-prior conditions are also shared. Primary generation uses MAR 18, DDPM 50, temperature 1 and CFG 1. Fixed old-J3 tolerances are used for physical comparison. The native two-call proxy uses full masking.
Motion-level means first average the two seeds within each source motion. Intervals use 4,000 paired source-motion bootstrap resamples. Pooled observations are reported separately. Baselines reuse archived physical measurements. Matched old-J3 generation was repeated for missing semantic and visual outputs.

## Full generation

| Condition and metric | Constant J3 | PIDM J3 | Paired old minus new, 95% CI |
|---|---:|---:|---:|
| Teacher CFG1 stick_speed | 20.2 | 23.8 | -3.59 [-5.6, -1.47] |
| Teacher CFG1 stick_rms | 37.5 | 42.4 | -4.93 [-9.05, -0.555] |
| Teacher CFG1 episode_displacement | 10.5 | 13.7 | -3.17 [-4.63, -1.81] |
| Teacher CFG1 drift | 28.4 | 31.7 | -3.21 [-5.81, -0.558] |
| Teacher CFG1 jitter | 3.84 | 4.22 | -0.38 [-0.812, 0.0935] |
| Teacher CFG1 root_speed | 0.161 | 0.194 | -0.033 [-0.0494, -0.0173] |
| Teacher CFG1 root_travel | 1.08 | 1.35 | -0.272 [-0.398, -0.159] |
| Teacher CFG1 local_speed | 0.141 | 0.169 | -0.0277 [-0.0368, -0.0196] |
| Teacher CFG1 cancellation | 0.476 | 0.489 | -0.0133 [-0.0355, 0.00755] |
| Teacher CFG1 height_rms_mm | 25.9 | 33.3 | -7.44 [-18.3, -0.387] |
| Teacher CFG1 pitch_rms | 0.149 | 0.186 | -0.0365 [-0.0569, -0.0191] |
| Teacher CFG1 physical_nll | 11.7 | 15.7 | -4.04 [-7.77, -0.665] |
| Text CFG1 stick_speed | 19.2 | 23.7 | -4.43 [-6.12, -2.71] |
| Text CFG1 stick_rms | 36.4 | 43.2 | -6.85 [-10.5, -2.84] |
| Text CFG1 episode_displacement | 10.6 | 13.7 | -3.04 [-4.5, -1.62] |
| Text CFG1 drift | 25.7 | 30.3 | -4.59 [-6.65, -2.37] |
| Text CFG1 jitter | 3.25 | 3.82 | -0.566 [-0.882, -0.217] |
| Text CFG1 root_speed | 0.157 | 0.193 | -0.0353 [-0.0505, -0.0198] |
| Text CFG1 root_travel | 1.04 | 1.34 | -0.304 [-0.418, -0.185] |
| Text CFG1 local_speed | 0.138 | 0.17 | -0.0314 [-0.0404, -0.0228] |
| Text CFG1 cancellation | 0.476 | 0.502 | -0.0262 [-0.0437, -0.0078] |
| Text CFG1 height_rms_mm | 28.4 | 39.9 | -11.5 [-22.5, -4.18] |
| Text CFG1 pitch_rms | 0.155 | 0.205 | -0.0497 [-0.0733, -0.0298] |
| Text CFG1 physical_nll | 10.7 | 15.8 | -5.12 [-8.7, -1.98] |
| Text CFG4.5 stick_speed | 57.5 | 64.6 | -7.14 [-12.5, -2.13] |
| Text CFG4.5 stick_rms | 87.2 | 97.9 | -10.8 [-17.5, -4.24] |
| Text CFG4.5 episode_displacement | 25.7 | 29.9 | -4.2 [-8.24, -1.13] |
| Text CFG4.5 drift | 58.5 | 67 | -8.54 [-15.4, -2.39] |
| Text CFG4.5 jitter | 5.69 | 6.79 | -1.1 [-2.36, -0.113] |
| Text CFG4.5 root_speed | 0.373 | 0.411 | -0.0382 [-0.0811, -0.000152] |
| Text CFG4.5 root_travel | 2.78 | 2.96 | -0.176 [-0.401, 0.0428] |
| Text CFG4.5 local_speed | 0.377 | 0.396 | -0.0191 [-0.0414, 0.00339] |
| Text CFG4.5 cancellation | 0.497 | 0.494 | 0.00288 [-0.027, 0.0356] |
| Text CFG4.5 height_rms_mm | 83.5 | 93.9 | -10.3 [-21.6, 1.16] |
| Text CFG4.5 pitch_rms | 0.3 | 0.338 | -0.0376 [-0.0652, -0.0105] |
| Text CFG4.5 physical_nll | 55.1 | 71.5 | -16.4 [-29.5, -5.62] |

Speed in cm/s, root and local velocity in m/s, travel in m, episode displacement and jitter in cm, drift in cm/s, height RMS in mm, pitch RMS in radians. Physical NLL is nats per valid observation. Each metric reports its own valid-motion denominator in paired_summary.json.

## Training estimator

| Timestep | Old speed | New speed | Old root speed | New root speed | Old local speed | New local speed |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6.52 | 6.9 | 0.269 | 0.288 | 0.277 | 0.293 |
| 4 | 8.73 | 10.9 | 0.2 | 0.263 | 0.229 | 0.277 |
| 9 | 7.76 | 13.1 | 0.116 | 0.236 | 0.16 | 0.257 |
| 19 | 5.21 | 15.6 | 0.0416 | 0.185 | 0.0763 | 0.218 |
| 29 | 3.66 | 16.7 | 0.0231 | 0.133 | 0.0396 | 0.17 |
| 39 | 2.9 | 13.8 | 0.0168 | 0.0854 | 0.0245 | 0.0962 |
| 49 | 2.73 | 8.12 | 0.0146 | 0.0649 | 0.0206 | 0.0362 |

## Gradient weighting

| Step | Timestep | Constant-variance B/A | Calibrated PIDM B/A | Median cosine A/B |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.0999 | 0.136 | -0.0498 |
| 0 | 24 | 0.34 | 0.00984 | -0.0346 |
| 0 | 49 | 1.38 | 0.00222 | -0.0908 |
| 100 | 0 | 0.101 | 0.137 | 0.0314 |
| 100 | 24 | 0.254 | 0.00735 | 0.0294 |
| 100 | 49 | 0.929 | 0.0015 | -0.0362 |
| 300 | 0 | 0.0565 | 0.0767 | 0.00175 |
| 300 | 24 | 0.168 | 0.00486 | 0.0362 |
| 300 | 49 | 0.371 | 0.000599 | -0.0149 |
| 1000 | 0 | 0.0812 | 0.11 | 0.0748 |
| 1000 | 24 | 0.127 | 0.00367 | 0.073 |
| 1000 | 49 | 0.159 | 0.000257 | 0.008 |

Constant-variance gradient ratios are inferred from the same predictions using the quadratic scaling identity. Direct autograd checks at 0, 24 and 49 validate calibrated scaling. The log-normalization term is independent of generator parameters. The maximum criterion is set by low-noise observations.

## Motion quality

| Model and condition | Matching distance | R precision top 1 | CLIP cosine | FID to recorded |
|---|---:|---:|---:|---:|
| recorded | 2.89 | 0.391 | 0.67 | 0 |
| J3 / teacher / 1.0 | 5.41 | 0.227 | 0.437 | 11.7 |
| PIDM / teacher / 1.0 | 4.94 | 0.227 | 0.477 | 9.05 |
| J3 / text / 1.0 | 5.72 | 0.18 | 0.406 | 14.1 |
| PIDM / text / 1.0 | 5.01 | 0.203 | 0.48 | 9.16 |
| J3 / text / 4.5 | 3.14 | 0.273 | 0.645 | 1.29 |
| PIDM / text / 4.5 | 3.01 | 0.297 | 0.658 | 1.15 |

Semantic scores average the two seed-specific panel scores. Retrieval uses the 64 captions as candidates. FID on this small stratified panel is noisy.

## Pooled adherence

Fixed-plan CFG=1 pooled sticking speed mean is 14.8 versus 18.7 cm/s, and SD is 43.1 versus 47.8 cm/s. These pooled values weight longer contact intervals more heavily than the motion-level table.
The signed horizontal velocity Gaussian checks and Rayleigh speed checks are in pooled_distributions.json and historical_distributions.json. The new model has a smaller Rayleigh KS distance despite larger absolute speed and variance. A lower KS distance alone does not demonstrate better adherence.
Speed exceedance fractions at 2, 5, 10 and 20 cm/s are in speed_exceedance.json and historical_distributions.json. Category-specific paired intervals are in category_summary.json.

## Interpretation and limitations

The schedule addresses excessive high-noise weighting by suppressing it substantially. It does not equalize gradient strengths across the entire chain. The fixed coefficient is dominated by the clipped endpoint. More movement survives high-noise estimation, while fixed-tolerance sliding, episode displacement and physical NLL deteriorate in generation. This run therefore misses the principal physical-adherence success criterion.
The cancellation estimate is near unchanged for fixed-plan generation. Improved semantic scores suggest a quality tradeoff, with uncertainty from the small panel and two generation seeds. The data do not establish that all additional movement is meaningful.

The timestep scaling changes both quadratic weighting and Gaussian normalization. Lower B alone cannot establish better adherence. Compare fixed-tolerance physical metrics with root travel, local movement, cancellation and semantic scores. Signed velocity Gaussian and speed Rayleigh checks assume isotropic zero-mean horizontal components. KS distances are descriptive and do not supply independent-frame significance.
One training seed and a selected validation panel limit inference about other training runs. The models differ through their optimization trajectories. The paired bootstrap captures source-motion variation conditional on these trained models. It does not estimate training-seed uncertainty. The posterior contact plan may itself be wrong. Category estimates have small denominators.

## Artifacts and reproduction

Calibration JSON contains batch/timestep gradients and component norms. Results gradient_step files contain matched checkpoint diagnostics. Training JSONL contains the training trace. Checkpoint SHA256 lists server paths and hashes. Per-motion results, paired and category summaries, pooled and historical distributions, semantic metrics and plots contain the evaluation results.
Run calibrate.py with the saved J3 configuration, then train_physmard.py with c-pidm set to the selected coefficient. Run evaluate.py with the step-1,000 checkpoint and coefficient. Run analyze.py and render.py against the external output directory. The saved configuration specifies initializers and seed. Large checkpoints, pooled arrays, embeddings and videos remain on the server.

## Visual comparisons

Annotated side-by-side videos are stored in /disk4/jaehoon/pidm_timestep_recovery_20261218/visuals. The manifest identifies historical ab03 and ab09, category extremes and smallest changes. Foot labels show prescribed state, support speed and height. Server asset hashes are in results/server_assets.json.

The regenerated constant-J3 visual baseline matches archived motion-level sticking speeds on all 64 motions to within 0.00003 cm/s.
