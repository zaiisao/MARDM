# Direct-only contact conditioning training

## Conclusion

Training the direct pathway without MAR contact attention recovered several capabilities lost in zero-shot removal. It still underperformed the trained dual pathway on native event F1, laterality, airborne adherence and swing speed. Sticking speed remained high. The result supports useful direct-only control under this budget, with a residual advantage for the dual pathway on several endpoints.

## Design

A is the original MAR-only step-10,000 EMA. B is the trained dual-pathway step-2,000 projection. C disables MAR contact attention in B at inference. D starts with the original step-10,000 EMA and a fresh zero-initialized projection, with MAR contact attention bypassed throughout.

Only D was trained. Geometry attention, text, motion context and positions remain active. All original parameters, AE and Arm C contact model were frozen. The native xstart MSE and existing paired-difference MSE were reused with the original coefficient 0.17222657. Calibration draws were replayed to preserve the random stream, and the original coefficient was held fixed to isolate the pathway change. The same seed, pool, batch sizes, optimizer, learning rate and 2,000 updates were used. No physics loss was added.

The matched panel contains 48 held-out sources. All four configurations use the same plans and generation seeds, CFG=1 and 18 native MAR steps. Intervals use 2,000 paired source bootstrap draws. Missing metrics are excluded pairwise. The event and grounding metrics use model-inferred plans and fixed geometric proxies, so they do not establish independently verified contact accuracy.

## Native generation

The changes below are D minus the indicated comparator. Units apply to both means and differences.

| Metric | A | B | C | D | D−B, 95% CI | D−C, 95% CI | Paired n B/C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Contact event F1, 100 ms | 0.115 | 0.232 | 0.165 | 0.177 | -0.056 [-0.111, -0.017] | +0.012 [-0.040, +0.060] | 47/47 |
| Event error, s | 0.430 | 0.384 | 0.413 | 0.409 | +0.026 [+0.007, +0.051] | -0.004 [-0.023, +0.016] | 47/47 |
| Timing response | 0.065 | 0.185 | 0.070 | 0.158 | -0.028 [-0.060, +0.001] | +0.088 [+0.044, +0.136] | 38/38 |
| Left/right response | -0.003 | 0.145 | 0.072 | 0.110 | -0.035 [-0.066, -0.003] | +0.039 [-0.000, +0.078] | 37/37 |
| Slide response, cm/s | 14.041 | 33.294 | 14.035 | 30.856 | -2.438 [-7.964, +3.964] | +16.821 [+12.607, +21.734] | 46/46 |
| Sticking speed, cm/s | 40.993 | 37.269 | 41.462 | 38.091 | +0.822 [-2.764, +5.219] | -3.371 [-6.103, -0.463] | 46/46 |
| Episode drift, cm | 20.307 | 16.100 | 22.312 | 17.855 | +1.756 [-0.198, +4.000] | -4.457 [-8.117, -1.632] | 46/46 |
| Grounding adherence | 0.832 | 0.852 | 0.789 | 0.841 | -0.011 [-0.026, +0.001] | +0.052 [+0.022, +0.087] | 48/48 |
| Airborne adherence | 0.211 | 0.352 | 0.211 | 0.299 | -0.054 [-0.108, -0.007] | +0.087 [+0.023, +0.155] | 38/38 |
| Mean penetration, cm | 0.537 | 0.427 | 0.261 | 0.405 | -0.022 [-0.050, +0.002] | +0.144 [+0.098, +0.194] | 48/48 |
| Root travel, m | 1.881 | 1.884 | 1.852 | 1.886 | +0.001 [-0.176, +0.227] | +0.034 [-0.166, +0.252] | 48/48 |
| Swing speed, m/s | 0.860 | 1.212 | 0.819 | 1.053 | -0.159 [-0.243, -0.075] | +0.234 [+0.123, +0.341] | 38/38 |
| Text cosine | 0.507 | 0.470 | 0.415 | 0.445 | -0.025 [-0.067, +0.013] | +0.030 [-0.019, +0.085] | 48/48 |

The timing and laterality responses project changes in geometric grounding onto the edited plan. Slide response measures the signed horizontal-speed change under a stick/slide state swap. Counterfactual plans may be incompatible with the recorded motion and caption. D's improved response relative to C does not imply full physical compliance. In particular, D's sticking speed is still about 38 cm/s.

Unrelated root-relative joint speed was 0.287 m/s for B and 0.285 for D, paired −0.002 [−0.012, 0.008]. Velocity error against the recording was 0.382 and 0.387 m/s, paired +0.004 [−0.004, 0.014]. Against C, D's velocity error changed by −0.010 [−0.021, 0.001] m/s. Upper-body and all non-foot joint results for A–D are in the paired results.

## Teacher forcing and pathway isolation

Changing contact plans produced exactly zero MAR output difference on four sources at t=25. Denoiser RMS differences were 0.00595 for shifted, 0.01340 for side-swapped and 0.06100 for slide-swapped plans. Geometry regression passed.

At full masking and t=25, correct-plan MSE was 0.02225 for B, 0.02354 for C and 0.02259 for D. D−B was +0.00034 [0.00018, 0.00049], and D−C was −0.00095 [−0.00122, −0.00069]. The shifted-minus-correct advantage was 0.00192, 0.00087 and 0.00153 for B, C and D. The slide-swapped advantage recovered from 0.00127 in C to 0.00257 in D, close to B's 0.00265. Projection, AdaLN, latent and decoded-joint response measurements are included across timesteps and mask ratios.

## Learning curves

Full-mask t=49 MSE at 0, 100, 500, 1,000 and 2,000 updates was 0.10975, 0.10352, 0.09626, 0.09370 and 0.09231. At t=25 the corresponding values were 0.02338, 0.02270, 0.02266, 0.02258 and 0.02259. High-noise reconstruction was still improving, while t=25 changed little late in the run.

Native F1 changed from 0.186 at 1,000 to 0.177 at 2,000, paired −0.009 [−0.039, 0.014]. Sticking speed changed by −0.04 [−2.34, 2.07] cm/s and swing speed by +0.049 [−0.001, 0.102] m/s. Penetration fell by 0.037 [0.020, 0.059] cm. These two native checkpoints show no clear event or sticking improvement late in the run, but do not establish convergence.

The comparison uses one training seed and one generation stream per source. Confidence intervals do not account for training-seed variation or multiple comparisons. The results do not establish the best achievable performance of either architecture.

## Artifacts

[Paired results](paired_results.json), [per-source differences](paired_per_source.json.gz), [joint metrics](joint_per_source.json), [training log](training_log.jsonl), [training manifest](training_manifest.json), [checkpoint hashes](artifact_manifest.json), [invariance](invariance.json), and [learning curves](figures/learning.png) are included. Projection checkpoints are under `/disk1/jaehoon/direct_only_contact_training_20261222`. See [README](README.md) for commands.
