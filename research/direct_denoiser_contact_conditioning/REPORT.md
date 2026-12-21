# Direct denoiser contact conditioning

## Decision

**The full architectural hypothesis remains inconclusive. The preregistered promotion gate failed.** The contact-control component is supported. Direct access improved native contact execution and directional control, but the mean text-cosine change of −0.0373 missed the −0.03 threshold. Its paired 95% interval includes zero. The candidate remains experimental.

## Design

The baseline is the original reconstruction-only step-10,000 EMA. A zero-initialized, bias-free linear projection maps each token's ordered two-foot, four-frame, seven-state one-hot features to the diffusion MLP conditioning width. Its output is added to the timestep and MAR conditioning embeddings. The existing MAR pathway, AE, text encoder, posterior and prior stayed frozen. Padding is zeroed and CFG retains the same contact plan in both text branches. No physical likelihood or joint training was used.

Only the projection was trained for 2,000 AdamW updates at 0.001. Native xstart MSE was combined with paired-difference MSE using a coefficient of 0.17223, the median of eight train-only projection gradient-norm ratios. Paired targets reuse historical local retiming and the current Arm C posterior. The cached visible latents matched the current AE within the screening tolerance. Of 130 historical candidates in the official training split, 117 passed the current screening. Native sampling drew 32,000 individual examples from the full pool, covering 24,391 distinct caption pairs and 9,054 sources. All 117 paired sources were sampled. The final projection norm was 25.30.

The fixed confirmation panel contains 48 source-disjoint official validation motions, stratified by caption categories. Native generation used 18 MAR steps, DDPM, CFG 1, matched random streams and fixed posterior plans. Each source contributes one observation per condition. Intervals are 2,000 paired source bootstrap draws. Missing metric values are excluded pairwise, so marginal means may use different denominators from the paired difference. The panel excludes recorded historical source lists and the official training sources.

## Native generation

| Metric | Baseline | Candidate | Paired change, 95% CI | Paired n |
|---|---:|---:|---:|---:|
| Contact event F1, 100 ms | 0.115 | 0.232 | +0.122 [0.080, 0.164] | 46 |
| Event error, s | 0.430 | 0.384 | −0.049 [−0.069, −0.030] | 46 |
| Prescribed sticking speed, cm/s | 40.99 | 37.27 | −3.72 [−11.41, 2.69] | 46 |
| Episode drift, cm | 20.31 | 16.10 | −4.21 [−7.79, −0.89] | 46 |
| Mean penetration, cm | 0.537 | 0.427 | −0.110 [−0.153, −0.068] | 48 |
| Root travel, m | 1.881 | 1.884 | +0.004 [−0.151, 0.176] | 48 |
| Swing speed, m/s | 0.860 | 1.212 | +0.351 [0.224, 0.496] | 38 |
| Body speed, m/s | 0.579 | 0.682 | +0.104 [0.062, 0.152] | 48 |
| Text cosine | 0.507 | 0.470 | −0.037 [−0.093, 0.016] | 48 |
| Shift response | 0.065 | 0.185 | +0.120 [0.072, 0.166] | 38 |
| Left/right response | −0.003 | 0.145 | +0.148 [0.097, 0.202] | 37 |

Event F1 compares supplied binary contact changes with changes in a fixed 4 cm geometric grounding proxy. It is not independently annotated contact truth. Directional response projects the change in geometric grounding onto the supplied plan change. The slide-swap response increased by 19.25 [13.36, 25.35] cm/s over 46 sources. This measures directional velocity response to the state edit and does not require sliding to occur at a prescribed speed.

Recorded sticking speed was 2.63 cm/s on 46 sources and AE reconstruction was 15.30 cm/s on the same count. Recorded root travel was 1.888 m and swing speed was 2.100 m/s on 38 sources. Mean absolute root-travel error changed from 0.578 to 0.538 m, paired −0.040 [−0.185, 0.092]. Swing-speed error changed from 1.267 to 0.922 m/s, paired −0.345 [−0.491, −0.213]. Body-speed error increased from 0.162 to 0.194 m/s, paired +0.031 [−0.006, 0.069], a possible whole-body trade-off. Sticking speed remains far above the recorded reference and its improvement is uncertain. Contact-height error changed by +0.124 [−0.957, 0.855] cm and pitch error by +0.0004 [−0.0076, 0.0089] rad.

Shifted and side-swapped plans need not be compatible with the original caption or trajectory. A supplementary 12-source category-selected test used time reversal and left/right-swapped plans. Reversing the recorded trajectory supplies a feasible timing witness. Reversal response improved by 0.089 [0.013, 0.176] over eight informative sources. Mirrored response improved by 0.113 [0.040, 0.210] over seven. A mirrored trajectory is only an approximate witness for side-specific geometry. These small tests provide supporting evidence, and do not replace the primary gate.

## Pathway trace

At full masking and t=25, the shifted-plan projection RMS difference was 0.272, first-block AdaLN modulation RMS difference 0.089, and predicted-latent RMS difference 0.041. The corresponding baseline values were 0, 0.044 and 0.030. Decoded shifted-plan differences were 0.068 m RMS for foot joints and 0.066 m for other joints, showing limited spatial localization. Side-swapped latent RMS difference increased from 0.0010 to 0.0263. The correct-versus-shifted MSE advantage increased from 0.00116 to 0.00192 at t=25. The side and slide advantages also increased. At t=0 correct-condition MSE worsened by 0.00017; at t=49 it improved by 0.0112. Full timestep and mask results are in the paired results.

The projection reaches AdaLN and changes decoded motion, consistent with the observed native gains. The trace also shows substantial changes outside the feet. It does not establish why text cosine declined or prove semantic degradation across seeds. The primary mean threshold failed, so the frozen physical-gradient follow-up was not run.

## Historical reference and limitations

The event-local output bypass on historical confirmation C reported timing response 0.038 to 0.273 and sticking speed 28.61 to 24.43 cm/s. Its panel, intervention and metrics differ from this experiment, so the effect sizes cannot be directly compared. It was not rerun.

This study uses model-relative posterior plans, one training seed and one generation stream per source. Contact labels and grounding thresholds are proxies. Text cosine is an imperfect semantic measure. Multiple metrics are exploratory and intervals are not multiplicity-adjusted. The result supports direct conditioning for contact control while leaving the overall motion-quality requirement unmet.

## Artifacts

[Protocol](PROTOCOL.json), [panel](panel_manifest.json), [training manifest](training_manifest.json), [paired results](paired_results.json), [feasible-plan summary](feasible_summary.json), [artifact hashes](artifact_manifest.json), and [training log](training_log.jsonl) provide the numerical provenance. Projection checkpoints and generated world arrays are on server storage under `/disk1/jaehoon/direct_denoiser_contact_20261221`. Representative synchronized GIFs and plots are in [figures](figures/). See [README](README.md) for commands.
