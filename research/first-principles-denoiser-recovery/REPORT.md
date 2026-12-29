# PhysMARD Stage 5 — Frozen denoiser and reconstruction-gradient attribution

**Branch:** `research/first-principles-denoiser-recovery`
**Base:** Stage 4 commit `38898c25a6406b86d8289e3ffe7197392db8dc52`
**Status:** Original findings are under correction-pass rerun. No weights were updated; no training or Stage 6 generation was launched.

## Normalization bugfix reproduction (in progress)

The original Stage 4/5 physical evaluations passed the already-denormalized decoder motion to `physical_nll()`, which denormalizes internally. The corrected contract is raw normalized AE output into `physical_nll()`, while world-space evaluation continues to use `decoded_normalized * std + mean`. The four affected call sites are corrected in this branch. The canonical human-rewrite training runner already follows the correct convention: it calls `ae.decode(...)` and passes that normalized result directly to `physical_nll()`; it is unchanged.

One real archived-panel motion (source `009433`, 96 valid frames) verified the path on an RTX A6000. The internal physical-likelihood world recovery and evaluator recovery differed by **0.0 m max**. The prior double-denormalized recovery differed from the correct motion by **2.34055 m max**. Corrected physical loss was finite (`-335.7233`) and the gradient to the latent was finite with norm `16.74365`. Reruns of the affected Stage 4/5 metrics are in progress; the original outputs are preserved under `/disk2/janine/physmard_ae_recovery/double_denorm_96de98c/`.

## Findings first

1. **The frozen denoiser attenuates injected corruption, but does not recover its source reliably.** With local episode masking, a paired clean-versus-corrupted input comparison retained about 15–34% of the autoencoder-reconstructed STICK support-velocity corruption at diffusion index 12. Both sustained drift and jitter were attenuated. The corrupted-input prediction still had higher STICK RMS than its matched clean-input prediction in every family and panel. Root-versus-relative-foot projections were noisy or showed mixed allocation, especially for root-originated drift.

2. **A clean reconstruction target supplies a source-correct latent direction, but that is largely a property of the loss formula.** The negative direct-x0 VLB gradient had cosine 1.0 with `z_clean - zhat` in the measured subspace, as expected from the quadratic Gaussian VLB. This does not establish source-correct recovery after decoding or through shared model parameters. When the corrupted latent was the reconstruction target, its gradient was less consistently aligned with the clean-recovery direction (archived mean cosine 0.71 at index 0 and 0.87 at indices 12–49).

3. **The physical gradient adds little source-correct direction at this frozen checkpoint.** After matching the training’s four-replica reduction, its norm was 0.0004–0.27 times the reconstruction gradient across selected indices 0–49 in the archived panel (0.0003–0.17 in the diagnostic panel). Its cosine with reconstruction and the clean-recovery direction was near zero, generally 0.01–0.03. The combined gradient remained close to reconstruction at lower-noise indices, then rotated farther away at the final high-noise index. It did not show a consistent opposing-gradient cosine.

4. **The velocity term dominates the physical gradient.** For the archived panel at index 0, its norm was 3.58 versus 0.27 for height, approximately 0.0003 for pitch, and zero for penetration in these predictions. At index 49 the corresponding velocity and height norms were 0.0043 and 0.0003. This is an observation on these panels, not a statement that the other terms are always inactive.

5. **The Stage 4 oracle control is the clearest recovery result:** adding the full physical likelihood to the known-clean reconstruction objective increased STICK speed and whole-body velocity error for all four corruption families in both panels. The source-bootstrap intervals excluded zero for both metrics. This frozen-AE result is not the diffusion VLB, but it argues against assuming that physical likelihood improves recovery when reconstruction already knows the clean source.

6. **The denoiser Jacobian rotates and attenuates a local physical correction.** In a small matched subset, direct decoded-latent steps reduced STICK support speed more than equal-RMS denoiser-mediated steps; at index 12, mean speeds were 0.0711 m/s at baseline, 0.0679 direct and 0.0703 through the denoiser Jacobian. The Jacobian/direct direction cosine averaged 0.39. The central finite-difference check differed from the JVP by 7% at index 12 and 38% at index 40, so the high-noise Jacobian result is only approximate. The measured collateral movement was small at the chosen 0.001 latent-RMS step.

7. **Contact conditioning is zero by construction at update 0.** The update-zero `physical_embed.weight` norm is exactly zero, and the localized STICK-to-SLIDE substitution produced exactly zero output difference. At update 100, output changes were tiny and inconsistent across A/B/C. At update 2000, one representative A/B motion showed a small support-speed change (~0.0014 m/s) from the contact substitution. This single-motion intervention is not enough to claim trained contact responsiveness or a difference between arms.

**Decision:** Stage 6 is justified as the next *isolation* experiment because this stage did not include the outer MAR generation trajectory or shared generator-parameter updates. The present evidence does not support launching training or claiming that physics improves recovery. Stage 6 should retain fixed weights and compare the same clean/corrupted inputs through the full MAR rollout before any parameter-update experiment.

## Stage 4 oracle-clean control

Reused the saved step-100 trajectories. Each corruption sign was averaged within source before a 10,000-resample source bootstrap. Values below are `oracle clean reconstruction + physics minus oracle clean reconstruction only`; positive means worse on both listed errors. Contact panels were kept separate.

| Panel | Corruption | STICK RMS Δ (m/s), 95% CI | Whole-body horizontal velocity RMSE Δ (m/s), 95% CI |
|---|---|---:|---:|
| Archived (31) | Foot drift | +0.00641 [0.00195, 0.01107] | +0.00235 [0.00120, 0.00374] |
| Archived (31) | Root drift | +0.02107 [0.01218, 0.03058] | +0.00388 [0.00225, 0.00584] |
| Archived (31) | Foot jitter | +0.02052 [0.01110, 0.03041] | +0.00369 [0.00236, 0.00515] |
| Archived (31) | Root jitter | +0.01912 [0.00975, 0.02881] | +0.00380 [0.00231, 0.00558] |
| Diagnostic (18) | Foot drift | +0.00525 [0.00149, 0.00925] | +0.00559 [0.00407, 0.00727] |
| Diagnostic (18) | Root drift | +0.01308 [0.00432, 0.02282] | +0.00627 [0.00439, 0.00823] |
| Diagnostic (18) | Foot jitter | +0.01196 [0.00398, 0.02085] | +0.00667 [0.00520, 0.00826] |
| Diagnostic (18) | Root jitter | +0.01109 [0.00326, 0.01982] | +0.00631 [0.00472, 0.00813] |

For archived foot drift, the physical term also increased root trajectory RMSE by 0.00377 m [0.00133, 0.00674], root-relative joint-velocity error by 0.000109 m/s [0.000063, 0.000160], and maximum outside-episode excursion by 0.00731 m [0.00089, 0.01496]. Complete source-level values for every metric and family are in `results/stage4_oracle_paired.csv`.

## Frozen denoiser: inputs, contexts and results

The full update-zero run included 31 archived-assignment sources and 18 diagnostic-Viterbi sources, clean plus both signs of foot/root drift and jitter, three matched Gaussian noise draws, and diffusion indices `0, 1, 4, 12, 24, 40, 49`. The 50-step training schedule was verified from the diffusion factory; indices were selected across its full noise range rather than treating the 50-step sampler as the training schedule. The paired source bootstrap averages signs and draws within source. The panels overlap in source membership and are not pooled.

Local-mask STICK RMS excess is the corrupted-input denoiser output minus its matched clean-input output. The retention projection is the decoded output-pair support-velocity change projected onto the corresponding AE-only corruption change; 0 means no retained component and 1 means equal projection. It is not a probability and can be unstable for a root/relative component whose AE-only reference is near zero.

| Panel | Corruption | STICK excess at t=0 (m/s) | STICK excess at t=12 (m/s), 95% CI | AE corruption projection retained at t=12, 95% CI |
|---|---|---:|---:|---:|
| Archived | Foot drift | +0.0716 | +0.0256 [0.0190, 0.0325] | 0.282 [0.247, 0.318] |
| Archived | Root drift | +0.0578 | +0.0085 [0.0058, 0.0114] | 0.145 [0.114, 0.177] |
| Archived | Foot jitter | +0.0124 | +0.0064 [0.0045, 0.0084] | 0.209 [0.179, 0.239] |
| Archived | Root jitter | +0.0230 | +0.0141 [0.0104, 0.0180] | 0.191 [0.154, 0.230] |
| Diagnostic | Foot drift | +0.0809 | +0.0212 [0.0162, 0.0268] | 0.338 [0.288, 0.385] |
| Diagnostic | Root drift | +0.0646 | +0.0066 [0.0033, 0.0103] | 0.171 [0.123, 0.222] |
| Diagnostic | Foot jitter | +0.0108 | +0.0027 [0.0013, 0.0043] | 0.172 [0.135, 0.211] |
| Diagnostic | Root jitter | +0.0224 | +0.0083 [0.0051, 0.0116] | 0.185 [0.142, 0.232] |

At t=12, paired whole-body horizontal velocity error increased by 0.00010–0.00167 m/s in the archived panel and 0.00013–0.00171 m/s in the diagnostic panel, depending on corruption; the bootstrap intervals are in `stage5_natural_aggregate.csv`. Those small increments coexist with substantial attenuation of the injected support error. Attenuation cannot be equated with successful source recovery: for root drift the archived root and relative-foot retained projections were 0.212 [0.173, 0.252] and 0.194 [0.074, 0.312], rather than a clear root-only correction. Foot-drift root projections were unstable because the corresponding AE-only root change was often near zero.

Context checks used full mask, local episode mask, a native cosine-schedule mask conditioned on predicting the target episode, and clean oracle surrounding context. The conditional training-mask result is not an unconditional training-mask sample. Context changed gradient magnitude ratios more than gradient direction: in the archived foot-drift subset at t=49, physics/reconstruction norm ratios were 0.039 full-mask, 0.127 training-mask, 0.327 local-mask and 0.344 oracle-context; reconstruction/physics cosine stayed between 0.024 and 0.045. Oracle surrounding context did not make the physical gradient strongly source-aligned.

## VLB and gradient details

The project diffusion factory uses 50 cosine training steps, `START_X`, fixed-small variance and `RESCALED_KL`. `DiffMLPs_DDPM.forward` multiplies the bits-per-dimension VLB by `ln(2) * 512`; `RESCALED_KL` multiplies by 50. Index 0 follows the library’s decoder-NLL branch, not the KL branch. The diagnostic wrapper supplied `x_t` from a separately chosen clean/corrupt source and called the existing `_vb_terms_bpd`; when source and target were identical it matched `training_losses` exactly (maximum reported loss discrepancy 0, with matching `pred_xstart`).

The clean-target reconstruction loss for selected tokens was reduced as the runner does: sum over predicted tokens, then divide by `diffmlps_batch_mul=4`. The physical loss and each physical component were also divided by four for the one-replica diagnostic, matching the runner’s mean over four repeated generated predictions. The raw unscaled physical NLL is retained separately in the per-source CSV. The fixed physical variance is the clipped posterior variance at the same diffusion index, with `c_PIDM=0.0003890523122530724`; the likelihood scale is `sigma_obs * sqrt(posterior_variance / c_PIDM)`. The index-zero clipped variance is 0.001187, so the physical term does not divide by zero.

The measured archived-panel `||g_phys|| / ||g_rec||` means were 0.0004 at t=0, 0.0126 at t=12, 0.0703 at t=40 and 0.2718 at t=49. The diagnostic-panel values were 0.0003, 0.0084, 0.0449 and 0.1740. Paired source-bootstrap intervals are in `stage5_gradient_aggregate.csv`. `-g_rec` versus the clean latent recovery vector had cosine 1.0, algebraically expected for this direct predicted-x0 Gaussian VLB. Physics/reconstruction cosines were near zero and their confidence intervals usually crossed zero. The combined clean-target gradient cosine with that recovery vector was 0.9999 at t=12 and 0.9598 [0.9459, 0.9719] at t=49 in the archived panel. This is a small rotation, not evidence of an opposing-gradient event.

For the corrupted-target case, the script also reports the reconstruction-gradient norm and its alignment with clean recovery, but that target explicitly treats the injected corruption as valid. These numbers must not be read as a source-correct training objective. Component norms and alignments are available for velocity, height, pitch and penetration in the gradient CSV.

## Denoiser Jacobian and trained contact checkpoints

The VJP/JVP subset uses eight source motions across the two panels, all four corruption families, and t=12/40. Both direct decoded-latent and denoiser-mediated perturbations were normalized to 0.001 latent RMS before comparing decoded motion. Mean t=12 target STICK speeds were 0.0711 m/s baseline, 0.0679 direct-gradient and 0.0703 after the denoiser Jacobian. Mean body horizontal velocity changes from baseline were 0.00075 m/s direct and 0.00046 m/s mediated; outside-episode maximum excursions were 0.00133 m and 0.00099 m. This small subset suggests the denoiser Jacobian attenuates both the targeted correction and collateral movement. At t=40, finite-difference relative error rose to 0.38, so high-noise directional conclusions remain uncertain. Full values are in `stage5_jvp.csv`.

A single matched STICK-to-SLIDE same-region intervention used the first archived source, same text, mask, noise, and t=12. Raw update-zero output was invariant to the changed contact plan (latent delta exactly zero). Update-100 A/B/C contact projection norms were 0.0904, 0.0912 and 0.0837; target support-speed changes were +0.000153, -0.000116 and +0.000001 m/s. Update-2000 A/B norms were 0.851 and 0.884, with target support-speed changes +0.00140 and +0.00145 m/s. These are one-motion diagnostics and do not establish statistical contact responsiveness. Checkpoint SHA-256 values and absolute paths are in `stage5_contact_projection.csv`.

The refreshed update-100 natural-denoising subset used four sources per panel and one matched noise draw. Averaged across indices 0, 12, 24, 40 and 49, archived-panel STICK excess (corrupt-input minus matched clean-input output) for foot drift / root drift / foot jitter / root jitter was 0.0413 / 0.0145 / 0.0120 / 0.0190 m/s for A, 0.0417 / 0.0145 / 0.0121 / 0.0190 for B, and 0.0414 / 0.0142 / 0.0120 / 0.0189 for C. The max arm-to-arm spread was 0.0004 m/s in this subset. This is consistent with little checkpoint-dependent change in the natural denoising response by update 100; the four-source subset is descriptive, not an inferential comparison.

## Provenance and reproduction

- Raw update-zero common initializer: `/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt`, SHA-256 `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec` (verified).
- Native AE: `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`, SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- Mean/Std: SHA-256 `b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c` / `3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704`.
- Motion inputs remain on server at `/disk2/janine/physmard_ae_recovery/input/recorded_panel_64.npz` and `obs_recorded.npz`. Captions use the first text entry per motion ID from HumanML3D `texts/`; the model’s frozen text encoder is CLIP ViT-B/32.
- Mean support geometry comes from `load_support_geometry()`. Archived assignments are `states_ind`; the second panel uses the Stage 4 per-foot Viterbi diagnostic. Neither panel is independent annotated ground truth.
- Calibrated physical scales reused from Stage 4: air-height mean/SD `0.12672114/0.07805517 m`, contact-height SD `0.02028762 m`, flat-pitch SD `0.09402442 rad`, other-pitch mean/SD `-0.56346393/0.32256323 rad`, and stick/slide/free speed SD `0.03264350/0.20922278/0.63807964 m/s`. The archived input blobs at the cited source commit were `cebdcc4d7c7d8fd646ec7ac848634015c484e4d2` and `c5114cea693cc9458f03e339912c6bdc4aec4137`; Stage 4 verified the server copies’ ordering, source IDs and lengths.
- GPU: project Python environment `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`; RTX A6000. Model, AE, text encoder and likelihood parameters were frozen; no optimizer was created.

Reproduction commands from repository root:

```bash
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_oracle_followup.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:0 --sources-per-panel 31 --draws 3
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:1 --sources-per-panel 8 --draws 1 --grad-all-contexts --out research/first-principles-denoiser-recovery/results/context_gradient_subset
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_jvp.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_contact_projection.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/summarize_stage5.py
```

All scripts and compact numerical outputs are under this research directory. No model weights or private motion arrays are included.

## Decision questions and evidence status

| Question | Conclusion | Status |
|---|---|---|
| 1. Does the denoiser naturally recover slipping? | It attenuates the corruption response; retained source projection is not zero, and source allocation is not reliably recovered. | Directly demonstrated on these controlled panels. |
| 2. Drift versus jitter? | Both are attenuated; the measured differences are modest and do not establish selective jitter removal. | Directly measured; practical selectivity unsupported. |
| 3. Does clean-target reconstruction recover root/foot allocation? | The latent output gradient points to the clean latent by construction; decoded root/relative-foot allocation remains mixed or uncertain. | Latent direction demonstrated; physical allocation unresolved. |
| 4. Does VLB add corrective information beyond Stage 4 proximity? | It contains a clean-target latent direction; no evidence here that it gives better decoded recovery than Stage 4 proximity. | Supported only in latent space; decoded benefit unsupported. |
| 5–6. Does physics help, or hurt when target is clean? | The Stage 4 oracle comparison shows worse STICK and whole-body errors; Stage 5 gradients are mostly orthogonal and slightly rotate away from recovery at high noise. | Worsening directly demonstrated in Stage 4; Stage 5 mechanism supported, not a parameter-update result. |
| 7–8. Where does conflict occur and which term dominates? | Relative physical influence rises with diffusion index; measured cosine is near zero rather than consistently negative. Velocity dominates these gradients. | Directly measured at selected indices. |
| 9. Does denoiser Jacobian redistribute corrections? | It rotates and attenuates the small physical direction; measured collateral deltas are small. Higher-noise finite-difference agreement is weak. | Supported but inconclusive. |
| 10. Does MAR context improve source attribution? | Oracle context did not materially align the physical gradient; source-level natural response differences were small. | No evidence of a clear improvement. |
| 11. Does learned contact conditioning change direction? | Update 0 is invariant; update 100 effects are tiny; one update-2000 intervention is nonzero but not generalizable. | Unresolved beyond a single matched motion. |
| 12. Are failures present before parameter sharing? | Some attenuation and near-orthogonal physics gradients are present at frozen denoising. This does not establish the cause of generator-wide suppression. | Frozen behavior demonstrated; causal attribution unresolved. |
| 13. Is the physical objective redundant/beneficial/destructive? | With known clean reference in Stage 4 it worsened recovery; on naturally corrupted inputs its utility remains uncertain. | Condition-dependent; broader claim unsupported. |
| 14. Is Stage 6 justified? | Yes, as a fixed-weight isolation of the outer MAR trajectory, not as a training recommendation. | Recommended next experiment. |

Limitations: diffusion indices were sampled at seven representative points, not all 50; trained-checkpoint natural comparisons use four sources per panel and one noise draw; the four-context gradient comparison uses eight sources per panel; the JVP subset uses eight sources; the contact intervention uses one motion. No free-generation quality metrics or learned contact-prior inference were evaluated. These diagnostics do not establish the cause of generator-parameter suppression.
