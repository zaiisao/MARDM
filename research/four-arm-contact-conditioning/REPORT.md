# Four-arm contact conditioning and paired supervision

## Status

**Milestone 3 (update 1,000) is complete; final continuation to update 2,000 is running.** The isolated branch is based on `origin/human-rewrite` commit `11bee9a`. The 32-source Stage 6 panel was generated for all arms at updates 500 and 1,000 with both fixed seeds. Compact summaries and fixed-draw gradient diagnostics are committed under `results/step_0500/` and `results/step_1000/`; generated arrays and full logs remain external.

The elevated environment reports four NVIDIA RTX A6000 GPUs. PyTorch 2.2.0 in `/home/sogang/mnt/db_2/anaconda3/envs/MARDM` sees all four. The preflight used GPU 0; the four training arms are assigned one GPU each after rechecking utilization.

## Historical reuse review

- `origin/research/direct-denoiser-contact-conditioning` (`726b9e14`): the direct denoiser contact projection is zero initialized and trained with the backbone frozen. Its MAR-side module uses aligned local cross-attention over ordered contact tokens and also adds geometry attention. Its paired objective predicts clean-latent differences for locally retimed pairs with shared noise and diffusion times. The historical MSE coefficient was `0.17222657`.
- `origin/research/direct-only-contact-conditioning-training` (`ac6da9ce`): provides the direct-only training comparison and matched use of the screened pair pool. This run keeps its 117-source pool and paired reduction, but calibrates against the current VLB rather than carrying over its MSE scale.
- `origin/research/mardm-parameterization-continuation-stability` (`d6f93048`): corrected per-foot evaluation found inconclusive sticking changes and stronger airborne movement in the historical dual candidate. That candidate retained geometry attention and used paired supervision, so it does not isolate either factor here.
- `origin/research/mature-human-rewrite-continuation` (`b78a1370`): supplies the current HumanML3D normalization, mature generator and corrected evaluation conventions. This run uses the requested common update-zero generator checkpoint and current posterior/prior.
- `origin/research/first-principles-mar-recovery` (`6a7531bc`): supplies the localized intervention panel and Stage 6 response definitions.
- `origin/research/component-repair-loop` (`d7d67406`): its shared-head candidate is historical evidence only; no shared-head arm is included.
- `origin/research/contact-conditioning-loss-isolation` (`5b99b9b5`): its MSE/VLB comparison is context only; the current VLB is retained for every arm.

The new MAR pathway is narrower than the historical one: it adds no MAR geometry path. It preserves left/right identity and all four ordered frame states, uses aligned local attention over the same and adjacent latent tokens, and shares one residual module across the MAR blocks. Only its final residual projection is zero initialized. All existing MAR and diffusion backbone weights remain frozen.

## Four arms

| Arm | Direct physical projection | MAR contact residual | Reconstruction | Paired difference |
|---|---|---|---|---|
| A | yes | no | current VLB | no |
| B | yes | yes | current VLB | no |
| C | yes | no | current VLB | yes |
| D | yes | yes | current VLB | yes |

All arms start from the same checkpoint. The direct projection `DiffMLPs.net.physical_embed.weight` has shape `[1792,68]` and is exactly zero at update 0. A/C each train 121,856 parameters. B/D each train 5,802,432 parameters, including the same direct projection plus 5,680,576 MAR-residual parameters. The added capacity is a known architectural difference.

## Initialization and preflight

`initialization_manifest.json` records the expected and observed generator hash, AE, separate posterior and deployment-prior hashes, canonical mean/std, training split and 32-source panel. The prescribed generator, AE and Stage 6 panel hashes match the requested values. The 117 accepted paired source IDs all occur in `HumanML3D/train.txt`; none occur in `test.txt`.

The GPU preflight passed:

- Update-zero MAR residual output is zero; clean prediction parity is exact (`max abs = 0`).
- Native generation parity passed with 18 MAR reveal iterations, the native 50-step token sampler, CFG 1 and temperature 1 (`max abs = 0`).
- Changing padded contact values leaves valid-token outputs unchanged (`max abs = 0`).
- Direct projection, MAR output projection, and the warmed internal MAR encoder all receive finite nonzero gradients.
- The historical paired cache loads with aligned targets and produces a finite paired loss and nonzero direct-projection gradient.
- The preflight’s temporary warm-up was restored; no model state was saved.

## Paired coefficient calibration

The eight calibration draws use training data only and the common update-zero direct projection. Each row records current reconstruction VLB and paired-loss gradient norms in `calibration.json`. The calibrated shared coefficient is **283,229.2712**, the median of the eight native-to-paired direct-projection gradient-norm ratios (range 58,220.37 to 532,346.00). The historical `0.17222657` coefficient was calibrated for MSE and is not reused. Both gradients were finite and nonzero, so calibration was not degenerate. The large numeric coefficient reflects the current VLB and paired-loss reductions; it is a calibrated auxiliary-objective weight, not an ELBO coefficient. C and D use this same fixed value.

## Training protocol

The exact settings and commands are in `README.md` and `run.py`. Training uses the current native direct-x0 diffusion schedule and `MARDM.forward_loss` VLB. Physical likelihood is bypassed entirely. Only the direct projection (all arms) and MAR residual (B/D) are trainable. AdamW uses learning rate `0.001`, betas `(0.9,0.999)`, zero weight decay, global gradient clipping `1.0`, and 2,000 updates per arm. Checkpoints are update 0, 100, 500, 1,000 and 2,000; raw trainable weights are primary.

Each arm uses the same deterministic native source permutation and per-update data/forward seed. The paired stream has its own deterministic RNG so its extra work cannot shift later native examples or masks. C and D use the same pair IDs, masks, timesteps and noise. Frozen AE, text encoder, posterior and deployment prior are identical across arms.

## Intermediate results (updates 500 and 1,000)

At update 500, the 19 stick-to-slide sources show a positive target-support horizontal speed change in each arm. Means (m/s) are A `0.147`, B `0.137`, C `0.275`, D `0.143`. The paired-without-MAR contrast (C−A) is `+0.127` (source-cluster bootstrap 95% CI `+0.002` to `+0.240`); the MAR-with-pair contrast (D−C) is `−0.132` (CI `−0.214` to `−0.065`). The paired-with-MAR arm D is close to A (`+0.005` mean difference). This is an interim endpoint on one fixed panel and two generation seeds, not a final claim. Other transition direction and secondary metrics remain in the generated CSVs.

At update 1,000, stick-to-slide target-support speed changes remain positive (A `0.173`, B `0.159`, C `0.200`, D `0.144` m/s). All four source-cluster bootstrap intervals are above zero. Factorial contrasts are now small and inconclusive: paired-without-MAR C−A `+0.027` (95% CI `−0.131` to `+0.160`); MAR-with-pair D−C `−0.057` (`−0.147` to `+0.038`); interaction `−0.043` (`−0.155` to `+0.078`). For slide-to-stick, target-support changes are negative in all arms, with C and D more negative on average; this endpoint also requires final corrected per-foot and quality context. The five fixed-draw gradient diagnostics are finite at this checkpoint, including nonzero paired gradients and nonzero MAR native/paired gradients for B and D.

The update-1,000 interpretation was provisional; the final corrected per-foot and quality results follow below. The single matched training seed remains an explicit limitation.

## Final results at update 2,000

All four arms completed 2,000 updates from the shared update-zero checkpoint. Each used an RTX A6000 and the same optimizer/stream configuration. All 2,000 updates in every arm exceeded the global gradient-clip threshold of 1.0. The exact checkpoint hashes, milestone snapshots, per-step log summary and elapsed time are in `results/training_summary.json`; full JSONL logs and checkpoint files remain under `/disk2/janine/mardm_four_arm_contact_conditioning/`.

The localized Stage 6 panel has 19 stick-to-slide and 13 slide-to-stick sources, with two generation seeds averaged within source. Results are source-cluster bootstrap intervals. For stick-to-slide target-support horizontal speed change (localized minus original), final arm means are A `+0.183`, B `+0.167`, C `+0.179`, D `+0.153` m/s. The MAR effect without paired supervision (B−A) is `−0.016` (`95% CI −0.031 to −0.003`), which suppresses the expected slide response. The paired effect without MAR (C−A) is `−0.004` (`−0.183 to +0.133`), and the interaction is also inconclusive.

For slide-to-stick, the target-support change is A `−0.101`, B `−0.142`, C `−0.200`, D `−0.140` m/s. Paired supervision without MAR (C−A) is `−0.100` (`−0.193 to −0.022`), a larger reduction in target support motion. With MAR, D−B is `+0.003` (`−0.040 to +0.041`); the interaction is `+0.102` (`+0.011 to +0.208`), so MAR removes most of the paired-only response. Removing source index 67 leaves C−A at `−0.101` (`−0.197 to −0.016`) and the interaction at `+0.121` (`+0.030 to +0.229`). These intervention effects do not establish a quality-preserving benefit.

On the matched 256-motion prescribed-state audit, B reduces root-relative sticking support speed compared with A by `0.0245 m/s` on the left (`95% CI −0.0332 to −0.0167`) and `0.0249 m/s` on the right (`−0.0346 to −0.0168`). This remains after subtracting root motion, so the whole-body speed decrease does not explain all of it. B also lowers root speed from `0.269` to `0.250 m/s` and lowers root-relative airborne support speed from `0.654` to `0.617 m/s` on the left and `0.635` to `0.616 m/s` on the right. AIR movement is therefore not improved toward the matched recorded reference (`0.695` and `0.628 m/s`, respectively). Prescribed STICK support points within 4 cm of the ground are `92.9%/93.2%` for A and `93.4%/93.4%` for B, but the share below ground increases from `58.6%/60.4%` to `63.0%/61.1%`; mean penetration depth stays near 6 mm. Both feet change similarly; the result does not show stronger lateral localization. Target-foot response exceeds opposite-foot response for 63% of B stick-to-slide sources and 77% of B slide-to-stick sources, but this is not a clear gain over A. Root speed also changes during localized edits, particularly for stick-to-slide.

The 256-motion semantic quality pass uses identical length-stratified HumanML3D test prompts, fixed seed 58021, contact-prior generation, CFG 1, 18 MAR iterations and 50 diffusion steps. Update-zero A and final A are close: FID `1.982` versus `2.044`, top-1 R-Precision `0.313` versus `0.293`, and CLIP alignment `0.515` versus `0.503`. At update 2,000:

| Arm | FID ↓ | R-Precision top 1 ↑ | Top 2 ↑ | Top 3 ↑ | Matching distance ↓ | CLIP ↑ |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.044 | 0.293 | 0.449 | 0.582 | 4.371 | 0.503 |
| B | 2.714 | 0.285 | 0.426 | 0.570 | 4.501 | 0.494 |
| C | 28.525 | 0.156 | 0.246 | 0.324 | 7.016 | 0.259 |
| D | 3.791 | 0.309 | 0.430 | 0.535 | 4.757 | 0.491 |

The 256-motion FID is exploratory and has no independent training-seed replication. C’s quality collapse is accompanied by large movement changes: root travel is `3.974 m` versus A’s `1.668 m`; both feet’s prescribed sticking root-relative support speeds are about `0.82–0.84 m/s` versus A’s `0.31–0.32 m/s`. D avoids that collapse but does not beat A on overall quality, sticking support speed or the localized response. B is the only arm with a modest reduction in root-relative prescribed sticking speed while keeping quality near the baseline, though its FID and text alignment are slightly worse than A and its AIR movement is also lower.

## Conclusions and recommendation

| Question | Conclusion | Evidence |
|---|---|---|
| Does MAR help independently of paired supervision? | **Supported but incomplete** | B lowers per-foot root-relative sticking support speed; it also lowers AIR movement and modestly worsens quality. Its localized stick-to-slide response is smaller than A. |
| Does paired supervision help direct-only? | **Contradicted as a quality-preserving choice** | C strengthens slide-to-stick response but causes a large movement and semantic-quality collapse. |
| Is the combination better than either factor alone? | **Contradicted** | D avoids C’s collapse but has no reliable combined response benefit and is worse than A/B on several quality measures. |
| Does dual conditioning improve prescribed sticking or only AIR movement? | **Supported but incomplete** | B lowers actual prescribed sticking support speed, including root-relative speed; it also lowers AIR movement rather than moving it toward the recorded reference. |
| Does paired supervision strengthen slide-to-stick? | **Supported but incomplete** | C−A is `−0.100 m/s` with a source-bootstrap interval below zero, but the C quality collapse makes it unsuitable as a standalone candidate. |
| Does either intervention improve foot-specific localization? | **Inconclusive** | Target response usually exceeds opposite-foot response, but neither factor improves that pattern consistently over A. |
| Are opposite-foot changes explained by shared root motion? | **Supported but incomplete** | Root speed changes with intervention; root-relative metrics retain a contact-specific effect for B, while opposite-foot movement is smaller than target movement on most sources. |
| Are results robust to removing index 67? | **Demonstrated for the main response direction** | The paired-only slide-to-stick effect and positive interaction remain; stick-to-slide contrasts stay inconclusive. |
| Do effects survive stochastic generation? | **Supported but incomplete** | Effects appear in two-seed native sampler outputs, but there is one training seed. |
| Is there meaningful quality degradation? | **Demonstrated for C; supported but incomplete for B/D** | C collapses semantic metrics and increases movement. B and D show smaller exploratory quality declines than A. Penetration, prescribed grounded fraction and full per-foot rows are in the committed CSV. |
| Does historical dual-conditioning advantage transfer? | **Inconclusive** | B shows a modest sticking-speed effect, but not an AIR gain or robust localized response advantage. |
| What should carry into later research? | **B is the best further research candidate; no production candidate is validated** | It is the simplest tested arm with lower root-relative sticking speed and much better quality than C. Its whole-body and AIR reductions need further replication and quality review. |

Recommendation: **B — restore MAR-side conditioning without paired supervision for follow-up research only.** Do not treat it as production validated. The study has one matched training initialization, all updates were gradient-clipped, and its 256-motion quality results are exploratory.

Compact corrected per-foot rows, factorial summaries, quality JSON and plots are in `results/quality/` and `results/plots/`. Full generated arrays are external under `/disk2/janine/mardm_four_arm_contact_conditioning/results/quality/`; their hashes are in `results/training_summary.json`. The intervention arrays and logs remain external. Relative to `origin/human-rewrite`, `models/MARDM.py` changes by 82 additions and 5 removals; `utils/eval_utils.py` adds the optional capture callback (5 additions, 1 removal). Research-only scripts and data products are separate.

![Per-foot support speed during prescribed sticking and AIR](results/plots/prescribed_support_and_air.png)

![Final FID and top-1 R-Precision](results/plots/quality_fid_rprecision.png)

![Localized target-foot response by transition](results/plots/localized_target_response.png)
