# Four-arm contact conditioning and paired supervision

## Status

**Milestone 1 is complete; milestone 2 is running.** The isolated branch is based on `origin/human-rewrite` commit `11bee9a`. Checkpoint and data hashes are in `initialization_manifest.json`; calibration and preflight values are in `calibration.json` and `preflight.json`. Arms A–D are running toward update 500 on separate GPUs. No endpoint or intervention results are available yet. The four arms remain the only planned runs.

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

## Results still pending

Milestones 2–4 have not run. This report will be extended with matched training diagnostics, localized contact intervention outcomes, corrected per-foot physics, HumanML3D quality, source-cluster bootstrap factorial contrasts, sensitivity analyses and the final recommendation. The single matched training seed will remain an explicit limitation.
