# Mature initialization continuation: interim report

## Setup and checks

The isolated branch is based on `research/human-rewrite-gradient-conflict` at `96993b5`. The recovered `z0u_A_control/model/latest.tar` is the reconstruction-only EMA at update 12,000. The new optional initialization path checks tensor names and shapes before copying all 160 common non-CLIP tensors. It permits exactly seven source-only `contact_adapter.*` tensors and one target-only current `DiffMLPs.net.physical_embed.weight`; that current projection is set to zero before EMA is copied. There are no shape mismatches. The current implementation’s direct-x0 VLB, physical likelihood, posterior/prior separation, conditioning, masks and gradient path were left intact.

The canonical HumanML3D training/AE statistics are used for AE inputs and `physical_nll`. The previously used temporary statistics differ by up to 0.02759 in mean and 0.0007455 in standard deviation. A numeric round-trip through canonical normalized RIC, native RIC, then evaluator normalization is accurate to 4.8e-7. The frozen AE reconstruction on a preflight batch has 3.90% relative RIC RMSE (it is a lossy AE, so this is not a coordinate identity test). A physical-likelihood backward pass gave a finite gradient of norm 19.35 on the zero-initialized physical projection; AE parameters had no gradients.

The project environment sees four RTX A6000s and CUDA 12.1. A and B run on GPUs 0 and 1, while fixed-panel quality evaluation uses GPUs 2 and 3. Both start from identical weights and seed 3407, and all 402 completed training updates checked at this report revision have matching selected-motion, mask/timestep and diffusion RNG hashes. Raw and EMA states plus optimizer state are saved at updates 0, 100, 500, 1,000, 2,000 and 5,000 on `/disk2`; large checkpoint files are intentionally excluded from Git. The exact arm configurations and file hashes are versioned in `configs/`.

## Initial quality (update 0)

The existing evaluator scored the same 256 length-stratified HumanML3D test motions with CFG 1, 18 MAR iterations and 50 DDPM steps. Reconstruction-only and physics arms are bit-identical at initialization:

| Metric | A and B |
|---|---:|
| FID | 1.2515 |
| Diversity | 8.5471 |
| R-Precision top 1 / 2 / 3 | 0.3086 / 0.4844 / 0.5898 |
| Matching score | 4.4763 |
| CLIP score | 0.5166 |

This confirms the transfer retains the same generator output for the two arms under the current inference path. It is not yet a comparison to the historical generator under matched CFG: the historical published panel used a different inference configuration and evaluation panel.

## Early physical panel

The nine paired prompts cover forward walking, running, turning, waving, jumping, dancing, backward walking, lateral sliding and standing still. At update 0 the generated arrays, prior contact states and geometry match exactly. Mean values across the nine motions are: persistent sticking speed 31.26 cm/s, mean net displacement over a sticking interval 22.20 cm, penetration 0.95 cm, airborne ankle/toe speed 1.05 m/s, root travel 1.95 m, root-relative joint speed 0.228 m/s and root-relative joint ROM 0.246 m.

At update 100, the physics arm has 1.6% lower sticking speed, 1.2% lower root travel, 1.3% lower airborne ankle/toe speed, 1.2% lower root-relative joint speed, and 1.2% lower root-relative ROM than A. Across the nine prompts, paired 95% bootstrap intervals at update 100 exclude zero for these small changes: sticking speed is −0.51 cm/s [−0.97, −0.17], root travel −0.024 m [−0.048, −0.008], sustained root speed −0.0039 m/s [−0.0072, −0.0015], high-frequency root velocity RMS −0.00033 m/s [−0.00059, −0.00010], and root-relative ROM −0.0031 m [−0.0067, −0.0004]. These intervals are across only nine fixed prompt cases, not a population sample. So far both sustained and high-frequency movement decrease slightly alongside sticking speed; this does not yet establish a useful physical gain or meaningful motion suppression. On the fixed 256-motion quality panel at update 100, A/B FID is 1.2515/1.2511, R-Precision top-1/2/3 is identical at 0.3047/0.4844/0.5898, and CLIP score is 0.51658/0.51657. These tiny differences show no early quality separation. Paired prompt bootstrap results are available for updates 0 and 100; later milestones remain in progress.

## Ground-truth movement context

The held-out HumanML3D test split contains 4,384 motions. Across the split, median root speed is 0.208 m/s (5th–95th percentile 0.013–0.963), median root-relative joint speed is 0.238 m/s (0.052–0.620), and median root-relative joint ROM is 0.296 m (0.077–0.601). Caption-keyword groups provide an action reference: walking median root speed 0.526 m/s, running 0.788 m/s, jumping 0.218 m/s, dancing 0.332 m/s, and stationary 0.113 m/s. Per-prompt generated values against the matching keyword-group median and 5th–95th percentile are in `results/action_reference_comparison.csv`. The generated prompts are compared to these broad group distributions; the groups are not paired individual mocap examples.

## Matched generated-motion animations

Update-100 side-by-side videos use the actual diffusion-generated world-joint arrays, the same prompt/seed, synchronized 10 fps playback, identical camera bounds, a full-body X/Y view, and a close-up X/Z foot view. The close-up connects each ankle to its toe and marks ankles with circles and toes with triangles. Both GIF and MP4 versions are in `results/videos/` for walking, running, jumping, dancing, and stationary prompts.

## Numerical failure and gradient fix

The first physics run raised `ValueError: valid ankle and toe coordinates must be finite` in `physical_nll -> foot_measurements -> foot_frame` at update 478. The deterministic replay found the corruption one step earlier: all 160 trainable gradients were nonfinite before optimizer update 477. A component breakdown isolated it to the flat-pitch term; reconstruction, contact height, sticking velocity and penetration gradients were finite. An exactly vertical airborne foot had `direction_y=-1` on a frame excluded from the pitch likelihood, but `asin(direction_y)` was still evaluated there. Its undefined derivative contaminated the masked pitch gradient.

The minimal fix passes the valid flat-contact mask into pitch calculation and substitutes zero for the angle input before `asin` on excluded frames. This preserves the active flat-pitch likelihood. On the exact captured update-477 batch, the reconstruction and all four physical component values, plus their sum, match the pre-fix forward values exactly. Every component and total gradient is now finite. The physics run resumed from its preserved pre-update-477 model, EMA and optimizer state (update 476); the resumed update-477 batch and timestep hashes match the failing batch exactly. No loss weights, optimizer settings, clipping or data order changed. Detailed evidence is in `results/GRADIENT_FAILURE_AND_FIX.json`.

## Current status and next work

The reconstruction-only arm has passed update 500. The physics arm has resumed from update 476 with the masked-pitch derivative fix; it has passed update 477 and is continuing. Update 100 has been saved and evaluated with the generated-motion audit. The fixed-panel evaluator is queued for all remaining milestones. The completed campaign will add paired confidence intervals, per-prompt results, ground-truth movement distributions, synchronized A/B full-body and ankle-to-toe animations for walk/run/jump/dance/stationary prompts, and conclusions only after update 5,000.
