# Intrinsic Motion67 physical-likelihood campaign

## Status and scope

This is an interim research report. The matched four-arm experiment is still running on the research server under `/disk2/janine/sogang_intrinsic_physics_overnight_20261224/runs_v4`. Large model/optimizer checkpoints remain on that server and are intentionally not in Git. This branch does not modify the production pipeline.

Sources: intrinsic representation and AE from `research/motion67-intrinsic-ae@8aa2e1f`; historical matched training design from `research/human-rewrite-gradient-conflict@96993b5`. AE checkpoint SHA-256 is `07db6c29a90b9868450aeaed4164f74e623e62b312c1eaa2f9babb436b04dbf2`. Diffusion initial generator hash is `e2b5ee457843d32af2929080557b4179606e6bbbb49376122eacdb512180a9d7`. All arms use seed 3407, batch 64, same first-update inputs and independent A6000 GPUs. The three physics arms matched data, indices and timestep hashes through the shared update-100 checkpoint; update-100 generation contact states and geometry also match exactly.

## Integration checks

The intrinsic encoder receives unnormalized native RIC cropped at each true length; per-clip terminal normalization precedes AE encoding. The frozen AE decoder remains differentiable into the generator. Physical likelihood evaluates actual constrained world joints from `candidate.world`, not intrinsic coordinates as RIC and not `raw=True`. Preflight passed representation round trip, all 21 fixed bone lengths (maximum error about 5.1e-6 mm), root-only perturbation/foot velocity separation (2.2e-16 numerical difference), native-RIC versus world-space physical-component parity, and finite nonzero physical gradients into latent outputs.

## Reachability diagnosis

The supplied audit replayed 128 primary and 45 secondary AE clips. There were 24 motions (18 primary, 6 secondary) with over 5 cm maximum pelvis correction; no ankle-span cap activated. On the primary panel, horizontal/vertical root-velocity RMSE in cm/s was 4.469/1.454 for the proposed pelvis, 4.596/1.520 after temporal filtering, and 5.363/3.649 after reach projection. For the >5 cm subset, these were 13.32/3.21, 14.21/3.67, and 19.16/15.45. Replacing predicted pelvis with reference pelvis reduced error much more than replacing ankles, which localizes the large disagreements to pelvis prediction/projection in this diagnostic (not a causal proof). Mean pad penetration was already present before geometric rendering: 6.39 mm primary, 6.14 mm secondary.

## Matched diffusion, update 100

All four raw-weight checkpoints and both generation panels are available. The historical panel is eight prompts; the expanded panel has 32 prompts. Metrics use matched generated contact states/geometry, CFG 1, 18 MAR iterations, and paired prompt bootstrap intervals (10,000 resamples). The interval unit is the prompt and does not represent training-seed uncertainty.

On the eight-prompt panel, mean relative changes versus reconstruction-only control were:

| c_PIDM | planted sticking speed | root travel | swing-foot speed | whole-body speed |
|---:|---:|---:|---:|---:|
| 0.0001 | -0.02% | -0.01% | -0.01% | -0.01% |
| 0.001 | -0.17% | -0.14% | -0.20% | -0.08% |
| 0.01 | -1.70% | -1.36% | -2.05% | -0.86% |

These are very small early changes. At update 100 the stronger setting reduces sticking speed and locomotion/swing together; it does not yet show a selective anti-slip effect. Penetration changes are noisy and small on eight prompts. Consult `results/update100/paired_prompt_differences.csv` for absolute values, paired differences and intervals, and `per_prompt.csv` for individual motions. The 32-prompt results are stored separately in the four panel JSON files and merged per-prompt table.

The matched generator artifacts are rendered as common-camera full-body and foot-view GIFs for four representative prompts in `results/update100/`. These display the four generated arms side by side. Ground truth is not yet included in these first renders.

## Training and audit status

All four arms reached update 100. Physics training took about 2,150 seconds per arm to reach update 100. Runs resumed from the saved update-100 optimizer/EMA checkpoints after an evaluation-only gradient audit error; no training loss/nonfinite failure occurred. Control continued from its update-100 checkpoint. At the latest update recorded before this report, all three physics arms were at approximately update 102 and control at approximately update 205.

The gradient-audit script has an unresolved autograd query error at update 100. The checkpoints are valid, and the runner now records a diagnostic exception without aborting training at later milestones. No gradient numbers are reported until the audit is repaired and reproduced. Therefore the campaign does not yet answer the gradient-conflict mechanism or recurrence of historical nonfinite failures at later updates.

## Current interpretation

**Observed:** at update 100, intrinsic Motion67 with the tested physical-likelihood weights produces only small changes from reconstruction-only generation. Sticking speed is not reduced independently of intended movement. No broad suppression is visible at this early checkpoint, but the effect is also too small to count as useful slip correction. The AE reach audit independently identifies large pelvis-related velocity disagreement on a small outlier set and penetration before final geometric rendering.

**Not established:** whether intrinsic representation avoids the native representation’s severe suppression at later training, whether any setting obtains substantial slip reduction while preserving locomotion, whether gradient alignment is improved, and whether numerical instabilities recur. The observed early movement changes cannot distinguish representation limitations from the physical likelihood’s objective or later training dynamics.

## Next steps

Continue the matched runs through 250, 500, 1k, 2k and 5k as throughput allows; preserve and publish each checkpoint and panel. Repair and rerun gradient diagnostics on saved checkpoints, then report component/timestep/parameter gradients. Add ground-truth rows to the matched renders and run later representative clips. Compare 500/1k results directly with the historical native PIDM outcomes. No diffusion training beyond these four matched arms and no production changes are planned.
