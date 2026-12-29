# Frozen trajectory likelihood extension

## Current status

The complete Stage 4 frozen-AE factorial is finished on both non-pooled panels. Stage 5 frozen-denoiser gradients and JVPs are running; conclusions below are provisional until that transfer test is complete. No neural network weights were trained or updated, and no production code changed.

## Verification and provenance

This branch starts at corrected experiment revision `6a7531bca46a03c23e9e6b38a9daab68b142fc1b`. The frozen native AE SHA-256 is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; the Stage 5 update-zero raw generator is `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`. Canonical mean/std hashes and input-panel hashes are recorded in [`input_verification.json`](results/input_verification.json). Archived assigned-contact and diagnostic Viterbi panels remain separate (31 and 18 sources).

The Stage 4 preflight showed exactly identical initial decoded target-STICK metrics across all eight arms and all nine clean/corruption conditions. All arms use the same corrupted initialization and the same clean-reference AE latent. Position and velocity terms use the same clean recorded world joints in every arm. The evaluator denormalizes AE output once; `physical_nll` receives normalized decoder output and performs its own denormalization once. The root-relative velocity diagnostic here includes the 20 Hz conversion.

## Stage 4: frozen AE

Each arm optimizes only a temporary latent offset for 100 Adam steps at LR 0.01. The eight arms are A0/A1 (clean-latent reconstruction, with/without physical likelihood), B0/B1 (plus clean-reference world displacement quadratic), C0/C1 (plus clean-reference world position quadratic), and D0/D1 (both quadratics). Position variance is 0.01² m²; velocity displacement variance is the E3 value `6.498516929237361e-6 m²/frame²`. Terms are sums over valid elements per clip then batch averaged; physical likelihood reduction and calibrated scales are unchanged. The precise trajectories stay on the server at `/disk2/janine/frozen_trajectory_likelihood/stage4/`.

Archived-panel source-paired final differences (mean, source bootstrap 95% CI; 31 sources) show that A1−A0 reduced target STICK horizontal RMS speed by **48.2 mm/s** [−80.2, −28.4], while increasing whole-body horizontal velocity RMSE by **9.0 mm/s** [+4.5, +14.7] and root trajectory RMSE by **16.9 mm** [+4.1, +37.3]. The effect repeated across all four injected error families. For the diagnostic panel, the corresponding STICK change was −33.5 mm/s [−37.0, −30.1], body velocity error +3.1 mm/s [+2.3, +3.9], and root trajectory error +3.9 mm [−0.3, +8.5] (18 sources).

Adding trajectory reconstruction changed the *incremental* physical effect substantially. In archived foot drift, B1−B0 (velocity reconstruction) changed STICK speed by −2.0 mm/s [−3.5, −0.9], body error by +0.02 mm/s [+0.01, +0.04], and root trajectory error by +0.12 mm [+.03, +.23]. C1−C0 (position reconstruction) changed those by −5.1 mm/s [−7.4, −2.7], −0.01 mm/s [−0.40, +0.39], and +0.03 mm [−0.01, +0.07]. D1−D0 changed them by −1.7 mm/s [−3.1, −0.4], −0.17 mm/s [−0.35, −0.00], and approximately zero [−0.05, +0.05]. These smaller residual effects are not by themselves proof of better correction attribution: trajectory terms can keep the motion close to the clean recording and thereby reduce the movement available to physics.

On the diagnostic panel, same-direction results were similar: B1−B0 STICK −1.9 mm/s [−2.3, −1.5], C1−C0 −4.9 mm/s [−8.6, −1.5], and D1−D0 −1.7 mm/s [−3.3, +0.3]. The effects are much smaller than A1−A0, while the per-source intervals for several collateral metrics cross zero. Across the two corruption panels, the strongest consistent story is that clean-reference position/velocity terms can constrain collateral changes, but often also constrain the physical correction itself. This is an oracle diagnostic: clean motion is unavailable at deployment.

See [`stage4_trajectory_paired.csv`](results/stage4_trajectory_paired.csv) for all final contrasts and source-bootstrap intervals; [`stage4_trajectory_curves.csv`](results/stage4_trajectory_curves.csv) for recorded-step paired trajectories; [`stage4_trajectory_matched_correction.csv`](results/stage4_trajectory_matched_correction.csv) for 10/25/50% achieved-STICK reductions; and [`stage4_batch_loss_trajectory.csv`](results/stage4_batch_loss_trajectory.csv) for batch-reduced objective traces (these duplicated batch values are descriptive, not bootstrapped as source observations). The plots show sticking correction against fidelity cost and root versus relative-foot error. Full per-source trajectories and latent tensors are not committed.

## Stage 5: frozen denoiser

The next run uses the verified update-zero direct-x0 generator, the native 50-step VLB, and existing full/local/training/oracle contexts. The wrapper was verified against native `training_losses`: predicted clean latents match and loss discrepancy is zero. For each matched condition, gradients are measured separately for VLB, position, displacement, and each physical component; endpoint E3 weighting is applied only at t=0. A direct latent correction is compared with a VJP/JVP denoiser-mediated correction at the existing fixed RMS perturbation budget. These are temporary tensor perturbations, not parameter updates. Results will be appended here after the run finishes.

The optional reversible parameter-response test is omitted: the requested primary question is addressed first by the frozen-denoiser Jacobian, while a faithful parameter update would require optimizer-state assumptions and additional infrastructure.

## Reproduction

From repository root, in the MARDM environment:

```bash
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/frozen-trajectory-likelihood/stage4_trajectory_extension.py --panel archived --device cuda:0 --out /disk2/janine/frozen_trajectory_likelihood/stage4
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/frozen-trajectory-likelihood/stage4_trajectory_extension.py --panel diagnostic --device cuda:1 --out /disk2/janine/frozen_trajectory_likelihood/stage4
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/frozen-trajectory-likelihood/summarize_trajectory_extension.py
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:2 --sources-per-panel 8 --draws 1 --grad-all-contexts --trajectory-extension --gradient-only --out /disk2/janine/frozen_trajectory_likelihood/stage5
```

## Recommendation

Stage 4 alone does **not** justify adding a trajectory likelihood to human-rewrite. It establishes that clean-reference trajectory terms can preserve fidelity while shrinking the incremental physical correction; whether they improve the physical–fidelity tradeoff at matched correction strength and whether that effect survives the frozen denoiser Jacobian remain unresolved pending Stage 5.
