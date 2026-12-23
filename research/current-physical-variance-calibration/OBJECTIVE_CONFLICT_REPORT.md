# Reconstruction objective vs. generator maturity

## Finding

At update 100, the **reconstruction objective determines the gradient magnitude balance**, while the **negative MAR Transformer gradient direction persists under both objectives**. MSE does not remove the direction conflict; it makes the physical gradient dominate reconstruction. VLB makes reconstruction dominate by a large margin. Generator maturity cannot be assessed because the historical 48k checkpoint is not conditioning-compatible with current PhysMARD.

## Controls

The audit ran on `human-rewrite` base commit `db1abc0c5a30bc85df424c1a149663730f7357cd`, using the same update-100 weights from the current PIDM/VLB run for both objective calculations, 8 fixed HumanML3D validation motions, the frozen 67D AE and frozen posterior contact model, and GPU 3. This objective swap isolates how each loss differentiates at the same generator; it does not compare weights trained for 100 updates under separate objectives. MARDM was in eval mode to make shared transformer activations deterministic. Every one of the 50 fixed-timestep pairs and the separate mixed-timestep pair reused the same masks, geometry, contact states, sequence-level times, diffusion noise, denoiser inputs and predictions across the two objectives. Their maximum absolute differences were all zero.

Both losses predict clean `z_0` directly. The MSE arm replaces only the reconstruction term with per-token `mean((z0_prediction - z0)^2)`; the VLB arm uses the unmodified current `training_losses()` path. The existing physical NLL and `c_pidm=0.0003890523122530724` are unchanged. The AE and posterior contact model are frozen. **Physical loss and physical gradients were identical between objective arms at every timestep**: maximum absolute physical-gradient difference was 0 for the predicted-latent, diffusion-MLP and MAR groups, and physical-loss difference was 0.

## Fixed-timestep results

Median physical/reconstruction gradient norm ratio and median combined gradient norm over timesteps 0–49:

| Group | Native `z_0` MSE ratio | MSE median per-t cosine | MSE combined norm | Current VLB ratio | VLB median per-t cosine | VLB combined norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Predicted clean latents | 309.28 | +0.0717 | 6.38 | 0.1983 | +0.0717 | 33.27 |
| Diffusion MLP | 165.74 | +0.1472 | 1,286.19 | 0.1064 | +0.1472 | 12,367.54 |
| MAR Transformer | 20.66 | **−0.8494** | 2.53 | 0.00939 | **−0.8494** | 284.41 |

The MAR cosine was negative at **47/50 timesteps (94%)** for both objectives; the mean per-timestep cosine was −0.733 for each. Cosines of the timestep-vector-averaged gradients were also negative and similar: **−0.7746 for MSE** and **−0.7677 for VLB**. The VLB reconstruction gradients are much larger; they reverse which term dominates the combined norm, without changing the physical gradient or materially changing its direction relative to reconstruction.

Across timesteps, average reconstruction losses were 1.733 for MSE and 408,158 for VLB (median VLB 2,718; its timestep range was 28.4 to 11,273,420). These are the native objective scales: channel-mean MSE versus channel-summed nats with timestep-dependent VLB weighting. No rescaling was applied.

For the matched mixed-timestep batch, MAR ratios were 16.60 (MSE) and 0.000172 (VLB); cosine was +0.076 and +0.154 respectively. This single mixed draw does not show the fixed-timestep directional conflict, though it retains the large objective-dependent magnitude change.

All per-timestep norms, ratios, cosines and combined norms are in `results/objective_gradient_timesteps.csv`; mixed-timestep values are in `results/objective_gradient_mixed.csv`; vector-averaged values are in `results/objective_gradient_vector_average.csv`.

![Per-timestep gradient ratios and cosines](results/objective_gradient_conflict.png)

## Mature 48k checkpoint

The historical EMA checkpoint is step 48,000 and also predicts `xstart`. Its state has 160 tensors; current update-100 has 161. There are no shape mismatches, but the current state has one required key absent from 48k: `DiffMLPs.net.physical_embed.weight`. That is the direct geometry/contact-conditioning path introduced for PhysMARD. No missing tensor was initialized and the mature checkpoint was not run. Its conditioning architecture differs, so a maturity effect or objective-by-maturity interaction cannot be causally identified from these checkpoints.

This leaves a supported conclusion for the early checkpoint: **the VLB is responsible for the severe reconstruction-dominant magnitude imbalance, not for the negative MAR direction conflict.** The directional conflict already exists under native MSE at update 100. Whether generator maturity changes that conflict remains unresolved by the incompatible 48k checkpoint.

## Reproduction

```sh
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/current-physical-variance-calibration/objective_conflict_diagnostic.py
```

The script reuses the prior diagnostic’s fixed-batch loader, checks exact input/prediction parity and asserts physical-gradient invariance. It also writes checkpoint compatibility and control details to the corresponding JSON files in `results/`.
