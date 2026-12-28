# Stage 5 — Frozen denoiser recovery (in progress)

## Early Stage 4 control

I recomputed the saved Stage 4 oracle comparison from the per-source trajectories (step 100), pairing signs within each original source and using a 10,000-draw source bootstrap. The comparison is oracle-clean reconstruction-only versus oracle-clean reconstruction plus the full physical likelihood. `stage4_oracle_paired.csv` contains all metrics for the archived (31 sources) and diagnostic Viterbi (18 sources) panels, separated by clean, foot drift, root drift, foot jitter and root jitter.

In the archived panel, the physical term increased target STICK support RMS speed for all four injected corruption families: +0.0064 m/s for foot drift (95% CI +0.0019,+0.0111), +0.0211 for root drift (+0.0122,+0.0306), +0.0205 for foot jitter (+0.0111,+0.0304), and +0.0191 for root jitter (+0.0097,+0.0288). Whole-body horizontal velocity RMSE also increased: +0.0024, +0.0039, +0.0037 and +0.0038 m/s, respectively; all source-bootstrap intervals excluded zero. The diagnostic panel showed the same direction (18 sources): STICK RMS +0.0052, +0.0131, +0.0120 and +0.0111 m/s; whole-body velocity RMSE +0.0056, +0.0063, +0.0067 and +0.0063 m/s. Thus Stage 4’s oracle-clean reconstruction term was already more corrective than adding the physical term in these saved comparisons. This is a paired association in a frozen-AE latent optimization, not evidence about diffusion denoising or generator training.

## Provenance and objective verification

The primary update-zero raw checkpoint is `/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt`, SHA-256 `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`, matching the supplied identity. Its checkpoint stores raw and EMA model dictionaries, optimizer/scheduler and RNG state. The checkpoint is the common A/B/C update-zero initialization. The native AE and canonical normalization hashes are recorded in the source experiment config; the AE expected SHA-256 is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.

The actual diffusion factory defaults to 50 training steps (`diffusion_steps=50`); this is not an assumption based on its 50-step sampler. `DiffMLPs_DDPM` creates the training process with `use_kl=True`, direct `START_X`, fixed-small variance, cosine schedule and no respacing. Its library VLB uses decoder NLL at index 0 and KL elsewhere, returns bits/dim, and the caller multiplies by `ln(2) * latent_dim`; `RESCALED_KL` additionally multiplies by 50. Physical likelihood uses the same per-index clipped posterior variance and `c_PIDM` as the current implementation.

## Remaining work

The frozen denoiser forward, gradient decomposition, timestep/context comparisons and trained-checkpoint contact-conditioning checks are still running/in preparation. No model parameters have been updated and no training has been launched.
