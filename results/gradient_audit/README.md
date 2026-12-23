# PhysMARD gradient audit (interim)

Tested source commit: `14c4f8d66c42d742616af2212e5bf68387b12e74` (`human-rewrite`).

The original HumanML3D training split and AE-compatible 67D normalization statistics were used. The pretrained AE and independent posterior/prior checkpoints loaded, and native training has captured model states at initialization, update 20, and update 100. The run is continuing toward the requested later snapshots. Gradient rows for initialization are now included in the CSV (all 50 fixed timesteps and the native random draw, for predicted latents, diffusion MLP, and MAR transformer).

At update 100, the existing trainer logged total loss `527566.9655`, reconstruction NLL `524980.7208`, and physical NLL `2586.2451` (elapsed 328 seconds). These are training losses, not gradient-audit measurements. The initialization sweep's median physical/reconstruction gradient norm ratios are 31.37 for predicted latents and 13.94 for the diffusion MLP; the MAR transformer has zero gradients at initialization. Thus the ~203:1 loss magnitude ratio at update 100 does not imply the same gradient ratio at initialization. Native-random ratios are 0.0292 (predicted latents) and 0.0207 (diffusion MLP). Detailed timestep rows, norms, and cosine similarities are in the CSV. Update 20 and 100 gradient measurements are underway.

No source or training configuration changes were made. The temporary runner and checkpoints remain outside the repository.
