# PhysMARD gradient audit (interim)

Tested source commit: `14c4f8d66c42d742616af2212e5bf68387b12e74` (`human-rewrite`).

The original HumanML3D training split and AE-compatible 67D normalization statistics were used. The pretrained AE and independent posterior/prior checkpoints loaded, and native training has captured model states at initialization, update 20, and update 100. The run is continuing toward the requested later snapshots.

At update 100, the existing trainer logged total loss `527566.9655`, reconstruction NLL `524980.7208`, and physical NLL `2586.2451` (elapsed 328 seconds). These are training losses, not gradient-audit measurements. The requested timestep-wise and native-random gradient measurements are not yet available; this interim CSV records the completed trainer log only.

No source or training configuration changes were made. The temporary runner and checkpoints remain outside the repository.
