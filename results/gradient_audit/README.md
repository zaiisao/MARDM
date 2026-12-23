# PhysMARD gradient audit (interim)

Tested source commit: `14c4f8d66c42d742616af2212e5bf68387b12e74` (`human-rewrite`).

The original HumanML3D training split and AE-compatible 67D normalization statistics were used. The pretrained AE and independent posterior/prior checkpoints loaded, and native training has captured model states at initialization, update 20, and update 100. The run is continuing toward the requested later snapshots. Gradient rows for initialization are now included in the CSV (all 50 fixed timesteps and the native random draw, for predicted latents, diffusion MLP, and MAR transformer).

At update 100, the native trainer logged total loss `527566.9655`, reconstruction NLL `524980.7208`, and physical NLL `2586.2451` (elapsed 328 seconds), a reconstruction/physics loss ratio of 203.0. The fixed-timestep median NLLs and native-random NLLs recovered using the audit protocol are:

| Checkpoint | Fixed median recon NLL | Fixed median physics NLL | Native random recon NLL | Native random physics NLL |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2234.24 | 3005.13 | 548913.88 | 3005.13 |
| 20 | 2222.04 | 2920.26 | 536649.44 | 2884.30 |
| 100 | 1669.90 | 1574.88 | 244205.06 | 2012.70 |

These audit NLLs use the fixed batch and masks and the corresponding timestep, and are normalized by the same objective implementation. The initialization sweep's median physical/reconstruction gradient norm ratios are 31.37 for predicted latents and 13.94 for the diffusion MLP; the MAR transformer has exactly zero gradients at initialization. Native-random ratios are 0.0292 (predicted latents) and 0.0207 (diffusion MLP).

The update 20 sweep is complete. Median fixed-timestep ratios are 33.31 (predicted latents), 19.14 (diffusion MLP), and 20.58 (MAR transformer); native-random ratios are 0.0292, 0.0272, and 0.0448 respectively. The MAR transformer fixed-timestep cosine similarity is strongly positive (median 0.962); diffusion MLP cosine is lower (median 0.121).

The update 100 sweep is complete. Median fixed-timestep ratios are 28.28 (predicted latents), 11.20 (diffusion MLP), and 5.29 (MAR transformer); native-random ratios are 0.0338, 0.0376, and 0.0305. For the native random sample, reconstruction gradients are therefore about 30x larger than physical gradients. The fixed-timestep ratios span 0.0042–3415 (latents), 0.0026–3799 (diffusion MLP), and 0.0003–1370 (MAR), so a single loss-magnitude ratio does not describe timestep-conditioned gradient balance. Update 100 cosine similarities are conflicting: median fixed-timestep cosine is -0.031 (diffusion MLP) and -0.977 (MAR transformer); native-random values are -0.095 and -0.985. No nonfinite norms appeared. Detailed per-timestep norms, ratios, and cosine similarities are in the CSV.

The requested gradients show no corresponding ~203:1 imbalance: update 100 native-random gradient ratios are near 0.03, and fixed-timestep medians favor physical gradients. The very wide timestep range and negative cosines at update 100 indicate substantial timestep dependence and conflicting directions. No gradient norm is nonfinite. The fixed-timestep ratio spans are 0.0042–3415 (latents), 0.0026–3799 (diffusion MLP), and 0.0003–1370 (MAR). The update 100 diffusion MLP fixed-timestep cosine median is -0.031, and MAR median is -0.977; native random values are -0.095 and -0.985.

The temporary training process logged update 300 and then exited without a traceback. The last captured training checkpoint is update 100; updates 500 and 1,000 were not reached. No training was restarted.

No source or training configuration changes were made. The temporary runner and checkpoints remain outside the repository.
