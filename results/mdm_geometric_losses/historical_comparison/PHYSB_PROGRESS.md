# Historical PhysMARD physical-likelihood checkpoint evaluation (in progress)

Checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`  
SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`  
Global update 2,000 (epoch 6, offset 5,440), EMA weights. Its recorded initialization is the z0u_A MARDM checkpoint at update 12,000, SHA-256 `97dd32760f3ea6a6fc273b973f8f761d627c71112a850b41419b1772760a7503`; therefore this is about 14,000 cumulative updates, not a from-scratch 2,000-update model.

The compatible PhysMARD implementation is loaded from `/tmp/physmard-five-objective-continuation`. Evaluation uses the frozen text-conditioned deployment contact prior `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt` (SHA-256 `6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918`), not oracle contacts. Protocol: 4,648 HumanML3D test caption entries, seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. EMA weights. The evaluator is running on GPUs 1–3; GPU 0 training remains untouched. Physical metrics will be scored from saved motion chunks on CPU.

As of 2027-01-01 09:02 KST, **768/4,648 entries (16.52%)** have completed physical scoring. FID and embedding metrics remain pending.

| Metric | Generated | Ground truth, same 768 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3914 | 0.3290 |
| Root path length (m) | 2.6082 | 2.2487 |
| Mean joint velocity (m/s) | 0.5596 | 0.4492 |
| Mean joint acceleration (m/s²) | 4.3459 | 2.8438 |
| Joint jerk RMS (m/s³) | 142.5207 | 85.0687 |
| Foot sliding proxy speed (m/s) | 0.2882 | 0.1276 |
| Geometric contact proxy fraction | 0.6419 | 0.7305 |
| Geometric contact proxy episode duration (s) | 0.7723 | 2.0731 |
| Joint-center penetration fraction | 0.0349 | 0.0000 |

On the same 768 indices, relative to B_SIT update 191,500 this checkpoint has +0.0187 m/s root speed (95% source CI [+0.0035, +0.0348]), +0.1079 m path (+0.0099, +0.2122), +0.0171 m/s joint velocity (+0.0016, +0.0331), +0.1970 m/s² acceleration (+0.0495, +0.3388), +13.05 m/s³ jerk (+6.86, +19.60), +0.0187 m/s foot sliding proxy (−0.0018, +0.0367), and +0.0050 penetration fraction (+0.0011, +0.0089). Contact proxy fraction difference is −0.0049 (−0.0164, +0.0067), and proxy duration is −0.2734 s (−0.3728, −0.1763). This is not a stage-matched or causal comparison.

Relative to the corrected geometric-loss checkpoint at update 24,895, this PhysMARD checkpoint has +0.1318 m/s root speed (95% CI +0.1126 to +0.1524), +0.8786 m path (+0.7540 to +1.0150), +0.1177 m/s joint velocity (+0.0969 to +0.1406), −1.6438 m/s² acceleration (−1.8569 to −1.4126), −73.15 m/s³ jerk (−82.58 to −62.19), −0.1558 m/s foot sliding proxy (−0.1699 to −0.1407), +0.1911 geometric contact proxy fraction (+0.1770 to +0.2045), +0.6718 s proxy episode duration (+0.5829 to +0.7633), and −0.0265 penetration fraction (−0.0307 to −0.0223) on 768 indices. These are preliminary descriptive differences. All contact and sliding values are geometric proxies, not actual contact-label measurements.
