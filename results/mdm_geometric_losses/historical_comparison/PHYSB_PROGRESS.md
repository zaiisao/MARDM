# Historical PhysMARD physical-likelihood checkpoint evaluation (in progress)

Checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`  
SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`  
Global update 2,000 (epoch 6, offset 5,440), EMA weights. Its recorded initialization is the z0u_A MARDM checkpoint at update 12,000, SHA-256 `97dd32760f3ea6a6fc273b973f8f761d627c71112a850b41419b1772760a7503`; therefore this is about 14,000 cumulative updates, not a from-scratch 2,000-update model.

The compatible PhysMARD implementation is loaded from `/tmp/physmard-five-objective-continuation`. Evaluation uses the frozen text-conditioned deployment contact prior `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt` (SHA-256 `6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918`), not oracle contacts. Protocol: 4,648 HumanML3D test caption entries, seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. EMA weights. The evaluator is running on GPUs 1–3; GPU 0 training remains untouched. Physical metrics will be scored from saved motion chunks on CPU.

As of 2027-01-01 09:08 KST, **2,304/4,648 entries (49.57%)** have completed physical scoring. FID and embedding metrics remain pending.

| Metric | Generated | Ground truth, same 2,304 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3920 | 0.3334 |
| Root path length (m) | 2.5522 | 2.2098 |
| Mean joint velocity (m/s) | 0.5579 | 0.4492 |
| Mean joint acceleration (m/s²) | 4.2635 | 2.8262 |
| Joint jerk RMS (m/s³) | 139.0773 | 84.7549 |
| Foot sliding proxy speed (m/s) | 0.2866 | 0.1250 |
| Geometric contact proxy fraction | 0.6440 | 0.7361 |
| Geometric contact proxy episode duration (s) | 0.7684 | 2.0692 |
| Joint-center penetration fraction | 0.0351 | 0.0000 |

On the same 2,304 indices, relative to B_SIT update 191,500 this checkpoint has +0.0138 m/s root speed (95% source CI [+0.0052, +0.0226]), +0.0692 m path (+0.0147, +0.1249), +0.0168 m/s joint velocity (+0.0077, +0.0258), +0.2467 m/s² acceleration (+0.1647, +0.3312), +13.90 m/s³ jerk (+10.24, +17.68), +0.0298 m/s foot sliding proxy (+0.0203, +0.0387), and +0.0058 penetration fraction (+0.0036, +0.0081). Contact proxy fraction difference is −0.0036 (−0.0104, +0.0027), and proxy duration is −0.2793 s (−0.3339, −0.2248). This is not a stage-matched or causal comparison.

Relative to the corrected geometric-loss checkpoint at update 24,895, this PhysMARD checkpoint has +0.1349 m/s root speed (95% CI +0.1232 to +0.1466), +0.8761 m path (+0.8000 to +0.9534), +0.1170 m/s joint velocity (+0.1037 to +0.1302), −1.7349 m/s² acceleration (−1.8526 to −1.6143), −77.16 m/s³ jerk (−82.20 to −71.90), −0.1524 m/s foot sliding proxy (−0.1601 to −0.1441), +0.1911 geometric contact proxy fraction (+0.1828 to +0.1991), +0.6675 s proxy episode duration (+0.6175 to +0.7208), and −0.0278 penetration fraction (−0.0303 to −0.0253) on 2,304 indices. These are preliminary descriptive differences. All contact and sliding values are geometric proxies, not actual contact-label measurements.
