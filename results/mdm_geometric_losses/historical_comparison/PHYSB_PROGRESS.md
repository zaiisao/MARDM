# Historical PhysMARD physical-likelihood checkpoint evaluation (in progress)

Checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`  
SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`  
Global update 2,000 (epoch 6, offset 5,440), EMA weights. Its recorded initialization is the z0u_A MARDM checkpoint at update 12,000, SHA-256 `97dd32760f3ea6a6fc273b973f8f761d627c71112a850b41419b1772760a7503`; therefore this is about 14,000 cumulative updates, not a from-scratch 2,000-update model.

The compatible PhysMARD implementation is loaded from `/tmp/physmard-five-objective-continuation`. Evaluation uses the frozen text-conditioned deployment contact prior `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt` (SHA-256 `6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918`), not oracle contacts. Protocol: 4,648 HumanML3D test caption entries, seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. EMA weights. The evaluator is running on GPUs 1–3; GPU 0 training remains untouched. Physical metrics will be scored from saved motion chunks on CPU.

As of 2027-01-01 09:05 KST, **1,536/4,648 entries (33.05%)** have completed physical scoring. FID and embedding metrics remain pending.

| Metric | Generated | Ground truth, same 1,536 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3884 | 0.3339 |
| Root path length (m) | 2.5581 | 2.2461 |
| Mean joint velocity (m/s) | 0.5556 | 0.4522 |
| Mean joint acceleration (m/s²) | 4.2729 | 2.8338 |
| Joint jerk RMS (m/s³) | 139.7780 | 84.3385 |
| Foot sliding proxy speed (m/s) | 0.2879 | 0.1281 |
| Geometric contact proxy fraction | 0.6416 | 0.7288 |
| Geometric contact proxy episode duration (s) | 0.7624 | 1.9974 |
| Joint-center penetration fraction | 0.0342 | 0.0000 |

On the same 1,536 indices, relative to B_SIT update 191,500 this checkpoint has +0.0115 m/s root speed (95% source CI [+0.0010, +0.0226]), +0.0731 m path (+0.0043, +0.1441), +0.0130 m/s joint velocity (+0.0018, +0.0243), +0.2070 m/s² acceleration (+0.0990, +0.3116), +12.65 m/s³ jerk (+8.01, +17.61), +0.0270 m/s foot sliding proxy (+0.0144, +0.0389), and +0.0056 penetration fraction (+0.0030, +0.0082). Contact proxy fraction difference is −0.0016 (−0.0098, +0.0065), and proxy duration is −0.2723 s (−0.3402, −0.2062). This is not a stage-matched or causal comparison.

Relative to the corrected geometric-loss checkpoint at update 24,895, this PhysMARD checkpoint has +0.1289 m/s root speed (95% CI +0.1150 to +0.1429), +0.8580 m path (+0.7672 to +0.9535), +0.1108 m/s joint velocity (+0.0948 to +0.1263), −1.7600 m/s² acceleration (−1.9120 to −1.6022), −77.40 m/s³ jerk (−84.12 to −70.09), −0.1547 m/s foot sliding proxy (−0.1649 to −0.1443), +0.1920 geometric contact proxy fraction (+0.1825 to +0.2013), +0.6618 s proxy episode duration (+0.6030 to +0.7276), and −0.0276 penetration fraction (−0.0306 to −0.0248) on 1,536 indices. These are preliminary descriptive differences. All contact and sliding values are geometric proxies, not actual contact-label measurements.
