# Historical PhysMARD physical-likelihood checkpoint evaluation (in progress)

Checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`  
SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`  
Global update 2,000 (epoch 6, offset 5,440), EMA weights. Its recorded initialization is the z0u_A MARDM checkpoint at update 12,000, SHA-256 `97dd32760f3ea6a6fc273b973f8f761d627c71112a850b41419b1772760a7503`; therefore this is about 14,000 cumulative updates, not a from-scratch 2,000-update model.

The compatible PhysMARD implementation is loaded from `/tmp/physmard-five-objective-continuation`. Evaluation uses the frozen text-conditioned deployment contact prior `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt` (SHA-256 `6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918`), not oracle contacts. Protocol: 4,648 HumanML3D test caption entries, seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. EMA weights. The evaluator is running on GPUs 1–3; GPU 0 training remains untouched. Physical metrics will be scored from saved motion chunks on CPU.

As of 2027-01-01 09:01 KST, **384/4,648 entries (8.26%)** have completed physical scoring. FID and embedding metrics remain pending.

| Metric | Generated | Ground truth, same 384 entries |
|---|---:|---:|
| Root horizontal speed (m/s) | 0.3828 | 0.3264 |
| Root path length (m) | 2.5603 | 2.2807 |
| Mean joint velocity (m/s) | 0.5461 | 0.4433 |
| Mean joint acceleration (m/s²) | 4.1686 | 2.7315 |
| Joint jerk RMS (m/s³) | 136.3941 | 80.6388 |
| Foot sliding proxy speed (m/s) | 0.2906 | 0.1208 |
| Geometric contact proxy fraction | 0.6535 | 0.7452 |
| Geometric contact proxy episode duration (s) | 0.8564 | 2.2354 |
| Joint-center penetration fraction | 0.0381 | 0.0000 |

On the same 384 indices, relative to B_SIT update 191,500 this checkpoint has +0.0243 m/s root speed (95% source CI [+0.0014, +0.0489]), +0.0237 m/s joint velocity (+0.0007, +0.0474), +0.2433 m/s² acceleration (+0.0772, +0.4229), +14.40 m/s³ jerk (+7.64, +21.84), +0.0335 m/s foot sliding proxy (+0.0057, +0.0579), and +0.0077 penetration fraction (+0.0018, +0.0139). Contact proxy fraction difference is −0.0053 (−0.0218, +0.0114), and proxy duration is −0.2991 s (−0.4431, −0.1524). This is not a stage-matched or causal comparison.

Relative to the corrected geometric-loss checkpoint at update 24,895, this PhysMARD checkpoint has +0.1315 m/s root speed, +0.8872 m path, +0.1099 m/s joint velocity, −1.7847 m/s² acceleration, −78.28 m/s³ jerk, −0.1423 m/s foot sliding proxy, +0.2014 geometric contact proxy fraction, +0.7557 s proxy episode duration, and −0.0278 penetration fraction on the current 384-entry subset. These are preliminary descriptive differences. All contact and sliding values are geometric proxies, not actual contact-label measurements.
