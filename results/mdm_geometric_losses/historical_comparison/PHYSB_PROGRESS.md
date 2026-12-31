# Historical PhysMARD physical-likelihood checkpoint evaluation (in progress)

Checkpoint: `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`  
SHA-256: `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`  
Global update 2,000 (epoch 6, offset 5,440), EMA weights. Its recorded initialization is the z0u_A MARDM checkpoint at update 12,000, SHA-256 `97dd32760f3ea6a6fc273b973f8f761d627c71112a850b41419b1772760a7503`; therefore this is about 14,000 cumulative updates, not a from-scratch 2,000-update model.

The compatible PhysMARD implementation is loaded from `/tmp/physmard-five-objective-continuation`. Evaluation uses the frozen text-conditioned deployment contact prior `/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt` (SHA-256 `6d82e98facc74707e1afa6879b0c85d12c36aa124c64451f2d48f70e979c7918`), not oracle contacts. Protocol: 4,648 HumanML3D test caption entries, seed 3407, MAR=18, CFG=4.5, temperature=1, native DDPM 50-token-step sampler, retrieval groups of 32. EMA weights. The evaluator is running on GPUs 1–3; GPU 0 training remains untouched. Physical metrics will be scored from saved motion chunks on CPU.

Current full-test metrics are pending. This contact-conditioned historical model is a different training family with about 14,000 cumulative update exposure and cannot be treated as a 2,000-update-from-scratch stage match.
