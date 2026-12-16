# Implementation audit

## Source-to-target mapping

| Source component | Target |
|---|---|
| PhysMARD P3 geometry and compatibility | `models/foot_contact/geometry.py`, `likelihood.py`, `geometry_distributions.py` |
| Seven-state exact chains and posterior | `models/foot_contact/chain.py`, `posterior.py`, `prior.py` |
| P3 checkpoint/inference and fitting | `models/foot_contact/inference.py`, `p3_conditioner.py`, `training/` |
| P0 contact adapter and aligned cross-attention | `models/contact_conditioning.py`, `models/MARDM.py` |
| Scheme 1 physical objective | `models/PhysMARD.py`, `models/DiffMLPs.py` |
| Scheme 1 J0–J3 | `models/joint_objective.py`, `train_physmard.py` |
| PIDM DDIM sample estimate | `models/pidm_ddim.py` |

## Deliberate behavior

- Geometry is Gaussian pathwise-reparameterized; contact paths use exact FFBS without gradients through discrete states.
- Native text nulling retains contact conditions as in P0. P0 residuals are zero-initialized; original model state keys are retained when conditioning is disabled.
- The decoder weights remain frozen while the graph propagates gradients through decoded motion to predicted latents.
- Eq. 51 uses fixed-floor support geometry and valid frame/step masks, and the denormalized motion is recovered exactly once.
- Physics supervision uses the reference PIDM coefficient `2.6145e-9`, inverse posterior-variance factor `1/(2 Sigma_t)`, and finite index `t.clamp_min(1)`.
- J0–J3 share one training implementation; parameter groups are generator (recorded P0 delta names), geometry encoder, geometry population, contact prior, and physical tolerances. A sends gradients to generator and geometry posterior; B to generator and geometry posterior; C to geometry posterior, contact prior, and tolerances; D to geometry posterior and population. Posterior groups are enabled only for J2/J3.
- The contact posterior's own prior is distinct from the Eq. 129 deployment prior used for text-only plans.

## Parity and smoke evidence

- Geometry, likelihood, geometry distributions, chains, integrated posterior, P3 load/sample, P0 conditioning outputs/gradients, and P0 raw/EMA parameter deltas were checked against their references in earlier branch work.
- Stage 05 DDIM x0 output and gradients were exactly equal to the reference method under identical inputs, parameters, and RNG.
- Stage 05 mocked full-mask physics training produced finite native/physics terms, propagated gradients into generator/contact conditioning through a frozen decoder, and left decoder parameters without gradients.
- J0–J3 scalar composition smoke returned 2, 3, 7, and 8 for A=2, B=1, −C=3, D=2.
- The J3 local artifact hash matches `configs/physmard_checkpoint_manifest.json`: `ce046cbc71fde0fdff42ec75d70351298617e8ee23aaaedfdf192926cfdfbbf8`.
- Full GPU smoke could not run in this execution container: `nvidia-smi` could not communicate with the driver, `/dev/nvidia*` was absent, and the configured PyTorch environment reported `torch.cuda.is_available() == False`. No checkpoint was downloaded and no GPU training was attempted.

## Preserved discrepancies and limitations

1. Posterior compatibility retains `stick = (prev == cur) & (cur != 0)`, so sliding-state self transitions use the sticking likelihood.
2. GeometryEncoder fails for a single-frame sequence because the reference velocity feature has no first-order differences.
3. Eq. 51 generated-motion sticking classification is different: only self transitions in states 1, 3, and 5 are sticking. The two likelihoods are intentionally not unified.
4. The reference MARDM architecture expects motion latent checkpoints of its trained dimension; the P0/S2-B path uses its recorded architecture. No general arbitrary-checkpoint shape conversion is provided.
5. The 0.1 nat per-foot KL floor is a documented campaign choice because the manuscript does not specify its magnitude.
6. The current container prevented the requested full checkpoint-backed end-to-end generation/training smoke. The exact J3 and initializer hashes are recorded, and CPU/mocked numerical tests passed where applicable.
