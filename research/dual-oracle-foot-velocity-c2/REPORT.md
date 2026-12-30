# Dual contact and oracle foot-velocity conditioning

Status: implementation and short preflight passed. The three ten-update arms have not started yet.

## Design

The branch starts at update 2000 from the exact physics-trained checkpoint (`0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`). A/B/C supply dual MAR + diffusion-MLP contact conditioning and differ only in the velocity input: zero, correctly aligned recorded support velocity, or the prior experiment's deterministic frame-wise shuffle. The B+C2 physical objective is unchanged.

The MAR path reuses the four-arm local cross-attention adapter and adds a small ordered per-foot velocity projection to its condition keys. Both MAR and diffusion MLP receive the same detached, packed velocity tensor. Existing physical contact conditioning remains in the diffusion MLP.

## Preflight

- GPU: NVIDIA RTX A6000. Initial dual zero-residual prediction and objective match the unmodified update-2000 model exactly (maximum absolute error 0 for both).
- Shared checkpoint parameters match exactly; the saved AdamW state restores for 462 shared parameters. New direct velocity and MAR parameters have fresh moments.
- Correct and shuffled inputs differ. Within each arm, MAR and MLP velocity hashes match exactly.
- Gradients are finite and nonzero for the direct MLP velocity projection (norm 431.38) and MAR output projection (30.47). With a reversible temporary nonzero MAR residual output, the MAR velocity projection gradient is nonzero (9.94). The temporary probe is restored; no optimizer step occurred in preflight.
- New parameter counts: direct velocity projection 28,672; MAR contact/velocity adapter 5,688,768. Learning rates are restored shared `2e-5`, direct velocity `2e-4`, and MAR adapter `1e-3` (the historical four-arm adapter rate).
- The fixed update-2001 data indices, batch hash, timestep hash, contact states, geometry, and forward RNG digests match the previous direct-only oracle experiment.

Exact results are in [`results/preflight.json`](results/preflight.json). The first pushed milestone contains implementation and preflight only; training begins after this commit.
