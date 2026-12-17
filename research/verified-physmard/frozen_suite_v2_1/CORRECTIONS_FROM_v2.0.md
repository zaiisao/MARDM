# Corrections from frozen v2.0

The v2.0 package and its hashes/results remain untouched. V2.1 is a new package because post-run review found contract-fixture errors; no v2.1 production test had run at the time this package was frozen.

| Area | v2.0 problem | v2.1 correction / justification |
|---|---|---|
| Residual projection | Expected zero output after zeroing the residual projection. | Expected `query`: the production block adds projected residual to the query, so zero projection is the identity residual. |
| CFG sampler input | Expected extrapolated logits at the sampler boundary. | Checks raw conditional/unconditional predictions and CFG scale passed to the native diffusion sampler, which owns CFG extrapolation. |
| Editing | Fake sampler returned hidden width. | Fake now returns latent width, matching the denoiser output ABI. |
| Physics proxy | Used zero geometry with undefined flat-angle denominator. | Uses nondegenerate, finite foot geometry. |
| Deployment | Passed no learned population/contact prior. | Supplies the actual production tiny-stack population and Markov prior. |
| Batch independence | Constructed independently randomized semantic weights in each call. | Reuses identical explicit weights so only the selected batch row differs. |
| Joint path sampling | Left path RNG unspecified. | Supplies a seeded generator to the production sampler. |
| Joint group ownership | Referred to an unbound test helper. | Resolves the named production parameter-group helper through the ABI. |
| Coverage | Outer generation and continuous VLB paths were not directly asserted. | Adds tests invoking these production routes with explicit priorities, timesteps and noise. |

These are fixture/coverage corrections, not changes to the approved mathematical specification. Any remaining failure is recorded against the frozen v2.1 suite before production changes.
