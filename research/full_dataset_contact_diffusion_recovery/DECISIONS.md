# Decisions

## Phase I

The native objective averages feature MSE over selected tokens. The canonical
VLB sums feature NLL/KL over tokens per sequence, averages sequences and
replicas, and multiplies by the number of diffusion timesteps for uniform
sampling. Its endpoint is continuous Gaussian decoder NLL; the terminal
parameter-independent term is omitted by the production implementation.
The diagnostic crosses these conventions with mean versus sequence reduction.
The normalized VLB divides by feature count and timestep count; it is a
diagnostic rescaling only.

The matched two-motion screen uses fixed inputs, posterior paths, noise and
masking, and evaluates t=0,12,25,49. Fixed-timestep gradients are collinear
because the x-start Gaussian term has a scalar coefficient at each timestep.
This does not imply that mixed-timestep gradients coincide. Fresh AdamW
counterfactuals restore the same parameters, use lr 5e-5, betas (0.9,0.99),
zero weight decay and clipping at 1. P0 optimizer moments were not available
for this diagnostic. Dropout is disabled. The physical estimator uses the
production full-mask two-call DDIM path on the same source batch, with
different masking and timestep by design.

See phase1.json for per-group norms, cosines, clipping, actual update
allocation and held-out correct-versus-shifted advantages. On the initial
screen, native mean has norm 0.591, while canonical VLB has norm 674945
and clipping factor 1.48e-6. Fresh AdamW head update norms are approximately
0.745 and 0.741 respectively. Large raw norms do not establish update
dominance. The normalized VLB and canonical VLB produce nearly identical
fresh-Adam update magnitudes in this screen. The held-out one-step advantages
are tiny and do not establish a durable advantage for either objective.

Select native uniform-timestep feature-mean MSE with ordinary production
masking and no physical term. It preserves the native reconstruction
reference and avoids the VLB's timestep reweighting. The bounded screen cannot
rank all long-run optimization mechanisms. Historical sensitivity loss
under VLB is evidence for the combined change, not proof that weighting alone
caused it. The verified P0 EMA is used as initialization because it retains
the recovered aligned-local ordered-state interface; J3 additionally carries
physical adaptation and is not the requested reconstruction reference.

## Phase II

One configuration: all generator parameters except CLIP trainable, native
uniform-timestep MSE, AdamW 2e-5, betas (0.9,0.99), clip 1, EMA 0.999,
batch 16. Use all valid caption segments with at least four frames, rounded
down to the AE stride, with random crops for segments longer than 196 frames.
The frozen Arm C posterior is evaluated with the actual caption and motion;
one exact temporal path is cached per cropped motion-caption segment.
The generator is initialized from the verified P0 EMA overlay. Native
MARDM.forward_loss is called explicitly because the PhysMARD subclass
overrides forward_loss with the VLB/physical objective. No physical loss is
enabled. Training uses every caption pair in a shuffled length-bucketed
schedule. Validation uses a fixed source-grouped panel, with geometry
retained for the state-absent control.

## Ranked hypotheses and stopping decision

1. Native execution remains the dominant measured failure. The final
   shifted-plan response projection was 0.105 and the side-swap projection
   was -0.003. Generated context and reverse sampling are plausible contributors
   from earlier work, but this run does not isolate either.
2. Reconstruction objective and optimizer allocation remain plausible
   contributors. The mixed-timestep VLB norm was about 1.14 million times
   the native norm, while fresh-AdamW head update magnitudes were similar.
   The head update direction cosine was approximately 0.20. This bounded
   screen cannot identify the long-run causal effect of weighting or clipping.
3. Within-token interpretation is unresolved. The side-swap result is
   consistent with poor unilateral execution, but does not isolate the
   ordered-state projection from the rest of the generator.

The physical gradient was measured at sequence timestep 25 in the production
two-call estimator. The reconstruction comparison covered timesteps 0, 12,
25 and 49. The screen did not measure physical gradients across the full
timestep grid or use historical optimizer moments.

The validation curve plateaued between 5k and 10k. Stop at the requested
initial budget and retain the final checkpoint for reference. No physical
supervision or additional training is scheduled.
