# Velocity-gated physical supervision training

## Outcome

Selective velocity gating did not establish a better adherence–movement trade-off
than both full-likelihood controls. It preserved modestly more movement at
CFG 1, while sticking speed was slightly higher than in B and D. All physical
arms reduced movement relative to native-only A at CFG 1.

For recorded plans with EMA at CFG 1, C versus B changed sticking speed by
+1.00 cm/s [−0.58, +2.53] and root travel by +0.064 m [+0.018, +0.114].
Against D, the corresponding differences were +1.21 cm/s [−0.18, +2.81]
and +0.067 m [+0.023, +0.116]. These paired intervals use 20 sources.
For text plans C had worse sticking than B by 0.61 cm/s [0.17, 1.09]
and worse episode displacement by 0.70 cm [0.17, 1.41].

Relative to A on recorded plans at CFG 1, C reduced sticking speed from
34.8 to 23.6 cm/s, a paired difference of −11.2 [−23.9, −3.18], and
episode displacement from 15.8 to 12.6 cm, a difference of
−3.18 [−5.79, −0.87]. Root
travel fell 23.2%, swing speed 19.7%, sliding speed 25.1% and whole-body
speed 16.4%. Each crosses the provisional movement warning. The result
supports a movement-suppression trade-off. It does not establish that
suppression explains every physical improvement.

At CFG 4.5 the recorded-plan C−B sticking difference was +2.60 cm/s
[−2.93, +10.37]. On manual plans it was +4.15 cm/s [0.42, 8.94], with
17 eligible sources. The text-plan difference was +1.73 cm/s
[−1.61, +5.94]. Movement warnings were generally smaller at CFG 4.5,
but the physical advantage over B or D remained unestablished. For C on
recorded plans, raising CFG from 1 to 4.5 increased sticking speed by
24.4 cm/s [14.5, 35.2] and CLIP cosine by 0.127 [0.054, 0.203].

## Experiment

Four continuations started from the same corrected P0 EMA generator. The native
RIC autoencoder and corrected P3 posterior, prior, geometry and tolerances were
frozen. The generator trainable subset was inherited from the P0 checkpoint.
All arms used native DDPM reconstruction MSE. A used reconstruction alone, B
added the full physical likelihood, C retained velocity observations only on
STICK transitions, and D attenuated the full likelihood.

The production gate removes both quadratic and normalizer contributions for
SLIDE and FREE transitions. Height and pitch are unchanged. The default
production mode remains the original full likelihood. The gated likelihood is
a deliberate variant of the manuscript objective.

Four train-only batches calibrated the shared coefficient to 2.320784e-8.
The rule used the larger full/gated gradient norm relative to the native norm
on each batch, targeting a median ratio of 0.075 with a maximum of 0.20.
The RMS gated/full gradient ratio was 0.974212, giving D a coefficient of
2.26094e-8. The small attenuation limits separation between B and D.

Each arm used fresh AdamW, learning rate 1e-4 with 75-update warmup, betas
0.9 and 0.99, weight decay 1e-5 and EMA decay 0.99. Batch size was four.
The same seeded batch/crop, P3 geometry and FFBS path, native masks and noise,
and physical-proxy random draws were used across arms. The audit verified
identical initial parameter hashes and all 1,000 batch/condition hashes.
The per-step seed schedule and implementation are in `train.py`.
Checkpoints at 0, 100, 300, 500 and 1,000 include raw and EMA weights and
optimizer state. Their paths and hashes are in `results/training_audit.json`.

## Conditioning reconciliation

The bounded comparison used 18 held-out panel entries with matched noise at
timesteps 25 and 49. Corrected P0, original P0, corrected J3 and the compatible
native-MSE checkpoint were compared with correct, shifted, shuffled, state-only
absent and fully absent conditions. State-only absence retained geometry and
zeroed state tokens. Native generation used six entries, one per original
stratum, at CFG 1 and MAR 18.

Corrected P0 latent MSE at t=49 was 0.09007 with correct paths and 0.09239 with
shifted paths. At t=25 it was 0.02505 and 0.02570. Native generated
contact-height agreement with the correct fixed plan was 0.807 with correct
conditioning and 0.775 with shifted conditioning. These small comparisons
support useful responsiveness while leaving timing execution imperfect.
The complete per-case comparison is in `reconciliation.json`.

## Evaluation and statistics

The held-out panel contains 21 entries from 20 source motions after merging
mirrored IDs and repeated source IDs. It draws three entries per historical
stratum and adds three sliding or shuffling validation examples. No source ID
overlapped the training split. Two matched generation draws were evaluated for
each setting. Raw and EMA weights were evaluated at CFG 1 and 4.5, MAR 18,
native 50-step DDPM and temperature 1. P0 is its corrected EMA initialization.

Recorded plans use frozen P3 posterior geometry and temporal paths from the
reference motion. Text plans use the frozen text prior. Manual templates and
their shifted versions supply external state interventions. Constant standing
and sliding templates do not change under phase shift. These plans are
controlled inputs to the generator, with no independent physical-contact
annotations. Their geometric feasibility has not been independently verified.

Support speed uses horizontal displacement of the prescribed destination
support point over adjacent 20 Hz frames. STICK, SLIDE and FREE follow the
production transition classifier. Grounding uses absolute support height below
5 cm at both endpoints. Episode displacement is the endpoint horizontal
distance over each contiguous sticking episode. Drift is the speed of a
five-frame moving-average support trajectory and jitter is the horizontal
high-pass residual. Root cancellation compares support velocity with root and
relative support velocity. Contact timing uses nearest matching height-threshold
onsets and releases, capped at 0.5 s. The threshold counts penetration as
contact, so penetration is reported separately. Air clearance, pitch, height,
movement, contact occupancy and CLIP motion-text cosine are included in the
per-motion table. Inferred-state metrics are reported separately.

Source means average repeated draws and mirrored or repeated source entries.
Paired 95% intervals use 5,000 source-cluster bootstrap resamples. Counts vary
when a source has no eligible transitions. Intervals describe source-panel
uncertainty conditional on one training seed. They do not measure variation
across training runs. The provisional movement warning is a reduction greater
than 10% against A. It is a screening threshold.

## Interpretation

At CFG 1, recorded-plan grounded sticking speed was 25.8 cm/s for A,
17.1 for B, 18.3 for C and 16.6 for D. The inferred-plan metric was
around 7 cm/s for the physical arms, illustrating why fixed prescribed
states matter. Inferred flat-sticking occupancy was 0.649 for A and 0.719
for C, while the common prescribed occupancy was 0.602. Recorded-plan cancellation was approximately 0.475 for
all three physical arms. C had 0.0192 m mean absolute contact height
versus 0.0188 m for B and 0.0240 m for A. Penetration was 0.00833 m
for C and 0.00826 m for B. CLIP cosine was 0.528 and 0.523 respectively.

C's manual-plan agreement advantage at CFG 1 was −0.0177 for the
unshifted template and +0.0349 for the shifted template. The paired
C−B difference in unshifted agreement advantage was +0.0013
[−0.0021, +0.0049]. The timing advantage difference was +0.0031 s
[−0.0032, +0.0104] on 14 sources. This does not establish improved
temporal execution. Raw-weight C−B sticking differences on recorded
plans were +0.46 cm/s at CFG 1 and +3.92 cm/s at CFG 4.5, both with
intervals spanning zero. The raw text-plan CFG 4.5 difference was
−2.04 cm/s [−4.67, +0.70], while EMA gave +1.73 cm/s
[−1.61, +5.94].

Mean actual optimizer update L2 was 0.07004 for A and approximately
0.07010 for B, C and D. The last-100 native MSE means were 0.005184
for A and approximately 0.005186 for the physical arms. Similar global
update norms do not establish equal physical update directions.

The selective gate leaves height and pitch supervision active and retains
zero velocity targets on sticking transitions. Its modest movement gains
over B and D at CFG 1 coexist with slightly worse sticking. D attenuated
the physical gradient by only about 2.6%, so this campaign provides a
narrow comparison with ordinary attenuation. The evidence does not
support promoting C as a successful replacement.

The smallest useful follow-up is a second matched training seed with
prespecified physical and movement margins and independently verified
contact intervals. If the suppression pattern replicates, investigate the
retained sticking and height/pitch terms before expanding the training
campaign.

## Limitations and next action

The panel is small and contains only a few examples per stratum. P3-derived
labels can disagree with physical contact. CLIP cosine is a semantic proxy and
cannot establish motion quality on its own. Manual shifts are no-ops for
constant plans. Missing transitions reduce paired sample counts. Sampling
seeds are matched across arms within each setting, while CFG changes the
sampler call shape and can alter subsequent noise streams.

This experiment tests one coefficient and one training seed. It cannot
establish an optimal weighting or rule out benefits under other training
budgets. Lower NLL alone does not demonstrate physical learning. The gate
changes height/pitch neither directly nor by construction, and the optimizer
can still reduce motion through the retained terms.

## Artifacts

The exact protocol is in `protocol.json`. Training logs, configurations,
checkpoint hashes, per-motion CSV, paired statistics and category comparisons
are under `results/`. Quantitative tables are in
[`results/quantitative_tables.md`](results/quantitative_tables.md).
The full raw/EMA, plan and CFG comparisons are in the compressed statistics
and CSV tables. Server-side checkpoints, example tensors and videos are under
`/disk3/jaehoon/velocity_gated_physics_training_20261220`. Reproduction commands
are in `README.md`. The [video index](VIDEO_INDEX.md) lists verified
server paths and checksums are in `results/verification.json`.
