# Frozen native AE recovery audit

## Progress / verified inputs

This investigation is on `research/first-principles-ae-recovery`, branched from the latest robust-physics audit (`a77309dccb9253ff1565c97202429d5e77d56140`). The existing checkout was left untouched because it has unrelated user changes.

The two required input arrays were extracted from commit `1f7d1e591cb10744174333f363a933064f03ad6f`. Their compressed-file hashes differ from the supplied values because those values are Git blob IDs; the Git object IDs match the supplied blob IDs. Both arrays have 64 rows, identical motion IDs in identical order, and identical lengths. `ric` is `[64,196,67]`; contact states are `[64,2,196]`.

The mature native AE is `/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar`, SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`, matching the mature-continuation manifest. Canonical `Mean.npy` and `Std.npy` match manifest hashes `b90becd7…` and `3a56040b…`. A forward-only check produced latent shape `[1,512,49]` and reconstructed shape `[1,196,67]`; parameters are frozen and outputs finite. I did not use the separately archived native matched-AE checkpoint because its hash differs from the mature AE specified for this study.

The calibrated observation scales in `results/contact_model/training.json` match the values specified in the task. GPU availability is verified: four RTX A6000 devices are visible and idle.

## Review of prior evidence

The latest report `research/robust-physics-overnight/REPORT.md` distinguishes a one-step generator-parameter intervention from recovery of known injected errors. Its nonzero gradients and physical-loss reductions do not establish recovery. This task therefore reproduces the source-known Stage 3 corruption control and measures AE reconstruction and corruption propagation before latent optimization. Previous frozen-decoder gradient audits and generated-motion contact interventions are context only; neither tests whether a known, localized recorded-motion corruption is recovered.

## Results

### Stage 3 reproduction

The direct motion-space quadratic was reproduced over both corruption signs,
31 source motions, and all three requested reconstruction scales. At 10 mm,
the source-median results closely match the supplied reference:

| Case | STICK speed before → after (m/s) | Whole-body horizontal velocity RMSE before → after (m/s) |
|---|---:|---:|
| Clean | 0.025 → 0.010 | 0.000 → 0.012 |
| Foot drift | 0.201 → 0.092 | 0.060 → 0.095 |
| Root drift | 0.201 → 0.092 | 0.200 → 0.105 |
| Foot jitter | 0.201 → 0.052 | 0.060 → 0.054 |
| Root jitter | 0.201 → 0.052 | 0.200 → 0.142 |

For foot drift, whole-body velocity error worsened in all 62 signed source
cases, despite reducing STICK speed. That is the matched restricted-coordinate
control to which the AE results will be compared. Source-level bootstrap
summaries for every case and sigma are in
[`stage3_aggregate.csv`](results/stage3_aggregate.csv); all signed source rows
are in [`stage3_motion_space_per_source.csv`](results/stage3_motion_space_per_source.csv).

### Normalization correction rerun — authoritative Stage 4 results

At original Stage 4/5 commit `96de98c`, the Stage 4 latent optimizer and gradient audit passed `ae.decode(z) * std + mean` into `physical_nll()`. That function already applies `decoded * std + mean`, so those two audits evaluated a second, unintended denormalization. The four affected call sites are fixed in the current branch; the main training implementation was already correct. The frozen AE, input panel, contact states, scales, optimizer, 100-step schedule and RNG conditions were retained. Old server CSVs were preserved under `/disk2/janine/physmard_ae_recovery/double_denorm_96de98c/`.

The corrected oracle comparison now shows a **mixed** result. Relative to oracle clean reconstruction only, oracle clean reconstruction plus physical likelihood reduced the target STICK RMS speed and accumulated drift for all four injected-corruption families in both panels. Whole-body horizontal velocity RMSE, root-trajectory RMSE, root-relative joint-velocity RMSE and maximum outside-episode excursion all increased; source-bootstrap intervals for these changes are in [`stage4_oracle_bugfix_comparison.csv`](../first-principles-denoiser-recovery/results/stage4_oracle_bugfix_comparison.csv). The exact per-source paired differences and 95% intervals are also in [`stage4_oracle_paired.csv`](../first-principles-denoiser-recovery/results/stage4_oracle_paired.csv).

For the archived panel, corrected B−A STICK RMS changes across foot drift / root drift / foot jitter / root jitter were −31.4 / −32.0 / −31.4 / −32.7 mm/s. Whole-body horizontal velocity RMSE increased by +12.2 / +13.3 / +13.8 / +13.0 mm/s. For the diagnostic panel the corresponding STICK changes were −25.4 / −26.0 / −25.8 / −25.7 mm/s and body-velocity changes were +10.6 / +10.9 / +11.1 / +10.7 mm/s. Thus the old conclusion that physics worsened both STICK error and body fidelity is **reversed for STICK error** and **retained for body fidelity**. The clean negative control also changed: STICK RMS fell, while body-velocity and root-trajectory errors rose.

The previously reported diagnostic-panel oracle trajectory reversal is gone. Excluding clean controls, its mean target STICK RMS for `oracle_clean_proximity_full_physics` fell from 163.5 mm/s at step 0 to 45.5, 27.2, 16.3, 12.9, 12.0 and 11.9 mm/s at steps 10, 20, 40, 60, 80 and 100. Physical velocity NLL improved from −211.74 to −220.97 and full physical NLL from −788.46 to −803.80; these are batch-level values repeated across source rows and were not treated as independent source observations. Whole-body velocity RMSE rose from 36.9 to 49.4 mm/s. AIR foot speed remained near 1.93 m/s; SLIDE support speed changed from 0.206 to 0.201 m/s. The detailed stepwise means, source-bootstrap intervals, and all existing arms are in [`stage4_optimization_bugfix_comparison.csv`](../first-principles-denoiser-recovery/results/stage4_optimization_bugfix_comparison.csv); corrected trajectories are in [`stage4_archived_per_source.csv.gz`](results/stage4_archived_per_source.csv.gz) and [`stage4_diagnostic_per_source.csv.gz`](results/stage4_diagnostic_per_source.csv.gz).

Corrected initial latent-gradient norms also changed substantially. Across the original four-source gradient panels, archived velocity-gradient mean norm rose from 3.30 to 40.15 and full physical-gradient norm from 3.32 to 41.34; diagnostic velocity rose from 6.49 to 65.35 and full physical from 6.62 to 163.24. Penetration gradients, previously zero in the selected outputs, are now nonzero. Corrected per-source values are in [`archived_gradient_attribution.csv`](results/archived_gradient_attribution.csv) and [`diagnostic_gradient_attribution.csv`](results/diagnostic_gradient_attribution.csv). The Stage 4 paired, optimization-trajectory, root/relative and temporal-locality plots were regenerated from corrected results. Server-side original/corrected trajectory and gradient hashes are recorded in [`normalization_bugfix_server_backup.sha256`](results/normalization_bugfix_server_backup.sha256).

### AE reconstruction floor and corruption propagation

The archived and diagnostic panels remain separate. Median clean-reconstruction
world-position RMSE was 8.7 mm for archived assignments (31 sources) and
11.1 mm for diagnostic Viterbi assignments (18 sources). Median horizontal
world-velocity RMSE was 0.019 and 0.024 m/s, respectively. Median AE-added
target STICK support speed was 0.036 m/s on both panels, and median bone-length
RMSE against the recording was about 14 mm. These are reconstruction-floor
deviations, not automatically realism failures; the recordings are the
reference, not independently verified physical ground truth.

Before optimization, root and foot corruption injections are matched in
world-space support velocity on all six selected edges: across both panels,
the maximum per-case vector discrepancy is `9.54e-6 m/s`, and injected RMS
speed is 0.200 m/s. After encode/decode, median STICK RMS is:

| Panel | Corruption | Input RMS | After AE RMS | Median AE root shift |
|---|---|---:|---:|---:|
| Archived | Foot drift | 0.200 | 0.198 | 0.4 mm |
| Archived | Root drift | 0.200 | 0.197 | 54.8 mm |
| Archived | Foot jitter | 0.200 | 0.107 | 0.2 mm |
| Archived | Root jitter | 0.200 | 0.116 | 1.9 mm |
| Diagnostic | Foot drift | 0.200 | 0.199 | 0.4 mm |
| Diagnostic | Root drift | 0.200 | 0.197 | 49.0 mm |
| Diagnostic | Foot jitter | 0.200 | 0.102 | 0.2 mm |
| Diagnostic | Root jitter | 0.200 | 0.128 | 1.8 mm |

The AE therefore preserves sustained errors and attenuates alternating jitter
before any physical optimization. Root drift spreads into relative-body
coordinates: median upper-body displacement is 28–32 mm and both feet move
with the root, as expected from root-position reconstruction. Foot-only drift
changes the decoded root by under 0.5 mm at the median, but causes small
opposite-foot/upper-body changes. The temporal maximum outside the selected
interval is about 3 cm for sustained drift, partly because the defined
centered, endpoint-carried offset has a persistent post-episode displacement;
this is not evidence of convolutional leakage alone.

The frozen AE and contact models were not updated. Normalization/padding were
verified: raw zero padding is converted to standardized zero before encoding,
then valid lengths mask physical metrics. Padded ankle-to-toe collapse is
excluded from support calculations by extending the last valid foot pose;
valid decoded joints are untouched. Counts of degenerate valid foot frames are
zero in the recorded floor and propagation outputs.

Per-source floor, propagation, and exact raw injection checks are available in
[`ae_floor_per_source.csv`](results/ae_floor_per_source.csv),
[`ae_corruption_propagation_per_source.csv`](results/ae_corruption_propagation_per_source.csv),
and [`corruption_validation.csv`](results/corruption_validation.csv). The
source-bootstrap aggregate is
[`ae_propagation_aggregate.csv`](results/ae_propagation_aggregate.csv); the
plot [`ae_corruption_propagation.png`](results/ae_corruption_propagation.png)
contrasts sustained drift with jitter.

### Frozen latent optimization (original double-denormalized run; superseded above)

The completed sweep uses 100 Adam steps at learning rate 0.01 from the
encoded corrupted motion. All AE parameters remain frozen. Optimization was
batched over each panel; archived and Viterbi-contact panels were kept
separate. The physical term is the existing Gaussian `physical_nll` with
`c_PIDM=0.0003890523122530724`, effective variance `0.01416739659238634`,
and the repository-calibrated component scales. There is no diffusion VLB
here. The native horizontal proximity term is the Stage 3 10 mm coordinate
metric over root displacement x/z and both ankle/toe x/z coordinates; other
decoder coordinates remain free. A separate latent proximity uses per-channel
clean-latent standard deviation. Oracle variants use the known original
recording only as a diagnostic reference.

Matched correction is defined as relative reduction in **RMS 2D horizontal
support speed** over the six selected persistent-STICK edges, with each
source required to reach the target for both corruption signs. Bootstrap
units are original sources; signs are averaged within source. This is stricter
than counting each sign independently. At 100 steps, for the ordinary
native-coordinate proximity plus full physical likelihood, the fractions
reaching 10% were:

| Corruption | Archived states | Diagnostic Viterbi |
|---|---:|---:|
| Foot drift | 11/31 | 4/18 |
| Root drift | 9/31 | 4/18 |
| Foot jitter | 11/31 | 9/18 |
| Root jitter | 0/31 | 0/18 |

At 25%, only 2/31 archived root-drift sources and 2/18 diagnostic foot-drift
sources met the common-both-sign criterion; no ordinary physical variant
reached 50% for all four corruption families on both signs. The 10% effects
that did occur were small: relative to the proximal-only control, physics
changed target STICK RMS speed by −3.5 mm/s (source-bootstrap 95% CI −4.7 to
−2.1) for archived foot drift and −4.1 mm/s (−6.0 to −2.0) for archived foot
jitter. Diagnostic-panel values were −2.8 mm/s (−4.3 to −1.0) and −4.1 mm/s
(−7.3 to −0.7), respectively. This is statistically consistent in these
paired panels but modest next to the roughly 0.20 m/s injected error.
No corrupted signed case had initial AE STICK RMS below 0.01 m/s, and no
trajectory row contained an infinite value. The unregularized physical-only
variant nevertheless became practically unstable: some step-100 root paths
exceeded 30 m archived and 21 m diagnostic, with large reconstruction error.
This is an unconstrained-objective failure, not a nonfinite numerical failure.

The same paired comparison shows collateral cost. For archived foot drift,
whole-body horizontal velocity RMSE increased by 7.5 mm/s (95% CI 5.8–9.6)
and root-relative joint speed increased by 0.8 mm/s (0.5–1.1) versus
proximal-only. Diagnostic values were +7.3 mm/s (6.2–8.5) and +0.7 mm/s
(0.5–0.9). Root drift did not lower STICK RMS on average; root-jitter physics
increased it by 3.2 mm/s (1.4–5.1) archived and 3.7 mm/s (2.2–5.6)
diagnostic. The point estimates and source-bootstrap intervals for every
method, corruption, metric, and panel are in
[`stage4_paired_differences.csv`](results/stage4_paired_differences.csv).
The source-bootstrap trade-off with paired 95% intervals is plotted in
[`stage4_sticking_vs_collateral.png`](results/stage4_sticking_vs_collateral.png);
the end-point scatter is in
[`stage4_tradeoff.png`](results/stage4_tradeoff.png). Optimization trajectories
for foot drift and jitter are shown in
[`stage4_optimization_trajectories.png`](results/stage4_optimization_trajectories.png).

Restricting velocity-only optimization to latent tokens overlapping the
episode reduced collateral change: for archived foot drift, whole-body
horizontal velocity RMSE changed by +0.6 mm/s (0.2–1.0) and target STICK RMS
by −3.2 mm/s (−4.5 to −1.6). The diagnostic panel gave +0.8 mm/s (0.3–1.4)
and −2.6 mm/s (−4.1 to −0.9). It did not materially increase the fraction
reaching 10%, and its outside-episode excursion was smaller than the
all-token counterpart. This supports better locality, not a strong recovery
mechanism.

Latent-space proximity did not solve the trade-off: it reached fewer 10%
targets and increased global velocity error. The clean-reference oracle was
different. Oracle clean proximity plus physics reached 10% in 29/31 archived
and 18/18 diagnostic foot-drift sources and frequently reached 25% and 50%.
That method also increased whole-body velocity error relative to the
proximal-only baseline in foot drift. Oracle clean reconstruction-only
provided an additional control. Together these results show that useful
corrections are expressible through the decoder when the objective knows the
clean source, while the physical-only objective cannot identify how to
allocate the correction from contact velocity alone.

The physical-only control was unstable as a motion reconstruction: by step
100 its root-path change was metres and its world-velocity error was far
larger than the other variants. This is expected for an objective with no
source-preserving term and is not evidence that a useful constrained update
must behave that way. The clean negative control also changed under
physics-plus-proximity, so physical loss can modify an uncorrupted recording
even with no injected error.

### First-order gradient attribution (original double-denormalized run; superseded above)

For four sources per panel, the initial physical gradients were separated
into velocity, height, pitch, penetration, and full components. The latent
direction used a fixed 0.01 RMS step in latent coordinates. For a matched
comparison, the direct native-motion gradient was rescaled to produce the
same RMS decoded world-joint displacement. The archive and diagnostic results
are exploratory (four source motions each), not population estimates.

For the velocity component, root displacement RMS was about 25 mm in both
directions on the archived panel (AE-mediated 25.0 mm; direct motion 26.8 mm)
and about 68 mm on the diagnostic panel (67.6 vs 68.5 mm). At the same decoded
joint-displacement magnitude, the relative support-velocity change was larger
through the latent decoder: 0.257 vs 0.015 m/s archived and 0.125 vs 0.005
m/s diagnostic. The support/root decomposition was computed in world
coordinates, including heading changes; relative velocity is the support
change minus root change, so the identity closes numerically by construction.

Signed projections show that the local physical gradient is not a source
recovery direction. On the archived subset, the AE-mediated relative-foot
projection onto the injected direction was +0.144 m/s for negative foot drift
and −0.159 m/s for positive foot drift; root drift was nearly the same (+0.151
and −0.152 m/s). Diagnostic-panel projections show the same sign reversal
(foot drift +0.041/−0.052; root drift +0.047/−0.047 m/s). Positive means the
local step follows the injected error; negative means it opposes it. Thus the
physical gradient moves against one corruption sign and with the other,
regardless of whether the same support-velocity error came from root or foot.
The average signed projection is near zero. The decoder Jacobian amplifies
support motion relative to a direct native gradient at equal decoded
displacement, but does not identify corruption source or recover the clean
motion. It also creates root, opposite-foot, upper-body, and distant-frame
changes. This is a local four-source result, with signs kept paired within
source.

The signed root/relative projections against the injected-error direction,
per-source local movement, and component values are recorded in
[`archived_gradient_attribution.csv`](results/archived_gradient_attribution.csv)
and [`diagnostic_gradient_attribution.csv`](results/diagnostic_gradient_attribution.csv).
The root-relative comparison and outside-episode locality figures are
[`stage4_gradient_root_relative.png`](results/stage4_gradient_root_relative.png)
and [`stage4_temporal_locality.png`](results/stage4_temporal_locality.png).
Finite-difference checks at the fixed 0.01 latent-RMS direction had about 2%
relative error for the world-recovery JVP and 4% for the decoded native
motion at the largest tested step. Smaller steps became roundoff dominated in
float32. This validates local JVP use at that step only; it does not validate
finite optimizer trajectories.

### Original Stage 4 decision (superseded by normalization correction)

1. **Does the AE preserve or redistribute corruption? — Directly demonstrated.**
   Sustained foot and root errors survive encode/decode at nearly their
   original support-speed magnitude. Foot-only corruption scarcely moves the
   reconstructed root; root corruption produces substantial global movement
   in feet and upper body. The AE attenuates alternating jitter before
   optimization.
2. **Does the AE floor contribute sliding/jitter? — Directly demonstrated as
   reconstruction deviation.** The reconstructed clean panels have about
   0.036 m/s selected STICK support speed and 14 mm bone-length RMSE median.
   These are not independently annotated physical errors; the recording is
   only a source reference.
3. **Can frozen-decoder optimization correct slip and preserve motion? —
   Supported but limited.** Ordinary physical plus source-proximity produces
   small mean reductions and worse whole-body velocity RMSE. Local tokens
   lower collateral change but do not make 25–50% correction broadly
   attainable. Oracle clean reconstruction makes large corrections possible.
4. **Does the AE amplify or mitigate redistribution versus Stage 3? —
   Supported but limited.** Stage 3 reaches much larger corrections under its
   exact quadratic solution; ordinary AE optimization rarely reaches common
   25% support-speed reduction. The decoder Jacobian magnifies local support
   velocity changes relative to a direct gradient, but the signed
   perturbation test shows that it does not recover the injected error or
   distinguish root from foot origin. It therefore changes the available
   correction direction without resolving the physical-likelihood ambiguity.
5. **Does drift differ from jitter? — Directly demonstrated for propagation;
   supported for optimization.** The AE preserves sustained errors but
   roughly halves jitter RMS before any optimization. Subsequent physical
   optimization makes only small additional reductions, with different root
   drift/jitter responses.
6. **Does decoder-gradient coupling move unrelated joints/frames? — Directly
   demonstrated locally, with limited sample size.** JVPs show root, opposite
   foot, upper-body, and outside-episode changes. The temporal-token mask
   reduces, but does not eliminate, collateral movement.
7. **Does an oracle clean target resolve ambiguity? — Directly demonstrated
   diagnostically.** It yields broad 10–50% correction, confirming that the
   decoder has useful directions and that source information in the
   reconstruction objective is consequential. This is not a deployable
   objective.
8. **Is the AE a plausible contributor to generator suppression? — Plausible,
   not established.** It attenuates jitter and its Jacobian changes the
   physical-gradient direction, but the observed generator-parameter
   suppression was not tested here. Most ordinary latent corrections are
   modest, and exact recovery depends strongly on the reconstruction
   reference.
9. **Proceed to Stage 5? — Yes, as an isolation experiment.** The evidence
   does not justify a representation change or establish the AE as the
   primary failure. A frozen-denoiser study is the next useful boundary test:
   it can determine whether denoiser constraints further rotate or suppress
   the already weak source-free physical correction. Do not interpret it as
   a generator-level causal answer.

### Reproduction and files

The correction rerun used these existing entry points from repository root:

```bash
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-ae-recovery/stage3_ae_recovery.py --stage optimize --panel archived --device cuda:0 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-ae-recovery/stage3_ae_recovery.py --stage optimize --panel diagnostic --device cuda:1 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=research/first-principles-ae-recovery:. \
  /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-ae-recovery/stage4_gradient_attribution.py --panel archived --device cuda:2 --sources 4 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=research/first-principles-ae-recovery:. \
  /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-ae-recovery/stage4_gradient_attribution.py --panel diagnostic --device cuda:3 --sources 4 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-ae-recovery/summarize_stage4.py --root /disk2/janine/physmard_ae_recovery/corrected_00de0ac --out research/first-principles-ae-recovery/results
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-ae-recovery/plot_stage4.py
PYTHONPATH=research/first-principles-ae-recovery:. \
  /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python \
  research/first-principles-denoiser-recovery/stage5_oracle_followup.py
```

Representative gradient decomposition and aggregate/plot commands are in the
same directory. Large input arrays, model checkpoint, and full uncompressed
trajectories remain on the server under `/disk2/janine/physmard_ae_recovery/`.
Compact corrected source-level trajectories are compressed in the repository
results; raw motion arrays and checkpoints are not committed. The Stage 3
motion-space controls and Stage 4 AE floor/corruption propagation do not call
`physical_nll()` and were reused unchanged. No neural network was trained and
no production likelihood or model code was changed.
