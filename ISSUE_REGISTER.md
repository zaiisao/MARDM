# PhysMARD — persistent issue register

**Revision:** 1.0 | **As of:** 2026-12-19 (Asia/Taipei)
**Primary repository:** [zaiisao/MARDM](https://github.com/zaiisao/MARDM) | **Historical research:** [zaiisao/PhysMARD](https://github.com/zaiisao/PhysMARD)
**Baseline:** the 18 IDs agreed in the project conversation. **Current inventory: 31 open records (18 retained + 13 added).** These are *not* 31 independent bugs or proven root causes. Status breakdown: **18 CONFIRMED, 5 PARTIAL, 5 HYPOTHESIS, 3 GAP**. The resolved/mitigated archive contains 21 scoped records.

**Goal:** generate physically credible motion that preserves meaningful text-conditioned human movement, while correcting physical imperfections in noisy recordings. A lower residual, slower motion, stronger attention, or passing unit tests alone is not success.

## 1. How to maintain this file

- Keep every ID stable forever. Never renumber, delete, or reuse one. New issues get the next ID in the relevant family. Record a merge/duplicate relationship rather than deleting either ID.
- Status vocabulary: **CONFIRMED** = observed defect, mathematical property or reproducible limitation within a stated scope; **PARTIAL** = meaningful progress but closure criterion unmet; **HYPOTHESIS** = mechanism or modeling choice not causally established; **GAP** = missing validation/experiment; **RESOLVED (SCOPED)** = a specific fix verified on a named branch/contract; **DEFERRED/REJECTED** = historical approach not pursued, not a cure for the underlying issue.
- Priority: P0 = invalidates interpretation or blocks meaningful conditioning; P1 = physical outcome or major modeling bottleneck; P2 = downstream integration, coverage, or improvement to address after P0. Priority does not encode certainty.
- Every experiment must declare targeted issue IDs, pinned commit/checkpoints, exact objective and reductions, dataset/panel/masks/noise/seed, expected intervention, comparator, outcome, and artifacts. Update entries even for negative results.
- Closure requires empirical evidence against the listed criteria and no regression on dependent issues. A fix that merely passes an isolated test remains branch-scoped; a different experiment branch must establish parity before inheriting the status.
- Proposed quantitative thresholds in this file are acceptance criteria to pre-register, not achieved results. Use motion-/source-clustered paired bootstrap CIs, distinguish generation-seed from training-seed uncertainty, and validate on independent held-out data. Do not use velocity-defined contact classifications alone to judge velocity adherence.
- Source keys such as [S01] refer to the evidence index in §8. Branch links are point-in-time references; blob hashes for retrieved reports are included in the appendix so future edits can be detected. Reported numbers are experiment-specific, not pooled across incompatible protocols.

## 2. Open inventory

| ID | Issue | Status | Priority | Main dependencies |
|---|---|---|---|---|
| CC-01 | Conditioning sensitivity deteriorates in VLB continuation | CONFIRMED | P0 | LO-01, LO-03, TE-07 |
| CC-02 | Correct contact timing has weak/inconsistent reconstruction advantage | CONFIRMED | P0 | LO-05, CP-02, TE-07 |
| CC-03 | Oracle contact timing is not reliably executed by complete generation | CONFIRMED | P0 | CC-01, CC-02, MR-04, TE-01 |
| CC-04 | Within-token contact order may be poorly represented or utilized | HYPOTHESIS | P1 | CC-02, LO-02 |
| LO-01 | VLB coefficients concentrate on low-noise timesteps | CONFIRMED | P0 | LO-03, TE-07 |
| LO-02 | VLB/physical gradients conflict on contact-order parameters | CONFIRMED | P1 | LO-03, TE-07 |
| LO-03 | Objective/optimizer gradient allocation is unresolved | HYPOTHESIS | P0 | LO-01, LO-02, TE-07 |
| LO-04 | Motion suppression is a low-physics-loss solution | CONFIRMED | P0 | LO-07, MR-04 |
| LO-05 | Recorded latent and MAR context may substitute for contact information | HYPOTHESIS | P0 | CC-02, TE-01 |
| LO-06 | Diffusion variance is not a calibrated physical-proxy variance | PARTIAL | P1 | LO-07, PE-04 |
| LO-07 | Desired physical distribution vs joint objective vs proxy NLL not equivalent | HYPOTHESIS | P0 | LO-04, LO-06, TE-01 |
| LO-08 | Geometry-gradient ownership differs across designs/branches | PARTIAL | P1 | CP-02, TE-06 |
| PE-01 | Prescribed sticking still slips when grounded | CONFIRMED | P0 | CC-03, MR-04 |
| PE-02 | Prescribed airborne states often remain grounded | CONFIRMED | P0 | CC-03, CP-03 |
| PE-03 | Sticking, sliding and free motion not reliably distinguished | CONFIRMED | P1 | CC-02, LO-04, CP-01 |
| PE-04 | Generated physical residual distributions remain miscalibrated | CONFIRMED | P0 | PE-01–03, LO-06, TE-01, TE-04 |
| PE-05 | Penetration not consistently reduced by tested unilateral likelihood | PARTIAL | P1 | CP-03, TE-04 |
| CP-01 | Contact prior weak on fine-grained timing, laterality and action semantics | PARTIAL | P1 | CC-03 |
| CP-02 | Posterior/contact geometry and fitted tolerance validity unresolved | HYPOTHESIS | P1 | CP-03, TE-04, TE-05 |
| CP-03 | Fixed ground plane / support landmark may misrepresent the intended surface | CONFIRMED | P1 | CP-02, PE-02, PE-05 |
| MR-01 | Native AE/representation introduces reconstruction and coordination error | PARTIAL | P1 | MR-03, MR-04 |
| MR-02 | CAWD not validated with recovered conditioning and production joint objective | GAP | P2 | CC-02, CC-03, TE-06 |
| MR-03 | CAWD AE improvement does not transfer to a better physics optimization trade-off | CONFIRMED | P1 | MR-01, MR-04, LO-04 |
| MR-04 | Root, rotation and relative-foot errors fail to cancel in full generation | CONFIRMED | P1 | CC-03, LO-04, TE-01 |
| TE-01 | Training-proxy physical improvements do not reliably transfer to sampling | CONFIRMED | P0 | LO-05, LO-07, MR-04, TE-03 |
| TE-02 | Metrics and perceptual quality not comprehensively reconciled | GAP | P1 | TE-04, TE-05 |
| TE-03 | CFG/sampler context changes physical quality and downstream propagation | CONFIRMED | P1 | TE-01, MR-04 |
| TE-04 | Contact reassignment and metric-support selection can hide physical failure | CONFIRMED | P0 | CP-02, CP-03, PE-04 |
| TE-05 | Independent unit/integration acceptance remains incomplete | GAP | P1 | TE-06 |
| TE-06 | Verified fixes are not guaranteed carried onto later research branches | CONFIRMED | P0 | TE-05, TE-07 |
| TE-07 | Latest loss-isolation experiment deviates from the intended production contract | CONFIRMED | P0 | TE-06, LO-01, CC-02 |

**Count convention:** original 18 IDs remain open; new IDs are LO-06–08, PE-04–05, CP-03, MR-03–04, TE-03–07. The register separates an observed outcome from a potential cause so closing one does not incorrectly close the other. Table and detailed entries below are the authoritative count.

## 3. Detailed records

### Contact conditioning

#### CC-01 — Conditioning sensitivity regression
- **Evidence:** [S01] P0→J3 manual-versus-shifted denoiser L2 changes: walking 0.0558→0.0099, running 0.0536→0.0137, jumping 1.2655→0.2312, sliding 0.2805→0.1489 at t=25, using fixed Gaussian input. [S02] six-arm walking CFG=1 result: native MSE arm B 0.347 vs VLB arm C 0.257 (−25.9%) in manual-versus-unconditioned latent metric.
- **Attempted fixes:** S2-B near-inactive attention recovered via P0 aligned-local attention, ordered state projection, demanding examples, trainable head and faster EMA. Restoration of demanding masks alone in VLB arm E was ineffective (0.259 vs 0.257). This is qualified by TE-07; the sensitivity metric includes dropping geometry and is not a timing-specific causal measure.
- **Close when:** identical geometry and paired state-only interventions show stable correct-vs-shifted sensitivity through joint continuation, with improved semantic adherence and no movement collapse across prompts/CFG. Compare raw and EMA, and intermediate checkpoints. Do not equate increased output difference with success.

#### CC-02 — Correct-state semantic learning
- **Evidence:** [S02] P0 at t=25, shifted-minus-correct MSE at mask fractions 25/50/75/100% = −0.00025/−0.00037/−0.00022/+0.00001. All masking increases sensitivity but does not clearly favor correct timing. The new audit shows these were **fixed-geometry, frame-emission argmax labels**, not exact temporal posterior paths (TE-07); therefore this is a demonstrated limitation on that diagnostic, not proven universal failure for oracle states.
- **Attempts:** correct/shuffled/shifted plans, demanded training, local attention, explicit ordered state projection. P0 prior-versus-no-condition differences show information transmission but not correct interpretation.
- **Close when:** correct independently justified/temporal-posterior state paths beat shifted/shuffled paths on held-out high-noise reconstruction and decoded local physical adherence; positive paired advantage in changed-state regions, no deterioration in unchanged body regions, and preserved prompt/motion quality. Do not require wrong states to reconstruct an incompatible target.

#### CC-03 — Timing execution under complete sampling
- **Evidence:** [S01] 16 matched seeds, 5 prompts, CFG 1/4.5. Walking and running best phase-shift cross-correlation lag 0 despite intended shifts +12/+7 frames. P0 jumping best lag +20 for requested +25, but lag search was capped at ±20; not proof of exact adherence. J3 jump best lag 0. Manual grounding/airborne metrics still poor.
- **Attempts:** manual oracle, prior, shifted, shuffled, absent; inference-time guided and posthoc oracle tests [S03,S04] show the residual can affect motion, not that learned condition execution works.
- **Close when:** supplied phase shift predictably shifts actual contact events (per-foot onset/release timing, lag error vs known shift), correct plan has better adherence than matched shifted/shuffled plan, and text/locomotion preserved. Evaluate transition episodes rather than only a mean output difference.

#### CC-04 — Within-token phase utilization
- **Evidence:** contact adapter pools four state frames plus a centered ordered projection. [S02] VLB vs velocity-gradient cosine −0.419 on ordered projection in a single diagnostic. This is not proof of information loss in the adapter or AE.
- **Attempts:** ordered projection, local aligned attention, BWDR/CAWD stride-4 work (MR-01/03). CAWD removes BWDR-specific boundary spikes without changing stride, so stride alone is not established as the culprit.
- **Close when:** stagewise per-token phase permutations holding occupancy fixed yield correct frame-local outputs, and within-token event timing is measurably recoverable at AE and denoiser outputs. If no loss is detected, close as hypothesis rejected.

### Loss and optimization

#### LO-01 — VLB timestep weighting and optimization
- **Evidence:** production 50-step cosine schedule, direct-z0 Gaussian VLB with clipped posterior endpoint; coefficients w0=421.1606, w25=0.057246, ratio ~7357. Sum coefficient share t=0–4 97.536%, t=25–49 0.0690%. This is coefficient mass, not measured gradient mass. [S02] B→C sensitivity declines with VLB, but arms differ in reduction and gradient clipping interacts with scale. Exact proof that timestep weighting *alone* causes decline is outstanding.
- **Attempts:** restore PDF/NELBO scaling, demanding-mask ablation, prior PIDM weighting calibrations. Importance sampling with correct inverse probability can reduce estimator variance but cannot change expected VLB weighting; deliberately tempering weights changes the objective.
- **Close when:** matched native/VLB controls isolate timestep weighting vs sum/mean scaling, measure expected and distributed optimizer-space gradients by t, and a documented optimization/objective decision restores meaningful CC-02/03 adherence. Include correct sampling probabilities and endpoint treatment.

#### LO-02 — Gradient conflict
- **Evidence:** [S02] raw group cos(A_VLB,B_velocity) −0.419 ordered state projection; −0.069 contact QKV; +0.753 attention output. Native and B use fixed t=15, VLB samples new random t/noise; diagnostic B is a one-call masked proxy (TE-07). Earlier full-geometry audit [S05] generator A/B cosine ~0.016, geometry B/−C −0.199. Conflict is observed but not proven universal or harmful after AdamW.
- **Attempts:** separated velocity, root-detached supervision, projection/movement-constrained objectives, phase-separated representation gradients; local improvements have not guaranteed terminal benefit.
- **Close when:** matched-timestep/noise/component gradient audits across independent batches and actual optimizer-step counterfactuals quantify direction, magnitude and semantic effect; if conflict is not material after optimizer, retire the hypothesis of conflict as root cause. Otherwise show the remedy preserves both CC-02 and physics outcomes.

#### LO-03 — Gradient magnitude and optimizer allocation
- **Evidence:** [S05] generator A ~142751 vs B ~2245 after full-geometry run; [S02] VLB/B_velocity raw ratios ~2000–3100 in group probe; J3 maximum unclipped joint norm ~379343 [S06]. Historical calibrated c_PIDM=0.0016104331 failed to maintain balance over training (median B/A 0.0114→0.00367) [S07]. Earlier ~1e-9 coefficient discussions belong to a different scale/version and must not be reused without provenance.
- **Attempts:** sequence-summed A/B, fixed tolerances, endpoint calibration, additive variance, gradient projection. Raw ratios do not directly determine AdamW parameter updates; clipping and per-group learning rates matter. The six-arm script used clip=1 and all non-CLIP params; original J3 used selected groups/no clipping.
- **Close when:** per-group actual optimizer update contributions, moments, clipping, stochastic variation and movement/conditioning effects are measured under production code; demonstrate stable useful physical contribution and preservation of data signal. No arbitrary coefficient justified only by numerical loss size.

#### LO-04 — Motion suppression and common velocity minimum
- **Evidence:** fixed-scale isotropic zero-mean velocity NLL minimizes at v=0 for STICK/SLIDE/FREE (different variances). This is not wrong for permitting free movement, but supplies no positive reward for its magnitude. [S08] CAWD complete physics arm at CFG 1 raw: near-ground speed −36.5%, root −46.8%, whole body −44.8%. [S09] corrected MAR-coupled run still disproportionately suppresses root (~23.3% vs 0–3.1% near-ground improvement).
- **Attempts:** separate velocity/root supervision, projected updates, additive variance, CAWD. Oracle-guided fixed-state correction shows slip can be reduced with swing preserved [S03], but posthoc root speed also decreases and it is not training evidence.
- **Close when:** at matched text, root travel/speeds, swing/whole-body distributions and semantics stay within preregistered equivalence margins while fixed-plan or independent geometric sticking speed, drift and adherence improve. Include nonstationary prompts; do not reward global stopping.

#### LO-05 — Conditioning shortcut through recorded inputs
- **Evidence:** at low noise z_t preserves recorded motion; partial MAR reveals additional target context. [S02] masking 100% roughly doubles P0 sensitivity at t=25 but correct-path advantage remains near zero. [S13] MDM (no AE/MAR) also shows major teacher-timing vs free-generation discrepancy. This does not prove the latent path is the sole cause.
- **Attempts:** demanding masks, high-noise emphasis, no-MAR / context tests in historical branches. Native MSE removal of demanded practice did not lower latest sensitivity on one walking panel.
- **Close when:** controlled factorial masking/noise/text/state interventions on true held-out posterior paths show whether correct-state advantage increases as other information disappears; distinguish reconstruction shortcut, weak labels and poor generator capacity. Reject this hypothesis if corrected tests show no such dependence.

#### LO-06 — Physical uncertainty schedule
- **Evidence:** [S10] latent variance normalized at t=9 rises to 8.553 at t=49 whereas reverse variance rises 61.720; sticking velocity proportionality spans ~139×, shaped by correlated adjacent position errors. [S11] held-out PDF proportional family +0.185 to +0.390 nats/DOF vs optimized constant −0.306; residual-specific additive ~−0.375 to −0.400, affine conditional ~−0.6114 P0. These calibrate proxies, not final generated samples.
- **Attempts:** PDF inverse variance, recalibrated c_PIDM, additive residual covariance, affine mean and full covariance. [S12] additive training lower NLL but still severe generated stick overdispersion. Affine fit superiority does not establish better generator gradients; distinguish marginal likelihood from expected NLL and fitted physical tolerance from denoiser uncertainty.
- **Close when:** held-out, source-split, per-residual/timestep calibration of bias/covariance and appropriate gradient objective verified, then improves actual generated residual distributions without suppression. Fixed tolerance remains a reference, not automatically a calibrated observation-noise model.

#### LO-07 — Probability target and estimator distinction
- **Evidence:** project PDF Eq. 59 starts with joint latent/geometry/state/physical evidence, then approximates contact posterior without generator, substitutes simplified diffusion objective, uses generated-physical Jensen bound with a recorded-noise denoising estimate, and drops conditional normalizer. Joint evidence, conditional evidence and expected physical NLL are different targets. Minimizing E[NLL] is not maximum-likelihood fitting of the generator's residual distribution to p_R: p_R is a virtual measurement factor, not by itself the marginal generated residual law. Gaussian mode seeking and incompatible noisy recordings can produce low loss yet poor distribution/motion. [S14,S15]
- **Attempts:** NELBO-inspired sequence-summed A, fixed tolerance B, additive variance / conditional-affine diagnostics. Work has not established a distribution-level criterion for preserving meaningful motion while correcting recorded defects.
- **Close when:** written mathematical specification states the intended distribution, conditioning and observation model, which normalization terms/approximations are retained, and which residual calibration claim is mathematically warranted. Demonstrate generation-level adherence and movement preservation; distinguish exact probability objective from deliberate surrogate.

#### LO-08 — Geometry gradient ownership / stop-gradient
- **Evidence:** [S05] removing geometry.detach() restored direct B geometry gradients: initial G1 537.6 vs G0 0.85; prior trained checkpoint 594.4 vs 0.12. [S16] verified contract intentionally retains detached direct measurement path (B posterior through conditioning only 0.08645 in tested minibatch). Current recovery branch code again detaches geometry for physical observations. Thus different branches embody different choices; neither is automatically a bug or proof of benefit.
- **Attempts:** detached vs full direct/indirect gradient audit; full gradient training. Restored gradient path does not resolve A/B imbalance or whether geometry adjusts to hide motion errors.
- **Close when:** explicit agreed contract explains whether geometry is a fixed measurement, learnable latent, or both; independent gradients and controlled comparison test geometry plausibility vs generated physical benefit. Pin the choice in every experiment manifest.

### Physical execution

#### PE-01 — Grounded prescribed sticking still slips
- **Evidence:** [S01] manual walking CFG1 grounded-stick speed P0 32.77, J3 40.33 cm/s, S2-B 23.15; fitted corrected stick component SD ~6.04 cm/s. Threshold h<5 cm is velocity-independent but counts negative penetration. State-conditioned velocity distributions still heavy-tailed [S12].
- **Attempts:** native/physical variants, CAWD, oracle correction. Distinguish persistent drift, jitter, wrong timing, and remaining actual grounded sticking.
- **Close when:** independently grounded *and externally prescribed STICK* transitions have significantly reduced speed and episode displacement with lower >5/10/20 cm/s tails, without sacrificing swing/root speed, contact coverage or semantic quality. Compare distributions, not just means.

#### PE-02 — Airborne execution failure
- **Evidence:** [S01] manual walking airborne adherence P0 26.9% vs J3 8.4%, jumping 39.6% vs 3.9%; [S12] generated air-height mean −0.0210 m vs target +0.1164 m in additive teacher panel.
- **Attempts:** air/ground state changes, full height/pitch likelihood, demanding training and oracle sequences.
- **Close when:** per-foot air intervals achieve appropriate clearance/height statistics, correct onset/release and swing velocity on externally supplied states; avoid interpreting lower overall movement or airborne foot velocity as success.

#### PE-03 — Stick/slide/free discrimination
- **Evidence:** [S06] P0 stick-vs-slide intervention shows modest speed separation; historical negative slide-minus-stick responses in local estimator [S17]. [S18] text-prior SLIDE not clearly separated from FREE. Sliding permits nonzero motion; requiring every slide to have large speed would impose a new model.
- **Attempts:** corrected 49 transition-pair semantics and distinct fitted tolerances; oracle control.
- **Close when:** matched state interventions alter appropriate support-point speed/height/pitch conditional on feasible action, with held-out state-specific distributions showing sticking is tighter than intentional sliding/free phases; preserve movement where prompt demands it.

#### PE-04 — Generated distributions do not fit the virtual physical likelihood
- **Evidence:** [S12] additive J3 stick_vx/vz standardized SD 3.47/6.57, >3 SD 7.5%/9.7%, speed >5 cm/s 49.6%; air-height bias remains. Contact height/flat pitch/slide_vx closer but heavy-tailed. Earlier project curve analysis identified within- vs between-episode dispersion and concentrated extreme residuals as relevant; exact episode arrays need reinspection before causal attribution.
- **Attempts:** constant/PIDM/additive J3, affine uncertainty diagnostics, CAWD generation and contact-state curves. Better NLL and selected tail threshold do not guarantee calibration of full component distributions.
- **Close when:** report recorded, frozen-AE, teacher/proxy and generated signed component means, SDs, quantiles, tails and per-component NLL under identical externally fixed definitions and own-plan labels; decompose episode-level variance and tails with paired source-level CIs. Compare reference Gaussian/Rayleigh where appropriate, state model assumptions, and decide acceptable calibration margins before training. Do not expect literal Gaussian marginal matching without LO-07 justification.

#### PE-05 — Penetration
- **Evidence:** [S19] PIDM-style one-sided likelihood bias −0.001482 m, sigma 0.001704 m; 1000 updates final B_penetration 0.281 nats. Near-ground penetration fraction improved 0.00408→0.00380, other independent proxies worsened, rare max joint-center depths remain ~0.34 m.
- **Attempts:** original penetration term removed, restored unilateral likelihood without inverse variance/c_PIDM, historical independent evaluation. Joint-center proxy vs true surface collision differs.
- **Close when:** correct support geometry/surface and consistent penetration proxy reductions across categories, depth quantiles and extreme cases; no motion suppression and no undesirable floating. Verify actual likelihood/gradient on fixed valid support states before reintroducing into integrated training.

### Prior, posterior and geometry

#### CP-01 — Fine-grained contact plan generation
- **Evidence:** [S18] prior is text-conditioned and broadly temporally coherent (1.63–5.94 switches/s, no state collapse), contrary to the initial blanket concern. Walk/run TV 0.052, left/right TV 0.023; stairs 30.5% both-air, sliding confuses FREE; time-homogeneous Markov transitions cannot explicitly represent phases of text such as walk-then-stop. Comparison to recorded posterior deferred.
- **Attempts:** text-conditioned prior, learned Markov sequence and exact FFBS inference. No justification to remove text or rewrite it before a generator can follow oracle states.
- **Close when:** held-out text-conditioned distributions match feasible recorded/oracle durations, unilateral/bilateral timing, laterality, speed and phase order, with better generator execution demonstrated separately from prior quality.

#### CP-02 — Posterior, geometry and tolerance adequacy
- **Evidence:** corrected transition semantics shifted P3 occupancy [S06], but likelihood-derived labels depend on the same speed being evaluated [S20]. No independent contact truth across the full corpus; default geometry and frame-emission argmax are not substitutes for the learned temporal posterior (TE-07).
- **Attempts:** geometry Gaussian VI, exact FFBS for reduced model, fitted P3 tolerances and full geometry gradient; independent 49 transition tests. A generator-free posterior is justified computationally, not exact for full generative model.
- **Close when:** geometry/support heights, contact posterior and fitted scales are validated on independent physical labels/synthetic oracles; assess posterior uncertainty, state calibration, temporal transition semantics and robustness to noisy recordings. Refit only with train data and verify held-out generalization.

#### CP-03 — Surface/ground-plane assumption
- **Evidence:** observed staircase sinking and noisy above-ground recordings in project discussion; historical endpoint audit [S21] found B6 evidence of noncanonical support levels in 25 motions. Fixed y=0 residuals near AE floor in a bounded endpoint panel do not establish correct surface for all actions.
- **Attempts:** fixed plane support points, penetration proxies, proposed reference-specific contact height. Staircase plane or mesh geometry not independently validated.
- **Close when:** establish valid surface semantics (floor, stairs/elevation, recording offset) and support landmark geometry for evaluated actions; test invariance to translation and ground-reference changes, quantify scene-dependent error separately. Avoid treating all nonzero heights as defects.

### Representation and coordination

#### MR-01 — Native representation / AE reconstruction floor
- **Evidence:** historical fixed validation panel [S22] recorded vs native AE near-ground speed 0.058→0.067 m/s and cancellation measure 0.831→0.771 (metric definition matters). BWDR pilot [S23] improved interior velocity and root trajectory but boundary velocity RMSE 1.064 vs 0.252 m/s interior. CAWD [S24] removed periodic spikes with 67D boundary-free transform and lambda=0.10, original AE loss only; phase foot velocity RMSE 0.0985–0.1078 m/s. Nonredundancy/invertibility before compression does not imply zero AE error.
- **Attempts:** separated root/local velocities, BWDR phase normalization, pooled pos/vel losses and phase-separated calibration [S25,S26,S27], CAWD.
- **Close when:** matched-budget AE reduces root, foot world position/velocity, boundary error, jerk and cancellation defects while preserving recorded motions; invertibility, dimensionality, no extra integration drift, terminal handling, crop consistency and normalization verified. CAWD passes promising AE-only gates; integration remains MR-02/03.

#### MR-02 — Integrated CAWD validation
- **Evidence:** [S28] CAWD DDPM-only 3000-update pilot; [S29] frozen tests show better low/intermediate-noise estimation but worse near-ground EMA speed at CFG1. [S08,S09] physics runs used simplified posterior/condition routes, not recovered full P0/J3 generator. No matched full recovered conditioning+production objective integration yet.
- **Attempts:** CAWD adapter and gradient parity, native training extension, corrected MAR-coupled objective. Do not discard verified representation work or assume its AE improvement fixes conditioning.
- **Close when:** after native oracle adherence improves, integrate frozen CAWD AE with same recovered conditioning, exact verified physics objective, matched settings and full physical/semantic/transmission evaluation. Compare against native, not only CAWD baseline.

#### MR-03 — CAWD physical optimization trade-off
- **Evidence:** [S30] frozen perturbations at 10% slip reduction CAWD AE loses 4.44% root speed vs matched native 2.48%; combined NLL reached no reduction before nonfinite decoding in that diagnostic. [S08,S09] actual CAWD physics training still suppresses root disproportionately or worsens high-CFG slip. The premise that improved representation automatically improves physics gradient geometry is contradicted for tested setup.
- **Attempts:** CAWD continuous anchor, direct frozen optimization, longer native, velocity-only/full P3, corrected MAR-coupled VLB. Preserve CAWD for its measured reconstruction advantage; no claim that it is superior for physical optimization.
- **Close when:** at equal physical improvement/update budget compare representation, frozen AE and end-to-end generator, root/swing/body preservation and semantic quality; either demonstrate a superior trade-off or explicitly retire CAWD as physics-specific solution (not necessarily AE representation).

#### MR-04 — Full-generation root/foot coordination
- **Evidence:** world foot velocity is root translation plus rotation-induced and relative-limb motion; individual term errors can be plausible yet fail to cancel. Historic audits [S17,S31,S32] show root/relative response and cancellation trade-offs; [S29] CAWD improves certain cross-token Jacobian ratios (1.466→1.040) but full generation remains weak. Native AE is only one source of error.
- **Attempts:** oracle substitution, separated velocity, temporal diffusion heads, root detach, token dependency/MAR tests; BWDR/CAWD. Cross-token coordination may be a consequence of conditioning or denoiser training rather than architecture solely.
- **Close when:** matched fixed-contact samples preserve root trajectory, heading/angular and local foot motion while their world velocity cancels correctly, measured on synchronized episodes with root/rotation/relative components, covariance and directional/phase errors; separate AE and generator errors. No claim that a single scalar cancellation ratio alone proves coordination.

### Training, inference and evaluation

#### TE-01 — Proxy-to-generation transfer
- **Evidence:** [S13] MDM text-only external label speed component SD ~54.64 cm/s vs forward-noised proxy ~7.13–9.11; own inferred P3 labels ~4.20 because speed informs inference. This shows mismatch is not unique to MAR/AE, but phase mismatch is a confound. [S33] controlled Darcy PIDM mismatch degraded equal-norm gradient direction and terminal PDE residual, establishing causality in that testbed, not yet in PhysMARD. [S31] locally projected CFG reduced immediate displacement 75–95% without stable terminal gain.
- **Attempts:** two-call DDIM proxy, terminal variance calibration, inference guidance, reverse-trajectory diagnostics, MDM/Darcy controls. [S04] in-loop oracle improvements much smaller than posthoc correction [S03]. Training data noised vs actual reverse-process inputs need distinct distributions.
- **Close when:** actual frozen checkpoint reverse trajectory and teacher q-sampled proxy evaluated on the same fixed valid plan; show physics-gradient direction/updates improve terminal generated motion (not just x0 estimates) at equal update budget and with preserved movement. Compare MAR contexts and matched noise; explicitly isolate timing.

#### TE-02 — Metrics vs perception
- **Evidence:** earlier restored historical panel [S34] with outcome-blind selected clips; user observed gliding/stair sinking even when aggregate metrics seemed acceptable. No aggregate metric alone captures temporal drift, local contact compliance, exaggeration, jitter and motion semantics. [S16] drift/jitter/filter and aggregation definitions not fully specified.
- **Attempts:** paired videos, fixed-phase/episode statistics, drift/jitter, semantic measures; evaluation-reference correction (R-12).
- **Close when:** preregister physical + text/motion-preservation metric suite, map metric failures to synchronized visual examples, use blinded raters or independent physical annotations on held-out categories, and verify exact evaluator contract. Report uncertainty and denominators.

#### TE-03 — CFG and sampling effects
- **Evidence:** [S29] native raw CFG increases speed 35.2→141.3 cm/s and jerk 102→748 m/s³ in tested sweep; CAWD raw more modest changes. [S32] matched-budget interventions show guidance propagation depends on DDPM/MAR stage, and no stable terminal gain from local Jacobian-aware correction [S31].
- **Attempts:** CFG=1 vs 4.5, scheduling, projected guidance, sampler-step controls. Lower CFG may slow original baseline too; matched same model comparisons required. Do not treat CFG=1-only improvement as universal.
- **Close when:** native and PhysMARD paired CFG/sampler sweeps with fixed plan, root/swing/whole-body quality and conditional adherence establish robust operating regime or explicitly scope model to CFG1. Verify effects across multiple prompts and separate native baseline behavior.

#### TE-04 — Circular or misleading physical metrics
- **Evidence:** [S20] CAWD EMA CFG1 FREE occupancy 96.9% vs recorded 87.1% and native 92.3%; own-state velocity NLL looks better than recorded while remaining STICK speed 26.12 vs native 7.90 cm/s. [S13] same motion appears much better under velocity-inferred labels. Joint center height threshold may pick inappropriate supports; h<5 cm includes penetration.
- **Attempts:** fixed recorded/reference and manual masks, geometric near-ground, episode measures; independent B6 labels still learned proxies. Stationary reference corruption fixed in historical branch (R-12).
- **Close when:** report independent height/surface masks, fixed supplied-state transitions and generated-own-state inference separately, explicit class occupancy/denominators and all tails; compare physical residuals using exact same support/units. No circular posterior relabeling as only evidence.

#### TE-05 — Verification coverage and blinding
- **Evidence:** [S16] final report explicitly BLOCKED. V1 26 passed, v2.1 25, focused final 9; v2.0 18 passed/5 preserved fixture defects; mutation 17/17 and 4/4 reported but one aligned-local kill is TypeError, not strong semantic assertion. V1 independently specification-authored; later executed suites coordinator-authored, a fresh separated proposal not executable; no formal infrastructure isolation.
- **Attempts:** unit suite, module seams, actual checkpoint smoke on 2 clips, one optimizer/EMA step. Remaining kinematics/geometry, posterior covariance, weak labels, FFBS rare/invalid chains, timestep/reduction/padding/analytic DDIM gradient, corpus, checkpoint, evaluator, EMA/resume/platform contracts remain incomplete.
- **Close when:** original mandatory traceability rows exercised or explicitly adjudicated; preserved independent tests/oracles, relevant mutations rejected semantically, integration artifacts and exact provenance. Verify no regressions on current intended branch, not only verified branch.

#### TE-06 — Research branch drift / fixes not inherited
- **Evidence:** verified branch [S16] fixes valid-prefix decoding, first-frame velocity stats, finite padding, singular geometry, aligned-local reorder and bilateral layout. Latest loss-isolation branch originates in corrected-oracle branch from recovery, not verified branch; its custom train script invokes ae.decode on padded sequences (lines 243–245), and production PhysMARD.py calls decoder directly. MARDM hard-reorder path in latest branch still reorders queries/padding without reordering contact context. These are source-level differences, not proof all historical runs were exposed; default hard reorder false.
- **Attempts:** branch-scoped fixes, checkpoint compatibility, verified integration. Earlier full geometry experiment differs intentionally (LO-08). CAWD and native branches also require equivalent padding/EMA/normalization contracts.
- **Close when:** identify intended canonical branch and merge/port applicable verified patches with targeted regression suite; record ancestry and exact production function usage. Maintain a branch-by-branch fix matrix and re-evaluate only affected outcomes; avoid merging incompatible checkpoint or objective designs blindly.

#### TE-07 — Loss-isolation experiment fidelity (new code-audit finding)
- **Evidence:** [S02] report and source [C01–C03] were inspected, not just the result table. Six arms trained, walking CFG1, 16 seeded generations. However:
  - Training lines 181–194 and stage1 lines 91–102 use fixed geometry [0.05,0.05,0.12,0,0,0] per foot and **frame emission argmax**, no learned geometry or temporal FFBS paths. Thus called “corrected posterior states” in report too broadly. Stage2 likewise.
  - D/F lines 235–246 use one-call denoising, shared partial MAR mask with GT-filled observed tokens, first eight rows, then **mean per foot/frame** (lines 106–117); production J3 uses independent full-mask two-call DDIM and sequence-summed height/pitch/velocity NLL. With posterior frozen, C/D cannot update generator, but B itself differs; D/F are not exact production J3.
  - E/F impose full mask on selected sequences but call unchanged uniformly sampled nelbo_loss (line 232). No high-noise timestep bias unlike arm A; this is a full-mask-context experiment only, not restoration of both demanding mechanisms. No importance correction is needed for the uniform sampler itself.
  - Stage2 MSE/B uses fixed t=15/noise, VLB draws a fresh random timestep/noise (lines 129–144). Raw cosine/ratio is not a same-timestep matched-objective result.
  - Training all non-CLIP parameters, clip=1, AdamW LR 5e-5, EMA .999, batch 32 (compared with historic selected generator parameters, no clipping, LR 1e-4, EMA .99, batch 4) and one draw instead of native repeated samples. Common within six arms but not faithful to historical P0/J3; B vs C also changes reduction and scale. No paired batch hashes are logged to establish exact parity through shuffled loader restarts.
  - Evaluation lines 293–294 drops *both* geometry and s when absent; primary z_diff_vs_uncond is not state-timing-specific. It uses norm(dim=-1) on generated [B,C,L] latents, i.e. along time, not per-token channel norm. Only one walking prompt/CFG plus aggregates; no seed-level arrays/CIs, no complete onset/airborne/Text evaluation or isolated optimizer-step probe. Intermediate saves omitted because disk full; final checkpoints moved to /disk3. Step loop skips nonfinite loss if encountered; count successful updates from complete logs, do not infer from loop index.
- **Interpretation:** B→C −25.9% supports a *bundled reconstruction-objective effect* under this experiment; not yet isolated VLB timestep weighting or semantic adherence. C→D cannot settle production B effect. This is not evidence that all previous runs are invalid; preserve their scoped evidence. Prior “strongest cause” statement should be downgraded accordingly.
- **Close when:** use canonical branch and exact production P0/J3 functions with sampled frozen temporal geometry/path, valid-length decode and fixed common geometry; compare reconstruction weighting and reduction separately, maintain explicit mask/timestep distributions and matched data/noise; measure optimizer updates and correct-vs-shifted advantage, full generation on all five prompts, CFG1 and 4.5. Use existing checkpoints for cheap diagnostics first. Free/redirect disk and save compact intermediate state/metadata, per-seed results and evidence of successful update counts. No expensive rerun until fidelity is checked.

## 4. Resolved or mitigated historical items (not counted as open)

These IDs are a separate archive. A fix on its source branch does not imply all later worktrees include it. See TE-06 before reusing historical evidence. “Reported” means the project history records the fix; exact commit or test was not located in this targeted sweep.

| ID | Original defect / milestone | Correction and scope | Remaining open link |
|---|---|---|---|
| R-01 | S2-B nearly inactive contact attention | P0 aligned-local/ordered-state conditioning restored transmission; not semantic execution. [S06,S01] | CC-01–04 |
| R-02 | Mixed native MSE vs likelihood scaling | NELBO-inspired A continuous latent Gaussian endpoint + reverse KL, repeated-token averaging and sequence sums; B fixed-scale Gaussian nats, C/D per-clip foot reductions [S15]. This is an objective implementation change, not proof of suitability. | LO-01,03,07 |
| R-03 | Incorrect contact transition semantics, incl. treating nonzero self-transitions as sticking | Corrected 49 transition cases and P3 recovery [S06,S35]. Old metrics cannot be assumed comparable; historical evidence should be labeled. | PE-03, CP-02 |
| R-04 | Posterior/chain boundary and indexing errors | Single-frame partition empty scan fixed 3dde4d5; posterior index corrections reported in history. Full FFBS matrix not complete [S35,S16]. | TE-05, CP-02 |
| R-05 | CFG=1 duplicated mask/batch | Fix reported in 02-bugfixes; current MARDM.forward_with_CFG uses duplicate mask only for actual CFG branch. Regression still required when porting. | TE-03,06 |
| R-06 | Zero masked tokens and sampling padded tokens | Native train loss clamps to >=1 and ranks valid tokens; reported bugfixes preserved in recovery code. | TE-05,06 |
| R-07 | Missing penetration constraint | One-sided PIDM-style term implemented and 1000-update experiment completed [S19]. Implementation milestone only, not physical success. | PE-05 |
| R-08 | Direct B geometry gradient severed by detach | Full-geometry-gradient branch restored and independently decomposed gradient [S05]. Later verified contract deliberately detaches direct measurement; this is a branch/design decision, not globally fixed. | LO-08 |
| R-09 | Float32 scratch for float64 root recovery | 15ff513 preserves input dtype [S35]. | TE-06 |
| R-10 | Weak count helper did not log normalized add-one counts | Verified branch correction preserves categorical probabilities/metadata [S35]. | TE-05,06 |
| R-11 | Aligned-local pseudo-reorder misaligned contact keys; canonical bilateral geometry layout mismatch | aea5b64 / 9286c7a [S36,S37]. No historical exposure found in inspected normal P0/J3 paths; gate TE-06 for later branches. | TE-06 |
| R-12 | Stationary reference mislabeled as generated A_original_prior | True HumanML3D crops restored for 001212 and M010213, 2 regression tests [S23]. Old artifacts superseded. | TE-02,04 |
| R-13 | Wrapper NameError sequence_t after refactor | 252c99f retains returned physics timestep; actual J3 smoke verified [S37]. | TE-06 |
| R-14 | Geometry feature frame-zero convention inconsistent | d2247ce stats use first forward interval, matching encoder; historical P3 mean/SD buffers retained, not refit [S16]. | CP-02, TE-06 |
| R-15 | AE padded extent changes valid boundaries | 49d410b valid-prefix decode and zero padding; differences up to 0.821 before correction; frozen AE state keys unchanged [S16]. | TE-06, MR-02 |
| R-16 | Undefined valid geometry and nonfinite padding | 5700a02 raises on degenerate valid frame, sanitizes invalid padded frames, zero padding gradient, single-frame no velocity edges [S16]. | TE-05,06 |
| R-17 | BWDR periodic independent-anchor boundary error | CAWD continuous-anchor replaces jumps; stride unchanged, 21/21 CAWD tests and matched-budget AE phase results [S24]. Does not prove full generated motion improves. | MR-01–04 |
| R-18 | Endpoint diagnostic stratified timestep factor error | Phase8A passes explicit timestep_probs; previous diagnostic 12.5× inflated endpoint weight; training already supplied probabilities [S38]. | LO-01,03 |
| R-19 | Historical endpoint world-joint slice and inconsistent geometry draw | 4:64→4:67 and same seeded geometry for state inference/residual, 13 parity checks [S38]. | CP-02, TE-06 |
| R-20 | Facade/test-seam problems (sign conventions, shapes, EMA recursion, mock assumptions) | Seams corrected, v2.0 preserved fixture failures and revised v2.1 passed, no assertion erasure [S35,S36]. Not production-physics bugs. | TE-05 |
| R-21 | Initial penetration experiment failed on NumPy schedule | 930eab4 conversion fix; 1000-update run subsequently completed [S19]. | PE-05 |

**Historical reference cautions:** epsilon-to-x0 instability near terminal t=49 belonged to the old one-step epsilon estimator, not necessarily native full sampling; direct-xstart replaced it in tested PhysMARD setting [S40]. The original PIDM sample-estimator DDIM model-input anomaly was diagnosed in the external Darcy control [S39], not automatically a current PhysMARD bug. Do not mark both as current bugs without inspecting the exact implementation.

## 5. Negative results / approaches not to repeat blindly

| Approach | What evidence actually says | Retain or defer |
|---|---|---|
| Restore demanding contexts alone | Latest E vs C ~+0.8% sensitivity but only mask part restored, not upper-half sampling [S02,C01]. | Inconclusive about actual combined strategy; use cheap targeted diagnostic, not blanket rerun. |
| Blindly restore PDF c_PIDM / reverse variance | [S07,S10,S11] endpoint dominates, physical calibration fails; additive fits proxy better. | Do not revert without revised justification; LO-06. |
| Adopt additive J3 as final solution | Lowest NLL in 64 panel but stick spread/air bias and movement suppression persist [S12]. | Preserve as historical comparator only; PE-04. |
| Affine calibrated likelihood automatically solves training | Best held-out predictive fit [S11] but a different expected-NLL gradient; not verified generation objective. | Candidate only, LO-06/07. |
| Improve only geometry/posterior/prior | Oracle states remain poorly executed. Prior not completely incoherent [S18]. | Defer structural prior redesign until CC-03. |
| BWDR with arbitrary pooled auxiliary weights | Displacement gradients mostly aligned with boundary; phase calibration better local trade-off [S25–27]; boundary inherent to block anchors. | Retain historical trials; CAWD solved periodic spike at AE level. |
| CAWD immediately solves slipping | Better AE and several denoising metrics; frozen optimization and corrected training fail motion-preservation trade-off [S08,S09,S30]. | Keep CAWD artifact, do not discard or integrate prematurely. |
| Posthoc or in-loop guidance as proof of learned physics | Oracle posthoc can substantially reduce speed; in-loop smaller; no evidence learned generator adheres without correction [S03,S04]. | Diagnostic upper bound, not target method. |
| Randomly change sampling CFG schedules/projection | Local and immediate improvements may vanish through reverse chain [S31,S32]. | Revisit only with downstream terminal evidence and explicit objective. |
| Force a stronger anchor penalty | Historical cumsum root integration amplifies long-episode gradients (~53.6× vs velocity after fixing sampling bug) [S38]. | Do not reuse untempered anchor or report old inflated diagnostic as training result. |
| Treat contact-inferred speed/NLL as adherence proof | Relabeling can move slipping transitions to FREE and improve apparent scores [S13,S20]. | Use independent/fixed state metrics (TE-04). |
| Treat passing unit tests as objective desirability | Acceptance remains blocked; tests assess correctness, not good motion [S16]. | Complete remaining contracts alongside scientific investigation. |

## 6. Dependency-aware research sequence

This is a provisional prioritization, not a directive to train all proposed arms. Optimize experiment value, reuse existing artifacts and stop when an identified question is answered.

1. **Gate 0: make comparisons interpretable.** TE-06 and TE-07: audit branch parity and use existing P0/J3/ablation checkpoints, production functions, fixed geometry, learned temporal posterior path, held-out recorded clips, noise and mask; report correct−shifted conditional advantage and physical adherence. TE-04: score against external supplied plan plus actual geometric contact, not only inferred own states. No new training until checkpoint diagnostics discriminate candidate explanations.
2. **Gate 1: learn state meaning, not merely transmission.** CC-02/03, LO-05: determine whether phase-sensitive correct plan is useful under high noise, and whether semantics can be learned under native P0 machinery. Existing P0 is a transmission milestone, not a successful semantic baseline. CC-04 test within-token interventions if implicated.
3. **Gate 2: preserve meaningful conditioning under joint training.** LO-01/03 and LO-02: isolate VLB time coefficients from reduction/scale, optimizer and B estimator; evaluate actual parameter-update consequences. Compare existing checkpoint controls first; run only minimal controlled training needed to close the causal question. No automatic c_PIDM or arbitrary auxiliary weight.
4. **Gate 3: physical outcome, distribution, and transfer.** LO-04/06/07 and TE-01, PE-01–04, MR-04: quantify fixed-state episode distribution and hold root/swing/semantics within agreed margins. Distinguish residual plausibility vs motion being globally slow. Establish agreement between training proxy and actual full generation.
5. **Gate 4: downstream improvements.** CP-01/02/03, PE-05, MR-02/03: improve prior/geometry/surface model, penetration and representation integration when prerequisites are met. Preserve CAWD and prior assets; do not throw them away.
6. **Continuous gates:** TE-05 targeted mandatory verification for any changed module; TE-02/03 matched CFG/visual and semantic evaluation before calling a branch a new experimental baseline.

### Minimum common evaluation ledger

For all future comparisons log model/checkpoint hash, raw/EMA variant, VLB vs simplified objective, actual B estimator (full sample, two-call DDIM, one-call, context reuse), sampling schedule, c_PIDM/tolerances, geometry detach/ownership, FFBS vs frame argmax, state/geometry mode, AE/representation/normalization, valid lengths/padding, mask strategy, trainable names, optimizer/clipping/EMA, source IDs/crops/captions, RNG/matched noise, CFG/MAR/DDPM steps and actual completed updates.

Physical: externally supplied STICK/SLIDE/FREE counts and own-state occupancy; grounded coverage, air-height, pitch, signed velocity, speed, >5/10/20 cm/s tails, episode drift/displacement/jitter, penetration depth and support definition; root travel, horizontal speed, angular speed, swing, whole-body amplitude/jerk, root-foot vector/covariance, text consistency and diversity. Report correct vs shifted/shuffled with same geometry and matched seeds, motion-clustered CIs; state adherence is primary, latent sensitivity auxiliary. Never change denominator or evaluator definition between arms without documenting it.

## 7. Audit scope and change log

- **2026-12-19 v1.0:** Preserved the original 18 IDs. Added 13 open records for omitted distinct modeling/physics/evaluation mechanisms. CP-01 narrowed after reading the prior audit. CC-02 and LO-01 causal claims downgraded after inspecting the latest scripts. Added scoped archive of 21 historical fixes/milestones. Identified TE-07 from production-vs-experiment code comparison, and TE-06 from observable branch differences.
- This is a targeted retrospective register, not a fresh end-to-end acceptance campaign. GitHub reports and selected source code read in this audit; historical artifacts not all independently recomputed, binary checkpoints/server arrays not retrieved, no training or production changes. Branches have diverged, and evidence from an earlier branch may not apply to current code. Source index below documents actual retrieved material and scope. The prior 18 count was a provisional conversation snapshot.
- Maintainer should append date, issue IDs, pinned revision, evidence, conclusion, and status transitions after every campaign. Keep a copy of this register at repository root, and do not mark unresolved issues as resolved merely because an experiment completed.

### Template for a new issue

```md
#### XX-NN — Short issue name
- Status / priority:
- Discovered (date, branch, commit, experiment):
- Evidence and exact scope:
- Hypothesis versus confirmed defect:
- Dependencies / affected downstream issues:
- Attempts and negative results:
- Resolution criterion and regression checks:
- Last updated / artifact links:
```

## 8. Evidence index

Primary reports inspected for this revision. Where available, the SHA below is the **Git blob SHA of the retrieved report**, not a checkpoint hash or commit SHA. URLs use branch refs for readability; the file hash identifies the snapshot. Historical project PDF source was read from the local uploaded copy.

| Source key | Repository / branch | Retrieved evidence | File snapshot |
|---|---|---|---|
| S01 | MARDM / `research/corrected-oracle-contact-conditioning` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/corrected-oracle-contact-conditioning/research/corrected_oracle_contact_conditioning/REPORT.md) | `800b3f59bdcfe1a8b75a64490d9a6801191b73ca` |
| S02 | MARDM / `research/contact-conditioning-loss-isolation` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/research/contact_conditioning_loss_isolation/REPORT.md) | `00123636ac7324b9627377271251bfc9a747e239` |
| S03 | MARDM / `research/oracle-physics-guided-diffusion` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/oracle-physics-guided-diffusion/research/oracle_physics_guided_diffusion/REPORT.md) | `1672ff4e1a6d3cad0a94bece8735510bef7d7c16` |
| S04 | MARDM / `research/oracle-reverse-diffusion` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/oracle-reverse-diffusion/research/oracle_reverse_diffusion/REPORT.md) | `e59d97bd9f71339ab14e1cb028c93fb8f271669e` |
| S05 | MARDM / `research/nelbo-full-geometry-gradient` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/nelbo-full-geometry-gradient/research/nelbo-full-geometry-gradient/REPORT.md) | `40aaf9ee8b701f3d5dcf0e282b9bbe0110b71ea1` |
| S06 | MARDM / `research/contact-likelihood-recovery` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/contact-likelihood-recovery/research/contact-likelihood-recovery/REPORT.md) | `64b02fbbc2d1715b42a542c30ccda32cbc810f07` |
| S07 | MARDM / `research/pidm-timestep-recovery` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/pidm-timestep-recovery/research/pidm-timestep-recovery/REPORT.md) | `ad94db9a2d90ff718ba4004c92a32c6e61e58104` |
| S08 | MARDM / `research/cawd-physics-informed-training` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-physics-informed-training/research/cawd_physics_informed_training/REPORT.md) | `09119ab2aa3aa6b7debbdad6f6a63d9c7b4215a6` |
| S09 | MARDM / `research/cawd-physics-informed-corrected` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-physics-informed-corrected/research/cawd_physics_informed_corrected/REPORT.md) | `9712c6a4b6afc7b1d26ca073b9edb2812c941961` |
| S10 | MARDM / `research/uncertainty-propagation-stages` | [PROPAGATION_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/uncertainty-propagation-stages/research/pidm-uncertainty-and-calibration/PROPAGATION_REPORT.md) | `5272c1eb74f7ee1eb7fe15bc5fcdfec7df56cdb9` |
| S11 | MARDM / `research/cv-variance-schedule-evaluation` | [CV_VARIANCE_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cv-variance-schedule-evaluation/research/pidm-uncertainty-and-calibration/CV_VARIANCE_REPORT.md) | `2a627d11c6e47ff8a3b465d30f52acb3fe46d82a` |
| S12 | MARDM / `research/additive-variance-training` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/additive-variance-training/research/additive-variance-training/REPORT.md) | `68c02cd52be7b541cb59f41486bea81c0f9ee572` |
| S13 | MARDM / `research/mdm-proxy-distribution-control` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/mdm-proxy-distribution-control/research/mdm-proxy-distribution-control/REPORT.md) | `41a004746113397a45436f0328bb7956380af778` |
| S14 | Project PDF, Phys_Informed_Variatioal_MDM(1).pdf | Eqs. 59, 68, 69, 73–74, 110, 119; §7.4 and §16.3 | SHA256 `f8dc13cf56303b85cc44968836aaa8408bfa51f1b9739ceb212f4dfb4ad6f79d` |
| S15 | MARDM / `research/nelbo-inspired-loss` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/nelbo-inspired-loss/research/nelbo-inspired-loss/REPORT.md) | `7526c1dbc3f4ed93fa470d68c43b0e8d6d0de0e9` |
| S16 | MARDM / `research/verified-physmard` | [FINAL_VERIFICATION_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/verified-physmard/research/verified-physmard/FINAL_VERIFICATION_REPORT.md) | `d4bd3e5d640ceee10ff1fdde35811c76cdd44785` |
| S17 | PhysMARD / `research/physical-failure-attribution` | [PHYSICAL_FAILURE_ATTRIBUTION_REPORT.md](https://github.com/zaiisao/PhysMARD/blob/research/physical-failure-attribution/PHYSICAL_FAILURE_ATTRIBUTION_REPORT.md) | `391d91e39ec8da46f64f3f3f0405b9de07165271` |
| S18 | MARDM / `research/contact-prior-coherence-audit` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/contact-prior-coherence-audit/research/contact_prior_coherence_audit/REPORT.md) | `d24fcb38e1c3bd63595fc96e39883476217136d3` |
| S19 | MARDM / `research/nelbo-pidm-penetration` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/nelbo-pidm-penetration/research/nelbo-pidm-penetration/REPORT.md) | `88c5e9fcaa50905d6be98662e5c13584bfba6879` |
| S20 | MARDM / `research/cawd-contact-posterior-audit` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-contact-posterior-audit/research/cawd_contact_posterior_audit/REPORT.md) | `8bd30dbda7c8878d8217bb651de29a40656878ae` |
| S21 | PhysMARD / `research/stage6b-optimizer-diagnostics` | [CONTACT_REGIME_ENDPOINT_SUPERVISION_AUDIT.md](https://github.com/zaiisao/PhysMARD/blob/research/stage6b-optimizer-diagnostics/CONTACT_REGIME_ENDPOINT_SUPERVISION_AUDIT.md) | `bb48f486412a354af1d278cde1b32a50a48053df` |
| S22 | MARDM / `research/verified-physmard` | [EVALUATION_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/verified-physmard/research/verified-physmard/EVALUATION_REPORT.md) | `6ac26d5b60ee19dfe5a4801377ab262d5566a583` |
| S23 | MARDM / `research/blockwise-world-displacement` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/blockwise-world-displacement/research/bwdr_ae_pilot/REPORT.md) | `0333bb148ac1bf9a030fab65a847409104b9a981` |
| S24 | MARDM / `research/cawd-continuous-anchor-ae` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-continuous-anchor-ae/research/cawd_ae/REPORT.md) | `d144074ebf7a1f58d17c56a41363c5ac604b00cc` |
| S25 | MARDM / `research/bwdr-position-velocity-ae` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/bwdr-position-velocity-ae/research/bwdr_posvel_ae/REPORT.md) | `67597aad35c28b4471034c1943be50ab83bbe3fe` |
| S26 | MARDM / `research/bwdr-phase-gradient-calibration` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/bwdr-phase-gradient-calibration/research/bwdr_phase_gradient_calibration/REPORT.md) | `20031e2731e14736d737a737d30ed7bb0335b4cc` |
| S27 | MARDM / `research/bwdr-phase-separated-ae` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/bwdr-phase-separated-ae/research/bwdr_phase_separated_ae/REPORT.md) | `ec85d7b44d66fae81b118c2f540439649840acb4` |
| S28 | MARDM / `research/cawd-mardm-baseline` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-mardm-baseline/research/cawd_mardm_baseline/REPORT.md) | `108030440a01d4c932ceed8c138aaf1c86ec9dc5` |
| S29 | MARDM / `research/cawd-bottleneck-investigation` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-bottleneck-investigation/research/cawd_bottleneck_investigation/REPORT.md) | `e6583a9fca0bef69fe7632983d6e01409e381cff` |
| S30 | MARDM / `research/cawd-physical-optimization-test` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/cawd-physical-optimization-test/research/cawd_physical_optimization/REPORT.md) | `d5900eba1d388395b2ba6fa18f09ad065bb63220` |
| S31 | PhysMARD / `research/cfg-jacobian-guidance` | [CFG_JACOBIAN_GUIDANCE_REPORT.md](https://github.com/zaiisao/PhysMARD/blob/research/cfg-jacobian-guidance/CFG_JACOBIAN_GUIDANCE_REPORT.md) | `57da4d17a7edfefffd78a51a50ac909b83998d27` |
| S32 | PhysMARD / `research/cfg-causal-intervention` | [CFG_CAUSAL_INTERVENTION_REPORT.md](https://github.com/zaiisao/PhysMARD/blob/research/cfg-causal-intervention/CFG_CAUSAL_INTERVENTION_REPORT.md) | `668571e7b7728bbb8c899852dfb7e4a81f3b9243` |
| S33 | MARDM / `research/pidm-causal-distribution-mismatch` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/pidm-causal-distribution-mismatch/research/pidm-causal-distribution-mismatch/REPORT.md) | `0430697ef73d262d2a509abb5e347a0cc221bebb` |
| S34 | MARDM / `research/historical-physical-evaluation` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/historical-physical-evaluation/research/historical-physical-evaluation/REPORT.md) | `d2d6066ba69acb354871d65a8e926c575e753ca3` |
| S35 | MARDM / `research/verified-physmard` | [AUDIT_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/verified-physmard/research/verified-physmard/AUDIT_REPORT.md) | `c00c8fd124f0706afbe66cab1c3ac9fa52940d55` |
| S36 | MARDM / `research/verified-physmard` | [PHASE2_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/verified-physmard/research/verified-physmard/PHASE2_REPORT.md) | `347f2321d06d8e3badd8362974722e5c0c861142` |
| S37 | MARDM / `research/verified-physmard` | [PHASE3_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/verified-physmard/research/verified-physmard/PHASE3_REPORT.md) | `6a8ec663e3bdf7c7dac84790da8e04cc2719fab6` |
| S38 | PhysMARD / `research/stage6b-optimizer-diagnostics` | [phase8a_anchor_audit.md](https://github.com/zaiisao/PhysMARD/blob/research/stage6b-optimizer-diagnostics/phase8a_anchor_audit.md) | `dc419788c22cd6d30de382de1e1cb05872a8c790` |
| S39 | MARDM / `research/original-pidm-distribution-control` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/original-pidm-distribution-control/research/original-pidm-distribution-control/REPORT.md) | `f03485409cb1b0646784ff04a5e6ba4f957564eb` |
| S40 | PhysMARD / `research/manuscript-reconciliation-offline` | [PHYSMARD_SERVER_RECONCILIATION_REPORT.md](https://github.com/zaiisao/PhysMARD/blob/research/manuscript-reconciliation-offline/PHYSMARD_SERVER_RECONCILIATION_REPORT.md) | `bfbc45d22947aa08ffaa47a6d1dc47741542ef50` |
| S41 | MARDM / `research/additive-vs-affine-gradient-diagnostic` | [ADDITIVE_VS_AFFINE_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/additive-vs-affine-gradient-diagnostic/research/pidm-uncertainty-and-calibration/ADDITIVE_VS_AFFINE_REPORT.md) | `bbe0e923c51ee5fcd02152496c3827cfe4a0fa4b` |
| S42 | MARDM / `research/pidm-uncertainty-and-calibration` | [REPORT.md](https://github.com/zaiisao/MARDM/blob/research/pidm-uncertainty-and-calibration/research/pidm-uncertainty-and-calibration/REPORT.md) | `a940a4de6b148e49c0fd0f0335181aa81e11e784` |

Additional retrieved reports (context, not used as separate issue counts):

- [MARDM/research/oracle-contact-conditioning: REPORT.md](https://github.com/zaiisao/MARDM/blob/research/oracle-contact-conditioning/research/oracle_contact_conditioning/REPORT.md) (blob `7f49db2bb7af5a968954a9876aad37706ed48de1`)
- [MARDM/research/verified-physmard: TRAINING_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/verified-physmard/research/verified-physmard/TRAINING_REPORT.md) (blob `83b5d20b79342f00531c10a92eff0d820eead315`)

### Latest branch source audit

| Code key | Exact source path |
|---|---|
| C01 | [research/contact_conditioning_loss_isolation/train_ablation.py](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/research/contact_conditioning_loss_isolation/train_ablation.py) |
| C02 | [research/contact_conditioning_loss_isolation/stage1_timestep_mask_diag.py](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/research/contact_conditioning_loss_isolation/stage1_timestep_mask_diag.py) |
| C03 | [research/contact_conditioning_loss_isolation/stage2_grad_diag.py](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/research/contact_conditioning_loss_isolation/stage2_grad_diag.py) |
| C04 | [models/MARDM.py](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/models/MARDM.py) |
| C05 | [models/DiffMLPs.py](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/models/DiffMLPs.py) |
| C06 | [models/PhysMARD.py](https://github.com/zaiisao/MARDM/blob/research/contact-conditioning-loss-isolation/models/PhysMARD.py) |

The PDF explicitly describes a time-varying Markov prior and acknowledges that the final surrogate does not bound a single normalized likelihood. The time-homogeneous implemented prior and earlier “exact NELBO” labels must therefore be interpreted in their actual branch scope. See S14, S18, LO-07.

## Consolidation implementation note

The original IDs and scientific closure criteria above remain authoritative.
Implementation and verification evidence for the consolidation is tracked in
`FIX_PROVENANCE.csv` and `verification/consolidation/`. No open scientific
issue is closed by the smoke tests alone.


## Component validation evidence — research/component-validation-pipeline

The frozen component campaign adds source-clustered evidence without closing existing issues. See research/component_validation_pipeline/REPORT.md and gate_status.json. Correct-text posterior-path advantage is 0.012 [0.006, 0.018] nats/frame, and geometry prior coverage is 39.4%. The separate UnderPressure binary loading screen adds cross-domain evidence for contact inference without resolving seven-state semantics. CC-01 remains scoped to its historical continuation; CC-02 gains paired teacher-forcing evidence, and CC-03 retains the execution gap. PE-01–04 gain fixed-plan speed, clearance and distribution screens. PE-05 remains limited by the inactive penetration likelihood. CP-01–03 retain independent-label and geometry caveats. LO-06–07 retain the virtual-likelihood distinction. TE-01 gains native trace evidence without a controlled training-term attribution. Fixed-plan residuals, movement and CFG contrasts are reported separately from re-inferred states.

<!-- component-repair-loop:start -->
## Component repair loop — scoped evidence

Existing issue IDs and closure criteria remain unchanged. See [repair report](research/component_repair_loop/REPORT.md) for effect sizes, uncertainty and promotion decisions.

| Issues | Evidence and disposition |
|---|---|
| CC-01–04 | Context, global retiming, paired-local and shared-noise candidates require native timing and laterality validation. The optional hard-reorder key and position defect was fixed under its own synthetic contract. No native conditioning closure. |
| CP-01–03 | Joint, lagged and relative-phase prior candidates did not pass development. Binary temperature worsened F1 and Brier on S7. Ground reference and seven-state truth remain unresolved. |
| PE-01–04 | Native sticking and event behavior remain unvalidated for promotion. Geometry mean correction improved posterior consistency but failed the integrated penetration screen. No physical gate closure. |
| LO-04, LO-06–07 | Paired gradient allocation and shared-input controls identify a limited conditional training signal. No claim of a fundamental objective incompatibility. |
| MR-01, MR-04 | The native AE and root–foot cancellation remain separate from geometry-prior consistency. No AE changes. |
| TE-01, TE-04, TE-06 | Teacher-forced contrast improvements do not establish native execution. Fixed supplied plans and independent held-out checks remain required. Optional reorder tests preserve native valid-query parity. |

The original P0/P3 configuration remains the integrated baseline. The geometry mean adapter is accepted only for prior/posterior consistency. The optional reorder fix is scoped to hard pseudo reordering.
<!-- component-repair-loop:end -->

### Continued component repair evidence

CC-02, CC-03 and TE-01 gain scoped evidence from the event-local native kernel in [the repair report](research/component_repair_loop/REPORT.md). Development and historical timing improve. Historical text noninferiority remains inconclusive and native confirmation is pending. PE-01–04 retain physical distribution and movement gates. CP-01–03 retain the original prior after failed bilateral, duration and gait-phase screens. G1 remains limited by ground-reference confounding. No existing issue is closed by these scoped tests.

Binary loading readout v1 passes the official UnderPressure subject screen (66 sequences, three subjects). This is scoped to binary loading probabilities and does not establish seven-state posterior correctness. CP-01–03 remain open.

### 2026-12-20 — Component repair loop, scoped native event evidence

CC-02, CC-03 and TE-01 remain open. The opt-in event-local P0 adapter passed the reserved 128-source retiming screen and the 24-source constructive-plan screen at CFG=1. Timing response improved 0.235 [0.200, 0.271] on 79 eligible sources. Constructive laterality response improved 0.101 [0.049, 0.178]. The latter also increased sticking speed by 0.86 cm/s and penetration by 4.15 mm. These are geometric response proxies with unverified whole-body feasibility. They do not establish general contact execution or physical consistency. See research/component_repair_loop/repairs/event_plan_v1.json and REPORT.md.

PE-01–04 remain open. Constrained physical target construction and a decoder-fitted velocity-feature readout passed an offline screen, while unconstrained and latent-only fits failed their preservation or recovery gates. Native generation and independent confirmation are required before any physical repair is promoted. Existing issue IDs and closure criteria remain unchanged.

### Component repair loop scoped physical evidence

PE-01–04 and CC-03 remain open. The opt-in output readout reduced fixed-plan sticking 12.54% on D and 10.90% on text-sampled F, with increased jerk. The event-adapter combination improved sticking only 6.41% on development and failed its gate. The output readout is scoped to CFG1 and does not establish general plan execution. See [repair report](research/component_repair_loop/REPORT.md). Existing closure criteria remain unchanged.

### Component repair loop — decoded event confirmation

CC and PE remain open. Fresh G confirms incremental event timing and laterality response, while physical speed and full contact execution remain unresolved. See `research/component_repair_loop/results/decoded_event_native_confirmation_G.json`.

### Component repair loop — anatomical reference audit

Geometry issues remain open. P3 anatomical buffers match the original SMPL cache, while learned geometry is strongly displaced and the posterior is sensitive to rigid transformations. Fixed-anatomy generation comparisons are pending. See `research/component_repair_loop/results/geometry_anatomical_audit.json` and related nuisance and fixture results.

Geometry follow-up retains open anatomical inference issues. Cross-crop likelihood gains concentrate in pitch; a scalar crop estimate beats posterior pitch. Native fixed-plan P0 differences are negligible on development. Confirmation and plan mediation are pending.

Geometry audit decision. Keep anatomical reference distinct from effective observation geometry. Fixed anatomy replacement remains unaccepted for deployment because independent loading degraded; the learned prior still lacks anatomical validation. See geometry contact factorial and sensor text results in the repair loop.

Native event readout passed fresh J for incremental timing and laterality only. Physical and full generation issues remain open. Geometry height-factor interventions support an effective-observation mismatch; simple ground and pitch offsets did not replace the learned prior.

J3 geometry K confirmation found small fixed-plan speed gains with increased penetration for learned effective geometry. Native event/physical combination missed the 10% speed screen. PE and CC closure criteria remain unmet; native-specific physical refit is under validation. See component repair report.

Native event/physical integration passed constructive L but failed caption M bone and text confidence bounds. Keep CC and PE open. A train-only matched calibration and independent absolute event test are underway.

Fresh N confirms partial event response (F1 0.660) but 218 ms penalized error misses 100 ms. Excess transitions are evident in cached training. CC-03 remains open. A bounded absolute-height readout failed cached development speed and timing screens.

Geometry canonicalization removed rigid nuisance sensitivity but worsened synthetic and physical scores. P3 gradient-path audit found measurement gradients in current source, with historical stop-gradient metadata unresolved. A duplicated event readout in an offline cache was corrected with native parity verification. No issue closure.

Shared oracle-readout candidates failed calibration despite training improvement. CC-03, PE and generation issues remain open. See component repair report.

A scoped binary loading sequence readout improves official-test sequence NLL, but its fine-state lift fails physical frame-score preservation. Contact posterior G3 and CC issues remain open.

Ground-reference calibration improved sensor loading but missed its control-relative confirmation bound. Expanded native readout failed root/bone preservation. G3, G6, G8 and existing issue closure criteria remain open.

Native-head calibration failed after a decoded physical fit despite an in-sample pass. The source-transfer gap leaves CC-03, PE-01–04 and TE-01 open. Fixed-path posterior and generated physical factors agree numerically on the synthetic parity contract, which does not establish real-data calibration. A single expanded training-panel check is in progress.

A decoded structured readout with horizontal-root and bone-length contracts improved constructive-plan native timing on P. The speed ratio was 1.032 with upper CI 1.057. This is scoped output behavior, not intrinsic denoiser learning. CC-03, PE-01–04 and TE-01 remain open pending caption and text-prior checks.

Structured posterior-plan, speed and clearance readouts failed native development timing or speed gates. The last candidate met the speed bound but timing remained 252 ms. CC-03, PE-01–04 and TE-01 remain open. No production promotion.

The nonlinear structured readout remains rejected on native timing (244 ms). Its speed screen passed, but CC-03, PE-01–04 and TE-01 retain their existing closure criteria.

Reference-plan controls found 401 ms recorded-motion and 411 ms AE event error on exposed development data. This is a latent-plan versus geometric-proxy discrepancy. No issue closure or generator promotion follows.

A native one/two-source capacity ladder improved reconstruction but failed contact timing and movement checks. CC-03, PE-01–04 and TE-01 remain open.

A single-source native capacity screen passed after explicit root preservation, on three noise seeds. This does not close CC-03, PE-01–04 or TE-01. No production promotion.

Single-source native capacity passed, but transfer to two additional sources failed event and root preservation checks. Existing issue closure criteria remain unmet.

### Component repair loop native transfer update

The two-source latent imitation candidate failed source-disjoint movement preservation. Six source-disjoint training motions showed −1.01 m root travel [−1.39, −0.72] despite lower sticking. No generator promotion or issue closure. Geometry comparisons retain SMPL as the anatomical reference and learned geometry as an effective observation variable. See research/component_repair_loop/REPORT.md.

### Contact loading prior scoped validation

Independent binary loading supervision improved sequence scoring on the inspected sensor subjects. Native integration worsened fixed-plan sticking by 19.6 cm/s on 18 eligible sources. Retain existing issue statuses and default prior. See component repair loop report.

### Component repair suspension

The shared-head adaptation and loading-plan transfer check remain unpromoted. The 128-source native evaluation and acceptance decision are recorded in `research/component_repair_loop/FINAL_REPORT.md`. Binary loading improvements remain scoped to the inspected sensor data; they do not establish seven-state contact accuracy or native execution. Geometry, CC-03, PE-01–PE-04 and TE-01 retain their existing closure criteria and statuses. The component repair workflow is suspended.


## Post-consolidation integration audit — 2026-12-21 (Asia/Taipei)

**Revision 1.1 addendum.** Historical section counts (31 open, 21 resolved/mitigated) refer to the original baseline, retained intact; append **two distinct integration records** below (33 open baseline-plus-new records; no closures). The component-repair-loop evidence above is preserved. The active development candidate is selected by the user, not experimentally promoted. Source audit at canonical 1ec24606a8c73ee26668e3579d4abd62dc4bea07 and direct-only ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6. No training or repository modification by this audit.

| ID | Status | Priority | Evidence | Closure criteria / dependencies |
|---|---|---|---|---|
| TE-08 | CONFIRMED | P0 | Direct-only s passed in native loss and sampling; omitted in models/MARDM.py NELBO call and DiffMLPs_DDPM.nelbo_loss; omitted in PhysMARD.full_mask_probe/ddim_x0 and every DDIM net call. MAR contact residual bypassed. Physics targets still use s, so loss can differ without prediction depending on s. | Thread exact ordered, masked s into all calls and verify production gradients and same-target paired counterfactuals, mutation tests and checkpoint parity. CC-01–04, LO-02–04, TE-06/07. |
| TE-09 | CONFIRMED | P0 | Latest direct-only tip forked before final consolidation, 24 ahead/1 behind; models/PhysMARD.py 276 lines vs canonical 405; missing constant/PIDM/additive selector, full/detached measurement policy, optional penetration. Direct register only 9,000 chars vs canonical 65,656 and repair 77,130. | New branch based on final consolidation, selective transplant, original 201 tests and 21 mutation probes plus direct contracts, strict checkpoint parity. TE-05/06/07, LO-06/08, PE-05. |

### Updates to previous records (closure criteria unchanged)
- CP-01: full-data Arm C prior still weak on rare laterality/temporal text; corrected diagnostic physical-three fragmentation near teacher (46.4 vs 45.5%); binary oracle Markov projection adds 12.6–14.4 pp in run/jump. Do not infer need for semi-Markov purely from earlier conflated region/state diagnostic.
- CP-02, LO-06, PE-04: unconstrained Stage I scale collapse verified (stick SD 3.26→0.43, slide 20.9→3.45 cm/s, low-speed slide 32.34%, 1mm TV .3587, UnderPressure regional F1 .7428→.6480). Frozen nine scales Arm C mitigates (.35%, .0568, .7428), posterior conditional acceptance only; air/free tail coverage unresolved. Fixed SMPL geometry is selected simplification, not universal anatomy verification. No new pressure fitting. Geometry audit domain mismatch and stairs failure remain CP-03.
- CC-01–04: full-data 10k reconstruction improves MSE .07478→.01210, not native event execution. Direct dual event F1 .115→.232, timing .065→.185, laterality −.003→.145; text mean fails gate. Zero-shot direct-only drops performance; trained 2k projection recovers part (F1 .177, timing .158, laterality .110, slide 30.856 cm/s). Only projection trained; trained direct-only below dual for F1 and swing. CC-04 phase-sensitive feature representation verified, causal full generation use still not closure.
- PE-01–05, MR-04, TE-01: direct-only stick 38.091 cm/s vs zero-shot 41.462 and dual 37.269; root travel 1.886 m, swing 1.053 m/s; contact compliance not solved. Historical fixed-plan rescoring altered assignments, not generated motion. Physical continuation suppressed root/swing, matched-prediction gradient did not remove suppression. Velocity-gate not promoted. No evidence that merely restoring direct s into proxy cures physical motion.
- LO-01–04/07: keep native MSE and continuous VLB distinct; physical loss allocation remains open. Do not resume failed physical continuation or treat old coefficient as suitable. No training until integration gates pass.
- TE-04/05/06/07: keep fixed prescribed plan and grounded support, scope contact metrics; retain baseline test logs, all old contracts and manifests. Re-run on integrated code before asserting parity. Preserve superseded experiments and negative outcomes.

### Compatibility aliases for the shortened direct branch register
FIX-01–06 remain implementation provenance labels, not new scientific records; map to historical R archive and FIX_PROVENANCE.csv. The reused **TE-06** label for contact reassignment in that branch maps to **TE-04**; original TE-06 branch-drift meaning is authoritative. SCI-01→CC-01/LO-01/02; SCI-02→CC-03; SCI-03→PE-01/TE-01; SCI-04→MR-02/03; SCI-05→CP-01; SCI-06→CP-02/TE-04; SCI-09→CP-02/LO-06/PE-04. Preserve numerical evidence without duplicating issues or renumbering. Original direct branch file remains accessible for full text.

### New evidence index
- [S-new01 canonical report](https://github.com/zaiisao/MARDM/blob/1ec24606a8c73ee26668e3579d4abd62dc4bea07/CONSOLIDATION_REPORT.md), 201 tests, 21 mutations at historical tip.
- [S-new02 component repair final](https://github.com/zaiisao/MARDM/blob/d7d6740646c238e3e110ef56144b8ce6ff4238a8/research/component_repair_loop/FINAL_REPORT.md), scoped repairs, rejected transfer, workflow suspended.
- [S-new03 frozen Arm C](https://github.com/zaiisao/MARDM/blob/712f9bb8c053a7edd73d79a1468f4cd1a0601f47/research/full_dataset_frozen_likelihood/REPORT.md).
- [S-new04 corrected prior](https://github.com/zaiisao/MARDM/blob/41cd76acbae92840346530ec8a98b5ac6915388f/research/contact_prior_corrected_diagnostics/REPORT.md).
- [S-new05 base generator manifest](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/research/full_dataset_contact_diffusion_recovery/CHECKPOINT_MANIFEST.json).
- [S-new06 trained direct-only report](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/research/direct_only_contact_conditioning_training/REPORT.md), [projection manifest](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/research/direct_only_contact_conditioning_training/artifact_manifest.json).
- [S-new07 direct source MARDM](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/models/MARDM.py), [DiffMLPs](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/models/DiffMLPs.py), [PhysMARD](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/models/PhysMARD.py).
- [S-new08 suppressed physical continuation](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/research/physical_likelihood_continuation/REPORT.md) and [matched gradients](https://github.com/zaiisao/MARDM/blob/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6/research/same_prediction_gradient/REPORT.md).
- See companion PhysMARD_INTEGRATION_AUDIT.md for detailed report blobs, branch inventory, precise settings and acceptance conditions, including offline audits. Server manifests read, actual binaries not independently loaded in this audit. No scientific closures.

## Direct-only integration verification

TE-08 has a scoped implementation correction on this branch. Ordered contact features now enter native MSE, continuous NELBO, every DDIM proxy call and both native generation entry points. The frozen-target input intervention and gradient ownership are recorded in [checkpoint_gradients.json](verification/direct_consolidation/checkpoint_gradients.json). The 48-source archived generation is reproduced in [checkpoint_parity.json](verification/direct_consolidation/checkpoint_parity.json). This establishes implementation parity and connectivity, including the distinction between state-dependent targets and state-dependent predictions. It does not resolve physical compliance.

TE-09 remains PARTIAL for this branch pending independent scientific use. Canonical variance, geometry-gradient, penetration, representation and masking behavior is retained; the selective port and remaining limitations are described in [CONSOLIDATION_REPORT.md](CONSOLIDATION_REPORT.md). No scientific issue is closed. CC-01–04, LO-01–04/06–08, PE-01–05, MR-04, TE-01 and TE-04 retain their original closure criteria. The direct-only choice is a working candidate, with the historical dual-pathway advantage retained in the evidence.

## Physics-ready preservation audit

The direct-only profile passed the final host regression suites (196 and 25 tests) and 31 mutation probes. The read-only eight-batch calibration restored a fixed coefficient of 8.147538346047993e-8. See PHYSICS_READINESS_REPORT.md and research/physics_ready_contract/calibration.json. LO-04 and LO-07 remain open: scale calibration does not establish useful motion-preserving learning. No scientific issue is closed by these checks. The canonical continuation runner remains outstanding.

### Canonical physics continuation — interim monitoring

At 100 updates, raw fixed-plan sticking speed fell 18.46 cm/s (paired 95% CI −23.19 to −14.14, n=46), while moving-source root speed fell 23.1% (CI −37.1% to −8.2%, n=32) and swing speed fell 12.6% (CI −28.9% to +3.6%, n=31). EMA reductions were 6.8% and 5.2%. This is a motion-suppression warning, not evidence of improved coordination. The 250-update evaluation is pending. See research/canonical_physics_continuation/results/.

The canonical continuation stopped at 250 updates after sustained moving-source root suppression. Raw root speed fell 57.7% (95% CI 47.5–65.3% reduction, n=32) and swing speed fell 32.1% (17.0–46.5%, n=31). EMA root speed fell 15.3%. Fixed-plan sticking improved while raw event F1 worsened. See [continuation report](research/canonical_physics_continuation/REPORT.md). LO-04 and LO-07 remain open. Later milestones were not executed.

### Reconstruction and movement-preservation diagnostic

The read-only [diagnostic](research/reconstruction_motion_preservation_diagnostic/REPORT.md) found that native MSE opposes root-only reduction on average, with a shallow local cost. A movement-neutral latent direction reduced physical NLL on all 48 sources at RMS 0.001, while the combined prediction intervention improved on 32/48. Full-mask proxy movement declined more than native teacher-forced movement at step 250. Actual checkpoint displacements and hypothetical AdamW directions differed from the local unit-SGD predictions. LO-04 and LO-07 remain open. These interventions do not establish a unique cause or a motion-preserving training solution.

### Canonical shared-objective correction

LO-04 and LO-07 remain scientifically open. The [correction report](research/canonical_objective_correction/REPORT.md) verifies one shared prediction, length-aware encoding and prior inference, and a scoped generation regularizer. The 48-source latent probe found local descent with approximately preserved movement. Calibration and hypothetical AdamW steps still show suppression risk. Checkpoint target compatibility changes materially under padded batching. No sustained training or native-generation benefit has been demonstrated. Existing closure criteria remain unchanged.

### Corrected shared-objective training — movement gate failed

[Canonical corrected training](research/canonical_corrected_training/REPORT.md) completed 100 reconstruction updates and stopped after 50 physics updates. Raw moving-source root speed fell 25.1% and 26.7% at physics 25 and 50; swing fell 19.2% and 20.9%. Sliding and drift improved, but movement preservation failed. Local gradient and AdamW displacement probes are recorded in the training log. LO-04 and LO-07 remain open. No reserved-panel confirmation or later physics milestones were run.

## 2026-12-22 — upstream restoration audit
- Verified upstream baseline `4579ec83a97340f5bffcad71ccbc212c0735028d` and pre-audit tip `8bd94808abca8f51a4dd8ee3bf0ee9566f65866f`; see `UPSTREAM_RESTORATION_AUDIT.md` and path inventory.
- Existing LO-01/LO-03/LO-04/LO-07 and TE-06/TE-09 remain open. The recent shared DDIM data objective changed timestep sampling, repetitions, estimate, and reduction relative to native. Restored candidate retains native selected-token objective and captures its actual predictions for physics. Numeric parity and checkpoint execution not yet verified; no claim of motion suppression resolution.
- Metadata discrepancy: historical profile says 263 motion channels while actual native AE/normalization use 67. New profile says 67; old hash-bound manifests retained intact. No checkpoint silently reinterpreted.
- Historical objective and legacy training CLI archived/gated. No physical coefficient selected or training launched.

### Upstream-aligned native continuation

The [single continuation](research/upstream_aligned_continuation/REPORT.md) passed native parity and shared-prediction preflight, then stopped at 25 updates for severe raw movement suppression. Moving root and swing speeds fell 66.7% and 63.6%, while contact event F1 deteriorated. LO-04 and LO-07 remain open. The new calibration and paired evidence are recorded with the run.

### Consolidated inference pipeline
[Frozen matched evaluation](research/consolidated_inference_pipeline/REPORT.md) mitigates sticking speed and excursion without material root/swing suppression, but fails end-to-end acceptance. Prior-plan sticking fell 2.08 cm/s [1.38, 2.85] and peak excursion 0.71 cm [0.46, 0.99]; sliding-state speed rose 1.88 cm/s [0.93, 3.03]. Contact event F1 remains approximately 0.09. LO-04/LO-07 and contact conditioning issues remain open. No historical issue is closed by this bounded correction.
