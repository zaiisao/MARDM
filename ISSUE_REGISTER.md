# PhysMARD Permanent Issue Register

**Canonical Branch:** `research/physmard-consolidated` (base: `origin/research/verified-physmard` at `a617375`)  
*Note:* The external `ISSUE_REGISTER.md` attachment referenced in the consolidation brief was not present in the session upload directory. This register seeds all issues directly verified from repository history, `IMPLEMENTATION_AUDIT.md`, and session experiments. Keep all IDs stable.

| ID | Category | Summary | Originating Branch / Commit | Status | Verification Evidence |
|---|---|---|---|---|---|
| **FIX-01** | Diffusion / Objective | Continuous direct-$z_0$ variational likelihood (`nelbo_loss`), endpoint NLL, reverse-process KL, exact reductions | `research/verified-physmard` (`a617375`) | **INCORPORATED** | Already present in `models/nelbo.py`, `models/DiffMLPs.py` |
| **FIX-02** | Contact Semantics | Corrected 7-state definitions and all 49 `(prev, cur)` transition pairs (`STICK`, `SLIDE`, `FREE`) | `research/verified-physmard` (`a617375`) | **INCORPORATED** | `pytest tests/test_contact_transition_semantics.py` (passed) |
| **FIX-03** | Contact Geometry | Singular-geometry validation and support-point boundary handling | `research/verified-physmard` (`a617375`) | **INCORPORATED** | `pytest tests/test_contact_geometry_boundary.py` (passed) |
| **FIX-04** | AE / Padding | Valid-length decoding independent of surrounding padded batch entries | `research/verified-physmard` (`a617375`) | **INCORPORATED** | Already present in `models/AE.py` |
| **FIX-05** | Conditioning | Recovered `aligned_local` contact cross-attention & `ordered_state_projection` | `research/contact-likelihood-recovery` (`87cb072`) | **INCORPORATED** | Present in `models/contact_conditioning.py` |
| **FIX-06** | Representation (Optional) | Verified BWDR & CAWD ($\lambda=0.10$) differentiable transforms and adapter | `research/cawd-mardm-baseline` (`be46328`) | **PRESERVED (OPTIONAL)** | `utils/bwdr.py`, `utils/cawd.py`, `utils/cawd_adapter.py`; `ric_err=2.38e-07`, `world_err=2.38e-07` |
| **TE-06** | Evaluation | Contact-state reassignment can artificially lower `vel_nll` without improving actual sticking speed | `research/cawd-contact-posterior-audit` (`1f7d1e5`) | **OPEN (MITIGATED IN EVAL)** | Report both common-oracle/fixed-state metrics and velocity-independent `h < 5 cm` grounded metrics |
| **TE-07** | Experimental Fidelity | Ad-hoc experimental scripts substituted fixed geometry, frame-wise contact argmax, one-call partial estimators, and simplified loss averages for canonical J3 | `research/cawd-physics-informed-training` (`ec723e9`), `research/contact-conditioning-loss-isolation` (`5b99b9b`) | **OPEN (POLICY)** | Future J3 experiments MUST call `physmard_contract.py` / `train_physmard.py` |
| **SCI-01** | Scientific | VLB weighting weakens contact-conditioning sensitivity (`B -> C`: `z_diff` `-25.9%`) and conflicts with `B_velocity` on `ordered_state_projection` (`cos=-0.419`) | `research/contact-conditioning-loss-isolation` (`5b99b9b`) | **OPEN** | Confirmed in 6-arm ablation + Stage-2 grad diagnostic |
| **SCI-02** | Scientific | Corrected `P0`/`J3` strongly modulate motion magnitude/bilateral jump timing (`best_lag=+20f`), but not alternating unilateral walking phase (`best_lag=0f`) | `research/corrected-oracle-contact-conditioning` (`515b145`) | **OPEN** | Confirmed across 5 prompts × 5 arms × 3 checkpoints |
| **SCI-03** | Scientific | Oracle-guided reverse diffusion (`50/50` in-loop steps) reduces sticking (`-8.2%` Native, `-4.1%` CAWD), milder than post-gen refinement (`-61.1%`, `-27.2%`) | `research/oracle-reverse-diffusion` (`55fe12f`) | **OPEN** | Confirmed on `"A person walks forward."` (16 seeds) |
| **SCI-04** | Scientific | CAWD improves AE reconstruction and CFG stability, but does **not** improve slip-vs-motion-preservation under P3 likelihood in latent space | `research/cawd-physical-optimization-test` (`f5a1360`), `research/cawd-physics-informed-corrected` (`1583950`) | **OPEN / CONTRADICTED** | Do not assume CAWD solves physics-informed generation |
| **SCI-09** | Scientific | Full-dataset unconstrained Stage I fitting collapses `stick_speed_sd` (`3.26→0.43 cm/s`) and `slide_speed_sd` (`20.9→3.45 cm/s`), causing `32.34%` grounded `SLIDE < 2 cm/s`, `1 mm` perturbation TV `0.3587`, and UnderPressure regression (`regF1: 0.7428→0.6480`). Freezing all 9 likelihood params (Arm C) resolves collapse (`SLD_lt2: 0.35%`, `1mm TV: 0.0568`, exact UP parity), retains `99.6%` common-teacher text gain (`+16.32`), and lowers `own_tv` (`0.467→0.441`), while laterality (`-0.0024`) and short-episode fragmentation (`60.6%` 3-cat / `26.9%` bin) persist | `research/full-dataset-contact-training` (`5188e57`), `research/full-dataset-frozen-likelihood` | **MITIGATED (PARTIAL)** | Verified bitwise frozen (`max_diff=0.0e+00`) across full HumanML3D seed 3407 |
| **SCI-05** | Scientific | Contact-prior sequence KL (`96.4%`), framewise marginal TV (`LL=0.559 -> LO=0.038`), and switch-freq 90% calibration (`75.4% -> 87.8%`) are dominated by transition matrices $M_{\eta,t}$; initial-state $\pi_\eta$ errors are 4× worse per step (`KL=0.959` vs `0.241`) and persist with half-life `1.15–1.40 s` | `research/fixed-geometry-contact` (`prior_component_diagnostic/`) | **OPEN** | Verified across 3 seeds × A/B/C with exact oracle reconstruction `<1e-12` |
| **SCI-06** | Scientific | On 64 disjoint UnderPressure binary foot-loading motions, exact posterior reproduction (`OO`) **degrades** F1 vs. the learned prior (`LL`) across A/B/C (Config C: `0.9428` vs `0.9888`, Brier `0.1007` vs `0.0380`), exposing a posterior-supervision limitation | `research/fixed-geometry-contact` (`prior_component_diagnostic/`) | **OPEN** | Disclosed: cache is HumanML3D train-aligned (`test_partition_accessed: false`), 64 motions disjoint from 512 train IDs |

### Region-balanced contact training

The matched three-seed experiment found that region-uniform evaluation improves
pressure-region classification, while balanced initialization and factorized
training do not improve common-reference prior sequence KL. Caption advantage
increased after distillation, but bilateral and temporal execution remain
unverified. SCI-05 and SCI-06 retain their existing open status. See
`research/region_balanced_contact_training/REPORT.md` for the separate
uniform-prior and learned-prior results and retargeting limitations.

### Full-dataset contact-conditioned diffusion recovery

Historical issue definitions below are retained from `research/component-repair-loop`. Statuses remain scoped to the original evidence.

| ID | Historical finding | Status | Priority | Dependencies |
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
| PE-01 | Prescribed sticking still slips when grounded | CONFIRMED | P0 | CC-03, MR-04 |
| PE-02 | Prescribed airborne states often remain grounded | CONFIRMED | P0 | CC-03, CP-03 |
| PE-03 | Sticking, sliding and free motion not reliably distinguished | CONFIRMED | P1 | CC-02, LO-04, CP-01 |
| PE-04 | Generated physical residual distributions remain miscalibrated | CONFIRMED | P0 | PE-01–03, LO-06, TE-01, TE-04 |

The 10k reconstruction-only run improves held-out MSE, but does not establish
better temporal advantage than P0. Native event F1 remains 0.125 and the
side-swap grounding response projection is -0.003. CC-02 is partially
mitigated under teacher forcing. CC-03 and PE-01–04 remain open. CC-04 remains
a hypothesis because the experiment does not isolate within-token order.
LO-03 has a bounded fresh-AdamW comparison, which does not resolve long-run
optimizer attribution. LO-01, LO-02, LO-04 and LO-05 retain their historical
scope. No issue is closed by the reconstruction result.

TE-07 remains open as a fidelity policy. This run explicitly calls native
`MARDM.forward_loss` with frozen Arm C temporal paths and no physical term.
The production physical estimator was used only in the bounded Phase I
diagnostic. Evidence and limitations are in
`research/full_dataset_contact_diffusion_recovery/REPORT.md`.
