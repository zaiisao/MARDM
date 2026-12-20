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

### Targeted contact-prior validation

SCI-05 remains open. Config A Stage II has similar binary transition
rates to its posterior but more short physical and grounding episodes.
The paired grounding short-episode gap is +0.064 [0.050, 0.078].
Matched laterality prompts produce mean exact-marginal TV 0.034 and
negligible instructed-side grounding contrasts. Sparse support examples
in the actual cached first captions limit causal attribution. No further
training was justified by the fixed-teacher validation comparison.
See `research/contact_prior_targeted_validation/REPORT.md`.

### Final posterior physical consistency validation

SCI-05 and SCI-06 remain open. The frozen Config A posterior separates
rigid-point speeds, but 10.74% [8.68%, 13.05%] of STICK edge mass
exceeds 5 cm/s and 1.00% [0.75%, 1.29%] exceeds 10 cm/s on the original
validation panel. Synthetic millimeter perturbations substantially change
assignments. Independent sliding/rolling labels and landmark uncertainty
are missing; the physical appropriateness of these assignments remains
inconclusive. See `research/contact_posterior_acceptance/REPORT.md`.
