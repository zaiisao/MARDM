# PhysMARD — post-consolidation integration audit
**Audit date:** December 21, 2026 (Asia/Taipei); some server artifacts bear December 22 names. **No training launched; no remote branches modified.**

## Decision
Create a NEW branch `research/physmard-physics-ready-direct` FROM canonical `1ec24606a8c73ee26668e3579d4abd62dc4bea07`, not from the latest direct-only tip. Transplant direct-only mode and full-dataset/frozen Arm C loading with explicit contracts. The user has selected direct-only for the next development stream; this is not a claim of superiority. It is a candidate for **physics-ready implementation**, not a validated physics-trained generator. Do not delete any branch, old checkpoints or evidence.

**Verified critical blocker:** the latest direct-only implementation has a direct 56-dimensional contact tensor in native loss and sampling, but neither the NELBO nor differentiable physics proxy forwards it. In direct-only mode the MAR contact residual is bypassed, rendering the predicted clean latent independent of the supplied contact condition at the proxy input (holding geometry/text/noise fixed). The physics loss itself still depends on the supplied state through targets; this is NOT evidence that the denoiser conditions on it. Fix both paths before continuation.

### Code-level audit
| File | Latest direct-only actual implementation | Canonical action |
|---|---|---|
| models/MARDM.py | around 286–303 constructs ordered direct features and forwards s to native DDPM forward; NELBO call omits s. Generation paths construct direct_s around 385 and 455. | Port mode and feature construction; pass selected repeated/masked s to NELBO; verify both generation entry points and CFG duplication exactly. |
| models/DiffMLPs.py | forward(target,z,mask,t,s) sends s; sample sends s. nelbo_loss at ~72 has no s and calls net with c=z; ddim_x0 at ~103 has no s and lambda net(x,step,c=z). | Add optional s to both, unchanged legacy defaults; all DDIM evaluations use identical token-aligned s, including terminal/zero-step and mixed t. Verify wrapper and CFG semantics. |
| models/PhysMARD.py | full_mask_probe at ~70–89 returns hidden only; proxy ~118–124 calls ddim_x0 without s. 276 lines vs 405 canonical. No optional physical variance or geometry-gradient modes, no ground_penetration_nll. | Keep canonical file, extend probe with valid selected direct features, preserving old public contract by explicit opt-in or structured internal return. Thread s into proxy. Restore all canonical modes, valid lengths, detached/full gradients and penetration. |
| train_physmard.py, physmard_contract.py, models/nelbo.py, evaluation_MARDM.py | differing blobs on direct tip vs final consolidated tip; old APIs cannot be assumed to include prior fixes. | Keep canonical production entry points, merge explicit loader/config paths only; tests must call those entry points, not a parallel research implementation. |
| models/contact_conditioning.py, DiffMLPs.py | direct path uses four frames × two feet × seven states; geometry retained in MAR, contact residual bypassed; bias-free contact_embed.weight trained independently. | Preserve original aligned-local/ordered path as a selectable legacy regression mode, but direct-only config must never accidentally reactivate contact residual. No new feature convention. |
| ISSUE_REGISTER.md | direct tip 9,000 chars vs canonical 65,656 and repair 77,130; TE-06 reused for a different issue. | Preserve authoritative old IDs; alias direct branch duplicated labels noncanonically, append evidence, no closures. |

## Evidence and integration decisions
**Evidence tiers:** V = inspected source/branch metadata; R = reported numerical experiment (not independently rerun in this turn); O = existing reproducible offline artifacts inspected; A = recommended architecture or assumption not yet validated. All comparisons are conditional on the stated dataset/panel/seed. Checkpoint hashes are manifest declarations, not locally hashed tensor binaries.

| Experiment / dependency | Finding and numerical scope | Disposition |
|---|---|---|
| Dec 19 consolidation | R: 176 regression/independent +25 frozen v2.1 tests =201; 17+4 mutation probes killed. Actual P0/J3 and native/CAWD AE decoded; native generation and disposable finite-grad optimizer smoke. CAWD-conditioned P0 unavailable. | **Keep** regression suites, provenance, semantics, canonical losses and evaluator controls. Do not claim those passed on direct-only. |
| Fixed geometry | R: constant reference approximation ~3.2 mm mean; pilot ~50% parameters, 4.7x faster, rigid nuisance TV ~1.74e-6, yaw zero. Synthetic seven-state macro-F1 .365 vs .498 learned. Other geometry experiment failed independent loading. | **Use fixed SMPL support as selected deployment assumption**, separate anatomical geometry from effective observation geometry. Keep learned geometry legacy; no claim universal superiority or terrain calibration. |
| UnderPressure supervision, multi-point physical likelihood repair | R: binary loading good; supervised region improvement scoped, pressure does not label individual seven physical states. Adding frozen height/velocity multipoint factors worsened region performance; Phase II not run. | Retain independent validation scripts; no pressure-trained default or forced multi-point potential. |
| Offline geometry/retarget/measurement audits | O: cached 20Hz S1–5 fit, S6–7 dev, S8–10 test; 605 nonstairs test windows; UP ankle-to-foot length 179–204 mm vs SMPL 134–135 mm, axes valid, landmark equivalence not known. Label-free counterfactual shortening/reanchoring + D raised held-out regional F1 77.20→79.19%, binary F1 92.13→93.38%; region-balance diagnostic combined F1 84.08%. Stairs poor under zero plane. | Preserve reproducible domain-specific diagnostic, no pressure labels for calibration, no blind production offsets/retarget promotion. |
| Posterior acceptance / targeted prior / balanced region | R: loading and region acceptable for bounded downstream conditioning, not seven-state truth; transition M dominates cumulative chain KL, initial pi can be worse per step, scope limited. Region uniform evaluation can improve region score without learning better M; balanced training did not pass prior gates. | Retain exact FFBS, state order, probabilities and subject splits; reject automatic region balancing or uniform M in generation. |
| Full-data fit | R: train all available eligible HumanML3D captions/sources rather than pilot. Unconstrained likelihood collapsed stick SD 3.26→0.43 cm/s; slide 20.9→3.45; low-speed slide 32.34%; 1 mm TV .3587; UP F1 .7428→.6480. | Superseded by frozen Arm C. Preserve comparisons, never unfreeze scales silently. |
| Full-data frozen Arm C / final validation | R: freeze all nine physical likelihood params (bitwise); low-speed slide .35%, 1 mm TV .0568; UP region F1 .7428 exact parity; common-teacher caption gain 16.32 vs 16.39, own TV .441 vs .467. Posterior accepted conditionally; air-height 77% nominal-band coverage, free velocity 63.9%, z-SD 3.41/2.24. | **Use** actual Stage I teacher posterior and Stage II deployment prior, fixed geometry, frozen scales and existing normalization; preserve tail weaknesses. |
| Likelihood recalibration | R: candidate robust/tail or Gaussian rescaling not promoted after regional gates; cleaner fit not sufficient. O: matched historical motions stricter likelihood reselects sticking (native 56.89→45.18%, weighted speed 5.81→4.49 without changed motion). | Keep existing frozen scales. Report predictive fit, fixed-plan residual distribution and posterior-weighted metrics separately. |
| Corrected prior diagnostics | R: physical-three short episode rates 46.4% vs posterior 45.5% (corrects EB-01 region-vs-physical conflation); binary LL 27.4→LO 20.7%, heterogeneous oracle Markov projection adds 12.6–14.4 pp in run/jump. CLIP reverse order cosine .9532/.9911; rare balance laterality weak. | Preserve corrected diagnostics and full prior. No mandatory semi-Markov rewrite or text encoder change. Do not claim prior fixed. |
| Component validation and iterative repair | R: correct text advantage .012 [.006,.018] nats/frame, geometry prior coverage 39.4%. Optional hard reorder corrected original-time neighborhood and two keys/token. Event-local readout scoped improvement (P0 CFG1 timing +.235, event error −77 ms), penetration +4.4 mm; decoded readout constructive improvements failed caption transfer, shared head and native capacity transfer rejected. Binary sequence loading readout improved sensor NLL but fine-state lift/native transfer failed (+19.6 cm/s sticking). | Integrate only isolated bug fix/tests that apply to retained modes. Keep readouts, alternative priors/geometry, ground reference as research opt-in, not production defaults. Suspended loop not restarted. |
| Velocity-gated physics | R: CFG1 fixed-plan stick A 25.8 B17.1 C18.3 D16.6 cm/s; selective gating small movement gain but timing not established; raw/EMA CI spans zero and gate not promoted. | Keep report and opt-in experimental gate if compatible, not default. |
| Downstream-readiness offline | O: fixed geometry plus frozen scales changed posterior assignments but prescribed historical stick speeds essentially unchanged (P0 47.73→47.85, J3 23.47→23.57 cm/s CFG1). Learned old P3 vs C on identical AE not reproduced, server-only weights. | Keep compatibility contract and caveat. Do not use heuristic uniform chain as actual Arm C. |
| Full-data reconstruction diffusion | R: 10,000 updates, 159,988 draws, 56,284 caption pairs, 9,404/9,405 sources, 2.84 passes; MSE .07478→.01210, event F1 .125, laterality −.003, stick 35.10. | **Use 10k EMA base weights**, no claim that MSE fixed execution. Distinguish raw and EMA checkpoints. |
| Physical likelihood continuation + same-prediction gradient | R: raw branch resume with coefficient 1.19467286e-7, stopped at 500, proxy root .237→.117 m, swing 1.757→.463; generated raw root .276→.202 and swing .583→.378; EMA stick 35.1→26.16, no reliable event gain. Matching prediction still suppressed root in 7/8, swing 11/13. | Reject as default, do not resume checkpoint or copy coefficient. Physical-term gradient attribution not solved. |
| Condition-input jacobian / direct denoiser | R: direct projection reaches AdaLN and produces latent/world differences; dual F1 .115→.232, shift .065→.185, side −.003→.145, slide response up 19.25 cm/s; text cosine .507→.470 (failed prereg mean threshold), 7/8 gates. | Keep direct conditioning and intervention tests. Dual archived comparator, not selected deployment. |
| Zero-shot direct-only | R: F1 .165, shift .070, swing .819 vs dual 1.212; MAR max plan difference zero, direct RMS nonzero. | Superseded by direct-only trained projection; zero-shot is not fair architecture capacity test. |
| Trained direct-only | R: 2k updates contact_embed.weight ONLY, native xstart MSE + calibrated paired difference MSE coefficient .17222657, 24,391 unique native pairs /9,054 sources, 117 paired items. F1 .177, shift .158, side .110, slide 30.856, stick 38.091 cm/s. Vs zero-shot stick −3.37 [−6.10,−.46]; vs dual F1 −.056 [−.111,−.017], swing −.159 [−.243,−.075], text .445 vs .470. | **Use user-selected trained direct-only candidate**, not proof superior or physically compliant. A full generator adaptation has not been run. |

Other pre-Dec-19 forks (CAWD/BWDR, PIDM/variance, oracle guidance, endpoint, old loss isolation) are retained through the canonical branch's optional implementation/provenance or archived source. No blanket cherry-pick. CAWD can improve AE reconstruction without physical optimization improvement; no compatible conditioned CAWD P0 verified. Endpoint weighting R-18/R-19 and B6 historical external evaluator remain unintegrated; don't quietly promote. Older alternative branch ancestry is shown below, not asserted to be a new post-consolidation fix.

## Canonical checkpoint composition
| Component | Source / SHA256 (manifest) |
|---|---|
| Generator | /disk3/jaehoon/full_dataset_contact_diffusion_recovery_20261221/step_10000.pt — ea2e4e2d2f64f53d8f810984f5c78890cfa331291af6cc13b2009f994312a607; state key model |
| Direct-only projection | /disk1/jaehoon/direct_only_contact_training_20261222/projection_02000.pt — b26ac4a8a1a221e4cd244e837881304a86e836982c78157c1a140f5768d22a98; weight, step, coefficient, optimizer; copy only weight into DiffMLPs.net.contact_embed.weight |
| AE | /disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar — a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79; key ae |
| Arm C Stage I | /disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage1_best_3407.pt — 726e699f5e23e5a8f82e4930884eb3e77be00cd4065241e2380e8c980c3ed51a; state_dict |
| Arm C Stage II | /disk3/jaehoon/full_dataset_frozen_20261221/C_frozen_stage2_best_3407.pt — b3b904119a61eb981fae993753019c0290ac07975d564063398e8050c6002949; state_dict |
| semantic evaluator | /disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar — c3568681166d7d50510700167fb6fa926081a3789047a3bca34ce4fdb2136a87 |
| historical raw 10k (not selected) | raw_10000.pt — 685a5d94a4fc8dbc30461794c858507c210570dc73a5d4bdccac07b2aecee90e |

Use original native HumanML3D 263-feature RIC, latent 512, 20 Hz, four frames/token, xstart cosine DDPM50, 18 MAR steps, CFG1 reference; verify actual checkpoint config, fixed support JSON, mean/std and evaluator provenance. Stage I estimates posterior on recorded training clips; Stage II samples text-conditioned chain at generation (zero observation emissions, actual learned pi/M); no pressure-label leakage or framewise argmax substitution. Preserve masks, left/right order and 49 transition semantics. Actual checkpoint load and binary hashes are server acceptance gates, not verified here. New combined artifact is warm-start state, not resumable old optimizer or EMA; never load projection optimizer as full optimizer. Archive component hashes, shape list and deterministic inference output. Do not tune hyperparameters or launch any optimization.

## Integration sequence and acceptance
1. Freeze refs and compare to merge base; use `git diff` with three-way semantic review. Restore canonical regression baseline, original full register, files from component repair only if their unique fix is contract-backed. Document every file's source and disposition. Import only needed research adapters and provenance artifacts, not competing production files/log dumps.
2. Implement explicit architecture config direct_only + compatibility modes; preserve native historical defaults outside named new config. Production train/eval/sample require mode and strict checkpoint identity; reject half-present geometry/state, mismatched representation, silent fallback.
3. Wire native, NELBO and full-mask DDIM shared path. For same masked tokens/noise/t/geometry/text and modified s, direct projection/denoiser/decoded world output must respond; MAR hidden unchanged exactly within deterministic numerical precision. Test direct weight and input gradients separately for prediction and each physical factor; do not use changing state target when isolating prediction sensitivity. Freeze AE params but preserve input differentiation; fixed geometry no gradients by design. Add state edit tests shifted/swapped/slide, identical geometry, padding, CFG1 and 4.5, mixed lengths and times including 0, both DDIM calls, repeated mask batch ordering, unconditional path reproduces saved behavior. Legacy s=None parity. Mutations that drop s in any route, swap side/order, detach prediction, change padding, or accidentally restore MAR contact MUST fail.
4. Integrate actual Arm C strict loader: reject missing or unexpected keys other than enumerated inactive historical parameters, test fixed geometry, original feature convention and source samples; frozen scales bitwise; verify FFBS normalization, transition semantics, zero-emission prior and old P0/J3 compatibility.
5. Preserve canonical physical objective alternatives and explicit selection. Named candidate uses native MSE reference (not a new objective choice); physics machinery available via flags; probe enabled only for forward diagnostics; constant Arm C scales as reference. NELBO, PIDM/additive, geometry policies, penetration remain available tested; no inference about preferred weight, no effective training default. No trainable geometry or likelihood changes in named profile.
6. Run original 201 tests (same frozen sets), 21 mutation probes, plus all new contracts. Report missing assets or experimental API failures individually; do not edit old tests to make them pass. Hash checkpoints and strict-load, run matched saved direct-only D panel inference with fixed RNG, reproduction tolerance set before seeing result; compare stage manifests and per-source arrays/metrics. Run bounded forward/backward only without optimizer step, check all owned gradients. If unavailable or mismatch, mark blocked. Do not train, resume, optimizer.step, or run overnight workflow.
7. Report exact physical residuals height/pitch/velocity/penetration vs frozen likelihood, calibration by state and t, fixed-plan velocities and drift, root/swing and bone/text preservation, event timing, side swaps and CFG. Compare recorded and AE reference if available. These are readiness diagnostics; no new performance gate closure. Publish only when implementation parity and artifact provenance gates pass, or push explicitly incomplete audit branch with blockers in status; do not label validated.

## Branch and evidence manifest
Canonical tip: 1ec24606a8c73ee26668e3579d4abd62dc4bea07. Main direct family fork point: ec3700bc602feb3138f9624206ca92e98eebfedd. Direct-only tip 24 ahead/1 behind; the one missing canonical commit is not safely interchangeable with the direct branch. Component repair 130 ahead with 300-file compare truncation. GitHub compares cap changed-file listings; the audit inspected relevant production blobs and reports not every file in those large arms. Codex must inventory full ancestry/path diffs locally before committing.

| Ref | Observed tip |
|---|---|
| research/direct-only-contact-conditioning-training | [ac6da9ce98d9](https://github.com/zaiisao/MARDM/commit/ac6da9ce98d9abe0350ea9c6197b68d2609cc7d6) |
| research/component-repair-loop | [d7d6740646c2](https://github.com/zaiisao/MARDM/commit/d7d6740646c238e3e110ef56144b8ce6ff4238a8) |
| research/full-dataset-frozen-likelihood | [712f9bb8c053](https://github.com/zaiisao/MARDM/commit/712f9bb8c053a7edd73d79a1468f4cd1a0601f47) |
| research/contact-prior-corrected-diagnostics | [41cd76acbae9](https://github.com/zaiisao/MARDM/commit/41cd76acbae92840346530ec8a98b5ac6915388f) |
| research/direct-denoiser-contact-conditioning | [726b9e148f8b](https://github.com/zaiisao/MARDM/commit/726b9e148f8be51acba89628be86b6f7aed54f95) |
| research/physical-likelihood-continuation | [1194c311e11f](https://github.com/zaiisao/MARDM/commit/1194c311e11fac3a9eb388c1e2129ef3c267956d) |
| research/full-dataset-contact-diffusion-recovery | [b8e4a102faad](https://github.com/zaiisao/MARDM/commit/b8e4a102faadbfbad01c03f8965f073d996738ef) |
| research/velocity-gated-physics-training | [4fecf570a973](https://github.com/zaiisao/MARDM/commit/4fecf570a973b4dfa7ce1cd1a459ef7fe29fa4a5) |
| research/component-validation-pipeline | [39bb717f3a46](https://github.com/zaiisao/MARDM/commit/39bb717f3a46f1802bde1fcc32426ed625b3b557) |

### Branch comparison inventory (ahead/behind relative to final consolidation)
| Branch | Status | Ahead/behind | Merge-base short SHA | Returned changed files |
|---|---|---:|---|---:|
| 02-bugfixes | behind | 0/107 | 404fe9d15fcb | 0 |
| 03-contact-model | behind | 0/100 | 517710e464f5 | 0 |
| 04-contact-conditioning | behind | 0/99 | ce81d544577a | 0 |
| 05-physics-supervision | behind | 0/98 | eaec45553578 | 0 |
| 06-physmard | behind | 0/96 | 0614f35a4149 | 0 |
| audit/foundational-discrepancies | diverged | 1/96 | 0614f35a4149 | 16 |
| main | behind | 0/115 | 4579ec83a973 | 0 |
| research/additive-variance-training | diverged | 8/2 | a617375fd10e | 86 |
| research/additive-vs-affine-gradient-diagnostic | diverged | 7/2 | a617375fd10e | 72 |
| research/blockwise-world-displacement | diverged | 10/2 | a617375fd10e | 112 |
| research/bwdr-phase-gradient-calibration | diverged | 13/2 | a617375fd10e | 134 |
| research/bwdr-phase-separated-ae | diverged | 17/2 | a617375fd10e | 152 |
| research/bwdr-position-velocity-ae | diverged | 12/2 | a617375fd10e | 128 |
| research/cawd-bottleneck-investigation | diverged | 24/2 | a617375fd10e | 194 |
| research/cawd-contact-posterior-audit | diverged | 26/2 | a617375fd10e | 212 |
| research/cawd-continuous-anchor-ae | diverged | 19/2 | a617375fd10e | 168 |
| research/cawd-mardm-baseline | diverged | 22/2 | a617375fd10e | 181 |
| research/cawd-physical-optimization-test | diverged | 25/2 | a617375fd10e | 198 |
| research/cawd-physics-informed-corrected | diverged | 28/2 | a617375fd10e | 252 |
| research/cawd-physics-informed-training | diverged | 27/2 | a617375fd10e | 232 |
| research/component-repair-loop | ahead | 130/0 | 1ec24606a8c7 | 300 |
| research/component-validation-pipeline | ahead | 7/0 | 1ec24606a8c7 | 116 |
| research/contact-conditioning-loss-isolation | diverged | 3/64 | 87cb072c21da | 36 |
| research/contact-likelihood-recovery | behind | 0/64 | 87cb072c21da | 0 |
| research/contact-posterior-acceptance | diverged | 6/1 | ec3700bc602f | 91 |
| research/contact-prior-coherence-audit | diverged | 29/2 | a617375fd10e | 258 |
| research/contact-prior-corrected-diagnostics | diverged | 9/1 | ec3700bc602f | 82 |
| research/contact-prior-targeted-validation | diverged | 5/1 | ec3700bc602f | 71 |
| research/corrected-oracle-contact-conditioning | diverged | 2/64 | 87cb072c21da | 18 |
| research/cv-variance-schedule-evaluation | diverged | 6/2 | a617375fd10e | 65 |
| research/direct-denoiser-contact-conditioning | diverged | 22/1 | ec3700bc602f | 300 |
| research/direct-only-contact-conditioning | diverged | 23/1 | ec3700bc602f | 300 |
| research/direct-only-contact-conditioning-training | diverged | 24/1 | ec3700bc602f | 300 |
| research/final-armc-posterior-validation | diverged | 9/1 | ec3700bc602f | 77 |
| research/fixed-geometry-contact | diverged | 3/1 | ec3700bc602f | 27 |
| research/full-dataset-contact-diffusion-recovery | diverged | 17/1 | ec3700bc602f | 300 |
| research/full-dataset-contact-training | diverged | 6/1 | ec3700bc602f | 62 |
| research/full-dataset-frozen-likelihood | diverged | 8/1 | ec3700bc602f | 69 |
| research/historical-physical-evaluation | diverged | 1/89 | 3a4847a213a8 | 20 |
| research/likelihood-calibration-validation | diverged | 9/1 | ec3700bc602f | 78 |
| research/mdm-proxy-distribution-control | diverged | 9/2 | a617375fd10e | 95 |
| research/nelbo-full-geometry-gradient | behind | 0/89 | 3a4847a213a8 | 0 |
| research/nelbo-inspired-loss | behind | 0/92 | ef327fe97f16 | 0 |
| research/nelbo-pidm-penetration | diverged | 4/89 | 3a4847a213a8 | 30 |
| research/oracle-contact-conditioning | diverged | 30/2 | a617375fd10e | 269 |
| research/oracle-physics-guided-diffusion | diverged | 31/2 | a617375fd10e | 273 |
| research/oracle-reverse-diffusion | diverged | 32/2 | a617375fd10e | 277 |
| research/original-pidm-distribution-control | diverged | 10/2 | a617375fd10e | 101 |
| research/physical-likelihood-continuation | diverged | 20/1 | ec3700bc602f | 300 |
| research/physical-likelihood-repair | diverged | 5/1 | ec3700bc602f | 63 |
| research/pidm-causal-distribution-mismatch | diverged | 11/2 | a617375fd10e | 110 |
| research/pidm-timestep-recovery | diverged | 3/2 | a617375fd10e | 41 |
| research/pidm-uncertainty-and-calibration | diverged | 4/2 | a617375fd10e | 52 |
| research/region-balanced-contact-training | diverged | 4/1 | ec3700bc602f | 53 |
| research/uncertainty-propagation-stages | diverged | 5/2 | a617375fd10e | 58 |
| research/underpressure-supervised-contact | diverged | 4/1 | ec3700bc602f | 39 |
| research/velocity-gated-physics-training | ahead | 5/0 | 1ec24606a8c7 | 49 |
| research/verified-physmard | behind | 0/2 | a617375fd10e | 0 |

### Primary reports and manifests (blob SHA)
| Ref | Path | Blob SHA |
|---|---|---|
| research/physmard-consolidated | [CONSOLIDATION_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/physmard-consolidated/CONSOLIDATION_REPORT.md) | `b01d8af9c9609c9027023775273638f091b509d9` |
| research/physmard-consolidated | [ISSUE_REGISTER.md](https://github.com/zaiisao/MARDM/blob/research/physmard-consolidated/ISSUE_REGISTER.md) | `c7857bc7a5bc7d584adc958db664a3d636bc947f` |
| research/direct-only-contact-conditioning-training | [ISSUE_REGISTER.md](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/ISSUE_REGISTER.md) | `5797e9851d0e2eedecf70c3816e89b9ff73e3aa7` |
| research/component-repair-loop | [ISSUE_REGISTER.md](https://github.com/zaiisao/MARDM/blob/research/component-repair-loop/ISSUE_REGISTER.md) | `fb1dec778a3a46963dffa1f69300fc777187b1af` |
| research/component-validation-pipeline | [ISSUE_REGISTER.md](https://github.com/zaiisao/MARDM/blob/research/component-validation-pipeline/ISSUE_REGISTER.md) | `fc518f82ff177091762ef65eeae82da8b0f0fb12` |
| research/fixed-geometry-contact | [research/fixed_geometry_contact/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/fixed-geometry-contact/research/fixed_geometry_contact/REPORT.md) | `976db8048bde54c9301acf6209aafd4b887c07a6` |
| research/contact-posterior-acceptance | [research/contact_posterior_acceptance/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/contact-posterior-acceptance/research/contact_posterior_acceptance/REPORT.md) | `4dced21953d73c598d4bb239110137c4d132ca43` |
| research/contact-prior-targeted-validation | [research/contact_prior_targeted_validation/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/contact-prior-targeted-validation/research/contact_prior_targeted_validation/REPORT.md) | `42fee830831a6580b72b96bfbcfd12c6aac775f7` |
| research/region-balanced-contact-training | [research/region_balanced_contact_training/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/region-balanced-contact-training/research/region_balanced_contact_training/REPORT.md) | `3f0bb55b34805efd1892c339b999446c1221069e` |
| research/full-dataset-contact-training | [research/full_dataset_contact_training/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/full-dataset-contact-training/research/full_dataset_contact_training/REPORT.md) | `dc7198b1fe859c20c501b520dc04e4d1de336a3d` |
| research/full-dataset-frozen-likelihood | [research/full_dataset_frozen_likelihood/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/full-dataset-frozen-likelihood/research/full_dataset_frozen_likelihood/REPORT.md) | `f0c935e2db50182a4e8bbfcb9c5b5e56f51e5f2d` |
| research/final-armc-posterior-validation | [research/final_armc_posterior_validation/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/final-armc-posterior-validation/research/final_armc_posterior_validation/REPORT.md) | `cdd5c817d73e61cd43997353dd9e737954b058b9` |
| research/final-armc-posterior-validation | [research/final_armc_posterior_validation/manifest.json](https://github.com/zaiisao/MARDM/blob/research/final-armc-posterior-validation/research/final_armc_posterior_validation/manifest.json) | `fde3cce3112ac7fdfc59ca97178715bbc6c793ea` |
| research/likelihood-calibration-validation | [research/likelihood_calibration_validation/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/likelihood-calibration-validation/research/likelihood_calibration_validation/REPORT.md) | `9aa0e37b9198b51437779868dc32f57749568c27` |
| research/contact-prior-corrected-diagnostics | [research/contact_prior_corrected_diagnostics/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/contact-prior-corrected-diagnostics/research/contact_prior_corrected_diagnostics/REPORT.md) | `d947a8b49195e45be56ff083f857a13eafac4e5b` |
| research/underpressure-supervised-contact | [research/underpressure_supervised_contact/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/underpressure-supervised-contact/research/underpressure_supervised_contact/REPORT.md) | `9006b8a01c6a64c9238752da353ed6ebcd3ab54a` |
| research/physical-likelihood-repair | [research/physical_likelihood_repair/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/physical-likelihood-repair/research/physical_likelihood_repair/REPORT.md) | `8d1280e58bffccc9ed98a15d1df0f6ae5130e599` |
| research/velocity-gated-physics-training | [research/velocity-gated-physics-training/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/velocity-gated-physics-training/research/velocity-gated-physics-training/REPORT.md) | `0d8d6ad269d2633e17c898401b4947c69a5f738c` |
| research/component-repair-loop | [research/component_repair_loop/FINAL_REPORT.md](https://github.com/zaiisao/MARDM/blob/research/component-repair-loop/research/component_repair_loop/FINAL_REPORT.md) | `d79e7c3a241da5d90471c88308898d989f04254d` |
| research/component-validation-pipeline | [research/component_validation_pipeline/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/component-validation-pipeline/research/component_validation_pipeline/REPORT.md) | `a5bdcb3b8a18d5b76b5527cad75caae82f92973d` |
| research/direct-only-contact-conditioning-training | [research/direct_only_contact_conditioning_training/training_manifest.json](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/direct_only_contact_conditioning_training/training_manifest.json) | `11eec997e5e1695d2808fda0ac66c49a488bf76d` |
| research/direct-only-contact-conditioning-training | [research/direct_only_contact_conditioning_training/artifact_manifest.json](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/direct_only_contact_conditioning_training/artifact_manifest.json) | `c077fa7045c5a294b691075e7e98c486aac6e617` |
| research/direct-only-contact-conditioning-training | [research/full_dataset_contact_diffusion_recovery/CHECKPOINT_MANIFEST.json](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/full_dataset_contact_diffusion_recovery/CHECKPOINT_MANIFEST.json) | `b8e5d1a993bcd292a430894488336fcb6769e68f` |
| research/direct-only-contact-conditioning-training | [research/physical_likelihood_continuation/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/physical_likelihood_continuation/REPORT.md) | `81f618bddc6488c06c4de1be2edb4f61158ca98a` |
| research/direct-only-contact-conditioning-training | [research/same_prediction_gradient/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/same_prediction_gradient/REPORT.md) | `29699bf6e9e1afa8c06446722c2e63a0401c7bf7` |
| research/direct-only-contact-conditioning-training | [research/direct_only_contact_conditioning_training/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/direct_only_contact_conditioning_training/REPORT.md) | `cfa614a3736c1f79abf16ac0e4028f36efc9fb93` |
| research/direct-only-contact-conditioning-training | [research/direct_only_contact_conditioning_training/train.py](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/direct_only_contact_conditioning_training/train.py) | `f6f681293baa78ef176f17f597230c761f400cde` |
| research/direct-only-contact-conditioning-training | [research/direct_only_contact_conditioning_training/evaluate.py](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/direct_only_contact_conditioning_training/evaluate.py) | `e46a7a05dbd2ccf4e0e4ebed9aeb5cea9e04ed7b` |
| research/direct-only-contact-conditioning-training | [research/full_dataset_contact_diffusion_recovery/common.py](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning-training/research/full_dataset_contact_diffusion_recovery/common.py) | `e2eeb256b106c3537f068d279bc67449aeb0ab6d` |
| research/direct-only-contact-conditioning | [research/direct_only_contact_conditioning/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/direct-only-contact-conditioning/research/direct_only_contact_conditioning/REPORT.md) | `7959a0d953dc192a7eded133b07fa4896baa8d6d` |
| research/direct-denoiser-contact-conditioning | [research/direct_denoiser_contact_conditioning/REPORT.md](https://github.com/zaiisao/MARDM/blob/research/direct-denoiser-contact-conditioning/research/direct_denoiser_contact_conditioning/REPORT.md) | `4c2cac5931dbfcf12fc4a1a008b3ba21b8211293` |

### Inspected implementation blobs
| Ref | Path | Blob SHA |
|---|---|---|
| research/physmard-consolidated | models/MARDM.py | `edfe96e2c362b6860e10ff361f4bfeb19530beb5` |
| research/physmard-consolidated | models/DiffMLPs.py | `975c2f3d3ff1ef55ae8446e95e388f55bb69099f` |
| research/physmard-consolidated | models/contact_conditioning.py | `7fb2a32ba8fead5262181d33a055738fd02b7ff2` |
| research/physmard-consolidated | models/PhysMARD.py | `5f85b9cc56fd01fba1b9f6811d085423b6fb7e35` |
| research/physmard-consolidated | models/joint_objective.py | `009157d3dd7b3508f8003d7b5452a3086ee8e3df` |
| research/physmard-consolidated | models/pidm_ddim.py | `d87d2f12e41bab52fdbd7ca35bb259882d654af6` |
| research/physmard-consolidated | models/nelbo.py | `d98267b4f137861c7fdb9ed851b6d01933846ea0` |
| research/physmard-consolidated | train_physmard.py | `e5964f829e6eba350e1c7d98344652e88e45a168` |
| research/physmard-consolidated | physmard_contract.py | `a7effe5a121a0eb431a11dca146a6525cefcad95` |
| research/physmard-consolidated | edit.py | `ed89e8b989b58be0b52a402699c5a0faba2d730c` |
| research/physmard-consolidated | evaluation_MARDM.py | `722efe42cdd92513d8514c1566c02676ce81c9ae` |
| research/direct-only-contact-conditioning-training | models/MARDM.py | `e978ead08355733ea536fc11e749f91b9947a782` |
| research/direct-only-contact-conditioning-training | models/DiffMLPs.py | `8bec818f3058e9a2ba7ceeae62d808937afc9e95` |
| research/direct-only-contact-conditioning-training | models/contact_conditioning.py | `7c179a549adca85e99bb20dd0d4bae12e9939f3f` |
| research/direct-only-contact-conditioning-training | models/PhysMARD.py | `0216b6acfa3d81dfb47bb69a19eef02eb5f9b93c` |
| research/direct-only-contact-conditioning-training | models/joint_objective.py | `009157d3dd7b3508f8003d7b5452a3086ee8e3df` |
| research/direct-only-contact-conditioning-training | models/pidm_ddim.py | `d87d2f12e41bab52fdbd7ca35bb259882d654af6` |
| research/direct-only-contact-conditioning-training | models/nelbo.py | `8d3ad276b378b2f2385e8e06ce1f17ac30bc5e9a` |
| research/direct-only-contact-conditioning-training | train_physmard.py | `e4fb85b10f2a9f1098707d66112bdef838eeb2a2` |
| research/direct-only-contact-conditioning-training | physmard_contract.py | `9ac908fea9dc1b25e37c79574e370fea6a0cd84c` |
| research/direct-only-contact-conditioning-training | edit.py | `ed89e8b989b58be0b52a402699c5a0faba2d730c` |
| research/direct-only-contact-conditioning-training | evaluation_MARDM.py | `e5c571652b290396f7a8aa15e22c446f69c90ba1` |
| research/component-repair-loop | models/MARDM.py | `02d50742916f668b947d316a8333cfc97451ab38` |
| research/component-repair-loop | models/DiffMLPs.py | `975c2f3d3ff1ef55ae8446e95e388f55bb69099f` |
| research/component-repair-loop | models/contact_conditioning.py | `bb5677e6c96f710ab2d8cf2e66eb2afb97cb1f2b` |
| research/component-repair-loop | models/PhysMARD.py | `5f85b9cc56fd01fba1b9f6811d085423b6fb7e35` |
| research/component-repair-loop | models/joint_objective.py | `009157d3dd7b3508f8003d7b5452a3086ee8e3df` |
| research/component-repair-loop | models/pidm_ddim.py | `d87d2f12e41bab52fdbd7ca35bb259882d654af6` |
| research/component-repair-loop | models/nelbo.py | `d98267b4f137861c7fdb9ed851b6d01933846ea0` |
| research/component-repair-loop | train_physmard.py | `e5964f829e6eba350e1c7d98344652e88e45a168` |
| research/component-repair-loop | physmard_contract.py | `a7effe5a121a0eb431a11dca146a6525cefcad95` |
| research/component-repair-loop | edit.py | `ed89e8b989b58be0b52a402699c5a0faba2d730c` |
| research/component-repair-loop | evaluation_MARDM.py | `722efe42cdd92513d8514c1566c02676ce81c9ae` |
| research/velocity-gated-physics-training | models/MARDM.py | `edfe96e2c362b6860e10ff361f4bfeb19530beb5` |
| research/velocity-gated-physics-training | models/DiffMLPs.py | `975c2f3d3ff1ef55ae8446e95e388f55bb69099f` |
| research/velocity-gated-physics-training | models/contact_conditioning.py | `7fb2a32ba8fead5262181d33a055738fd02b7ff2` |
| research/velocity-gated-physics-training | models/PhysMARD.py | `c089d6ab3bd7bccca110ca1ef7ed07b418ce1a9e` |
| research/velocity-gated-physics-training | models/joint_objective.py | `009157d3dd7b3508f8003d7b5452a3086ee8e3df` |
| research/velocity-gated-physics-training | models/pidm_ddim.py | `d87d2f12e41bab52fdbd7ca35bb259882d654af6` |
| research/velocity-gated-physics-training | models/nelbo.py | `d98267b4f137861c7fdb9ed851b6d01933846ea0` |
| research/velocity-gated-physics-training | train_physmard.py | `efc4434eeddaa61254c7e14160b2fc1039b535ae` |
| research/velocity-gated-physics-training | physmard_contract.py | `a7effe5a121a0eb431a11dca146a6525cefcad95` |
| research/velocity-gated-physics-training | edit.py | `ed89e8b989b58be0b52a402699c5a0faba2d730c` |
| research/velocity-gated-physics-training | evaluation_MARDM.py | `722efe42cdd92513d8514c1566c02676ce81c9ae` |
| research/nelbo-pidm-penetration | models/MARDM.py | `fca186a206bac3947a7305cf86a39bfc7592eca6` |
| research/nelbo-pidm-penetration | models/DiffMLPs.py | `738db610996ece58df4076f11280ce2770c8a9d0` |
| research/nelbo-pidm-penetration | models/contact_conditioning.py | `e447612559c4f3312e6d3ded26f388274a7e093c` |
| research/nelbo-pidm-penetration | models/PhysMARD.py | `646bb2c81aa50e7955879ab5f597c371c8f00967` |
| research/nelbo-pidm-penetration | models/joint_objective.py | `f19a7e068f2be62b95f2eec23df4f65202fdf6ed` |
| research/nelbo-pidm-penetration | models/pidm_ddim.py | `d87d2f12e41bab52fdbd7ca35bb259882d654af6` |
| research/nelbo-pidm-penetration | train_physmard.py | `0d3fd172b6afb302965d4938168b23a563c4dc8a` |
| research/nelbo-pidm-penetration | edit.py | `0944f6c0ae7d363d741e1604b43cf926792ba7bd` |
| research/nelbo-pidm-penetration | evaluation_MARDM.py | `e5c571652b290396f7a8aa15e22c446f69c90ba1` |

## Explicit uncertainty
This is an evidence-led integration decision, not a new experimental result. Existing offline audit scripts and reports were read, not rerun. Server checkpoints, test execution, training logs and generated arrays are not all locally available; no new GPU experiments performed. Source inspection proves missing conditioning arguments; how much adding them changes physics training is an untested hypothesis. User-selected direct-only and fixed geometry are reasonable simplifications for development but neither guarantee physical generation. The actual main remaining scientific goal is to enforce the prescribed contact state while preserving motion, not improve contact metrics by relabeling or slowing motion.