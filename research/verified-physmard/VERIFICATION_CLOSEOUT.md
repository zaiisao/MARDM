# Targeted verification closeout for corrected training

This closeout addresses the research-critical contracts needed for the corrected P3 → P0 → J3 experiment. It does not claim closure of all numbered entries in `FINAL_TRACEABILITY.csv`.

## Test evidence

Tests were run in `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python` on CPU unless otherwise stated.

| Area | Reused/new check | Result | Relevance to training |
|---|---|---|---|
| Geometry posterior draw | `final_suite/test_geometry_sampling_statistics.py`; 20,000 correlated Gaussian draws per each of two rows, fixed seed; analytic `mu` and `L Lᵀ`; mean and covariance element bounds at 5 standard errors; batched and separate production draws equal | PASS | Validates the pathwise full-covariance sampling operation used by P3 and J3. |
| Contact semantics / chain | Frozen v1 `test_sem`, `test_chain`, `test_ffbs`; frozen v2.1 all-49 transition test | PASS | Literal 49-pair sticking/sliding/free table, scalar/vector equality, independent exact path enumeration, mixed lengths and batch rows; 20,000 FFBS draws matched enumerated path probabilities at 5 binomial SE. |
| Physical likelihood | Frozen v1 `test_obs`, `test_physics`, `test_scales`; v2.1 transition and proxy tests; final nonfinite-padding/F=1 likelihood test | PASS in exercised fixtures | Independent scalar Gaussian NLL anchors, support transitions, masking, scales and physical-measurement detach boundaries. |
| Diffusion VLB and reductions | Frozen v1 `test_diff`, `test_reduce`; v2.1 finite-gradient production VLB; Phase 3 actual objective check | PASS in exercised fixtures | Independent cosine schedule/VLB anchors, unequal selected-token sequence sums and repeated-sample reduction; actual mixed-length J3 values matched independent A calculation. |
| Two-call DDIM and AE | Frozen v1 `test_proxy`; v2.1 frozen-decoder input gradient; actual checkpoint verifier; mixed-length AE tests and pretrained AE diagnostic | PASS | Analytic two-call derivative, live generator and decoder-input gradients, frozen AE parameters, valid-length per-row decode, mixed batch equals isolated valid-prefix decode. |
| Integrated A/B/C/D | v2.1 objective/gradient tests and `final_suite/verify_final_actual.py` | PASS for one actual batch | Independent term values and actual term-specific gradient ownership/detach boundaries on pinned J3/P3/AE artifacts. |
| Optimizer / EMA | v2.1 EMA test and one disposable actual optimizer step in final verifier | PASS for bounded update | Disjoint optimizer groups, LR warmup at step 1, trainable/frozen invariance, EMA initialization and one decay update. No pinned model was stepped. |
| Checkpoint restoration | Actual final verifier | PASS for identified artifacts | Strict base, P0 raw/EMA delta, P3, AE, J3 raw/EMA restoration; source checkpoint identities are in `final_suite/final_actual_checkpoint_real_motion_results.json`. |
| Feature statistics | `final_suite/test_first_velocity_statistics.py`; actual P3 buffer inspection | PASS | New fitting statistics repeat the first valid interval as the encoder does. Loaded historical buffers were not overwritten or recalculated. |

Latest targeted suite results: frozen v1 **26 passed**, frozen v2.1 **25 passed**, final focused tests **9 passed**. Historical v2.0 remains 18/23 with its five preserved fixture failures, as recorded in the final report. No production source changed after those regression runs; this closeout adds one independent sampling test.

## Normalization and initialization decision

The manuscript does not specify the exact frame-zero velocity value. The historical encoder repeats the first forward difference, and current training-statistics extraction now uses that same convention. For the new P3 refit, feature mean/SD are recomputed from the same pinned training clips so the posterior encoder and its normalization agree. No normalization buffers in any already trained posterior/checkpoint are replaced in place. The new P3 model is initialized afresh from anatomical geometry and weak-count contact priors, then follows the existing weak-supervision and label-free schedules.

## Existing verified experiment protocol to reuse

The prior corrected recovery used the exact reference split manifest SHA-256 `0bc797fda1952dd6da496029fb8bd8a53bf3f972dfa44e55a4f8697ef88f4622`, seed `20261204`, 512 train / 128 validation clips, 20 P3 weak-supervised epochs, then 64 label-free updates with geometry population frozen. P0 used base initializer SHA-256 `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57`, seed `2026121601`, batch 16, and 5,000 total updates as 3,000 contact-only + 1,000 contact/head + 1,000 resumed contact/head, EMA 0.99. J3 used the same seed, batch 4, 1,000 updates, generator/posterior/tolerance LR `1e-4 / 1e-5 / 1e-6`, 75-step linear warmup, AdamW betas `(0.9,0.99)`, weight decay `1e-5`, EMA 0.99, and no clipping. Checkpoint schedule is steps 0, 100, 300, and 1,000. The matching logs and configs live under `/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217` and are the primary comparison.

The AE checkpoint is `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; base initialization is as above. The previous P3/P0/J3 identities are in the existing `P3/manifest.json`, P0 configuration files, and J3 `completion.json`.

## Deferred checks and why they do not block this experiment

- Exhaustive item-by-item closure of all original numbered IDs is deferred: many IDs are only allocated by family ranges, and the acceptance report already flags that granularity. The specific training/generation paths above have executable evidence.
- Full 20k covariance tests across every posterior/population parameter configuration are deferred; the added test exercises correlated full-rank sampling and broadcasting, while exact formulas, gradients and checkpoint outputs are covered by existing tests.
- Large-corpus data leakage, every historical checkpoint serialization schema, broad hardware portability and a complete 256-case metric audit are outside this training launch. The run uses pinned split manifests and checkpoint hashes; evaluation artifacts will record the exact panel and paired outputs.
- Drift/jitter filter definitions and root-foot cancellation scalarization remain reportable evaluator contracts from the prior verification report. The experiment will reuse the prior corrected evaluator and explicitly separate those metrics from direct contact likelihood terms; no new objective or physical threshold will be inferred from them.

These deferred items limit the scope of scientific claims, but do not invalidate running the schedule-matched corrected experiment.


## Additional closeout tests (2026-12-17)

The focused training-critical suite was extended after the original final-phase report. `test_contact_chain_exact_ffbs.py` independently enumerates small production chains at mixed lengths, compares both log-partition implementations and node marginals, checks padded-potential invariance and batch independence, and compares 30,000 FFBS draws with exact path probabilities. `test_diffusion_vlb_reductions.py` independently checks continuous Gaussian endpoint NLL/reverse KL, timestep correction, repeated-sample averaging, valid-token sequence sums, padding exclusion and gradients. Both pass. The first attempted fixtures exposed an oracle table shape error and a float32 scalar promotion in the expected variance; these were corrected in the test fixtures only. No production behavior or expected mathematical result changed.

Remaining blockers still include the complete seven-state rare-bin FFBS statistical matrix, broader diffusion/proxy edge cases, comprehensive corpus preprocessing and EMA-resume boundaries. These are not needed to diagnose the current staged experiment’s core training path because the frozen integration suite, these independent numerical anchors, and the actual checkpoint objective smoke test cover the corresponding production paths at bounded scope. They remain explicitly unverified.


The full targeted closeout invocation passed **37 tests**: all 12 tests in `final_suite` and all 25 frozen v2.1 tests. The recorded JUnit/text report is `final_suite/closeout_20261217_junit.xml` and `final_suite/closeout_20261217_test_report.txt`. These results do not remove the separate preserved v2.0 fixture failures or the broader acceptance blockers in `FINAL_VERIFICATION_REPORT.md`.
