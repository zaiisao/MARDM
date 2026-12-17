# PhysMARD independent verification — Phase 2 report

**Scope:** phase 1 regression preservation plus the frozen v2.0 and corrected v2.1 partial suites. This is not complete acceptance. No training, checkpoint loading, GPU work or objective changes were performed. Tests ran with `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python` on CPU using synthetic inputs and production modules.

## Frozen inputs and authorship

- The phase 1 v1 package and results are unchanged. Its frozen suite manifest and original archive hashes remain in `PHASE2_STATUS.json`.
- V2.0 remains immutable: manifest SHA-256 `caa04af948c651af3580dc9e785de7d257c2b32cbbf83d844b79289a6941da46`, archive SHA-256 `4ff9d85d8cbfb2fd9d84497ad051e7c96b4b783ae4e95fc9af8a260bf86bbe86`.
- V2.1 is an additive corrected suite. Manifest SHA-256 `b2c98429d37fd29121519ccea4d1cb2a54f476e62914af5041d8f6c77be81780`; archive SHA-256 `31a95c8d53f15b61b42b848f554af06c39f47b05aadf7efb98572c0308d06e13`. Manifest verification passed before and after v2.1 execution.
- A fresh test-author subagent was given only the sanitized independent package (SHA-256 `25e573ca8dc101ce336fbdc8671e65925ef3694b5b4db8f6e066dbac32f2a11e`), but could not read/write it and produced no tests. The coordinator authored v2.0 and v2.1 after repository access. Infrastructure isolation was waived. No claim of blinded or independently authored tests is made.
- The coordinator authored v2.1 corrections after reviewing v2.0 execution. The frozen v2.0 archive, full initial failures and mutation results remain preserved. V2.1 is versioned separately and does not edit or weaken v1/v2.0 expectations.

## Test results

| Suite/run | Result | Record |
|---|---:|---|
| v1 final regression | **PASS 26/26** | `v1_phase2_final_test_report.txt`, `v1_phase2_final_junit.xml` |
| v2.0 initial, before production seams | **6 passed, 17 failed** | `v2_initial_test_report.txt`, `v2_initial_junit.xml` |
| v2.0 after seams, before local-key fix | **16 passed, 7 failed** | `v2_after_seams_test_report.txt`, `v2_after_seams_junit.xml` |
| v2.0 final rerun | **18 passed, 5 failed** | `v2_final_test_report.txt`, `v2_final_junit.xml` |
| v2.1 initial frozen execution | **PASS 25/25** | `v2_1_initial_test_report.txt`, `v2_1_initial_junit.xml` |
| v2.1 final rerun | **PASS 25/25** | `v2_1_final_test_report.txt`, `v2_1_final_junit.xml` |
| v2.1 targeted mutations | **KILLED 4/4** | `mutation_probe_v2.py`, `v2_1_mutation_results.json` |

The v2.0 first run's 17 errors were missing test-facade APIs required by the frozen ABI, rather than assertions showing 17 mathematical failures. Missing APIs were `condition_tokens`, `cross_attention`, `make_tiny_stack`, `training_mask`, `cfg_predict`, `mar_edit`, `sample_deployment_conditions`, `physics_proxy`, `ema_update`, `posterior_fit_terms`, `joint_terms`, `checkpoint_load`, `collate_clips`, `feature_statistics`, `paired_metrics`, and `evaluator_basic` (some failures called the same missing API). Production-backed seams were added and that full error log was retained.

### V2.0 post-seam initial failures: expectation, actual value, contract, disposition

1. **Zero-output attention residual:** test expected `[[[0,0,0,0]]]`; production returned the unchanged query `[[[1,0,0,0]]]`. Contract ATTN: the attention output projection is inside a residual addition. With a zero projection, `query + 0 == query`; the test expectation was wrong and v2.1 corrected its fixture.
2. **Aligned-local hard reorder:** expected key permutation `[1,1,3,3,0,0,2,2]`; actual contact keys stayed `[0,1,2,3,4,5,6,7]`. Contract ATTN/MAR: each reordered query's aligned pair of contact keys and padding must follow the same token permutation. This was a confirmed production bug, fixed in `aea5b64`.
3. **CFG at sampler boundary:** test expected already extrapolated value `9` for conditional 3, unconditional 1, CFG 4; production passed the concatenated raw predictions `[3;1]` and CFG scale 4 to the native diffusion sampler. Contract MAR: this sampler owns extrapolation. The test's assumed boundary was wrong; v2.1 checks raw branch predictions and CFG argument.
4. **Editing fake output width:** fake sampler returned hidden width 8, while edit scatters latent channels of width 2; assignment failed with size mismatch `[2,8]` vs `[2,2]`. Contract MAR: sampler output is latent width. Corrected fake fixture in v2.1.
5. **Physics proxy invalid geometry:** all-zero foot geometry makes the flat ankle-to-toe target undefined; production rejected the nonfinite flat-pitch target. Contract B/geometry: valid inputs need nondegenerate foot geometry. V2.1 uses finite, nondegenerate synthetic geometry. The canonical bilateral layout also exposed that the B proxy needed to flatten `[B,2,6]` to `[B,12]` only at the conditioning boundary; that confirmed production integration bug was fixed in `9286c7a`.
6. **EMA facade recursion:** adapter's `named_parameters()` called `Module.parameters()`, which re-entered the override until `RecursionError`. This was a test seam defect, corrected in the separate behavior-preserving refactor `adb9a43`; the EMA production helper was not changed.
7. **Batch independence fixture:** two calls used different randomly initialized conditioners, so row 0 differed even though only row 1's input was changed. Contract PAD/INTEGRATION: module parameters must be held identical. V2.1 supplies shared explicit weights.

V2.1 adds outer-generation and continuous diffusion-VLB coverage with fixed priorities/timesteps/noise. It passed 25/25 before and after committing the seams and geometry correction. The remaining five v2.0 failures on final rerun are its intentionally preserved, superseded fixture failures: attention residual, CFG boundary, edit fake width, zero geometry, and random-weight batch comparison. They are not silently removed from the v2.0 record.

## Confirmed production correction and commits

- `aea5b64` — `fix: keep local contact keys aligned after pseudo-reordering`: the aligned-local attention key/value tensor and key padding now follow the query token permutation, repeating each token index for both sides.
- `9286c7a` — `fix: flatten bilateral geometry for contact conditioning`: the generated-motion physical proxy accepts canonical bilateral geometry and converts it to the conditioning module's `[B,12]` interface shape; physical measurement likelihood still receives the canonical geometry.
- `5b53727`, `cff5ab1`, `adb9a43` — behavior-preserving exposure of production-backed test seams and deterministic randomness controls, kept in separate refactor commits from the fixes.

No architecture, checkpoint parameter shapes, objective terms or physical weighting changed. Defaults retain their prior random sampling behavior; added explicit timestep/noise inputs are test controls. The geometry conversion only resolves the documented conditioning input layout.

## Mutation results

Four in-memory mutations were killed by frozen v2.1 assertions: collapsing all contact transitions to free; leaving aligned-local keys in original order; forcing generation temperature to 1; and omitting bilateral geometry flattening at the conditioning boundary. These probes monkeypatch functions in-process and restore them; production files are not mutated. The aligned-key mutation is rejected when its trace has no tensor permutation (pytest raises TypeError while comparing expected/actual); it is still detected, though a future test refinement could make this failure more direct.

## ABI resolution and remaining gaps

`ABI_RESOLUTION_v2.1.md`, `frozen_suite_v2_1/PHASE2_SPECIFICATION_v2.1.md`, and `frozen_suite_v2_1/TEST_ABI_v2.1.md` resolve conditioning alignment, sampler-owned CFG, empty edits, explicit diffusion randomness, geometry-detach boundary, and decoder-test seams against the manuscript, original MARDM/PIDM and approved current objective. Known unresolved items remain as recorded in `abi_resolution_v2.md`: nonfinite padded values and singular valid geometry; the frozen AE's mixed-length receptive-field behavior without a local artifact; underspecified drift/jitter/cancellation filters and desirability thresholds; unknown historical checkpoint delta schemas; and the first-velocity convention conflict between manuscript text and frozen v1 ABI.

V2 coverage is partial. No historical checkpoint schema loading, real AE integration, real dataset preprocessing/evaluation panel, GPU path, or training policy was exercised. Do not interpret passing synthetic contract coverage as comprehensive verification or physical desirability evidence.
