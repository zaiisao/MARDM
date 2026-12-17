# PhysMARD independent verification — isolation handoff

## Status

The campaign is **blocked before test authoring** because a genuinely isolated
test-author model session is not available from this execution environment. No
blind specification contents were read, no independent tests were authored or
run, and no production code was changed.

The `research/verified-physmard` branch starts at the requested pinned commit
`87cb072c21dae218b07043b26b4425017657c4e7` from
`research/contact-likelihood-recovery`.

## Isolation assessment

The coordinator package requires a fresh offline container/VM or separate
account/filesystem containing only the blind-author bundle. It explicitly
rejects a new chat or agent in this shared workspace. The available
collaboration agents share this host filesystem, so they cannot serve as role T.

The Docker daemon is present (`docker info` reported server version 27.1.2 when
run with host escalation), but this Codex turn cannot transfer a separate model
session into that isolated container. The shell `codex exec` executable does
not provide a model session by itself; connecting it would require an external
model service, credentials or networking, all prohibited by the required
clean-room setup. Therefore Docker availability alone does not establish
blinded authorship.

The blind-author ZIP was not extracted. Its SHA-256 is recorded below only to
identify the supplied input; its contents and `TEST_AUTHOR.md` remain unseen by
the coordinator session. The coordinator ZIP's `INPUT_MANIFEST.sha256` was
validated successfully.

## Provenance

| Input | SHA-256 | Handling |
|---|---|---|
| Pinned recovery head | `87cb072c21dae218b07043b26b4425017657c4e7` | Verified as both `HEAD` and `research/contact-likelihood-recovery` before branch creation |
| Coordinator ZIP | `d0bbe6d0bdc4bce2e60ca70e199f2b0e9da6cce2a918fa96545a89a21bf2b3a0` | Extracted to `/tmp`; internal hash manifest passed |
| Blind-author ZIP | `38be75fdb1f1a9d1b5b1468a7bbc995d27a5c6d21fd64f082eb5d89868f7cc46` | Hash only; not extracted or inspected |

## Gate state

| Gate | Status | Evidence |
|---|---|---|
| G0 provenance and isolation | **BLOCKED** | Pinned source is verified; isolated author session is not available |
| G1 frozen independent oracles and tests | **BLOCKED** | Role T has not authored or frozen a suite |
| G2 baseline first-run | **NOT STARTED** | No frozen suite exists to run against baseline |
| G3 facade/refactor parity | **NOT STARTED** | No implementation work was started |
| G4 final suite and mutations | **NOT STARTED** | No suite or implementation freeze exists |
| G5 verification report | **BLOCKED** | No independent verification evidence exists |

There are no test pass/fail counts, first-run failures, mutation results,
parity results or defect adjudications to report. No result is represented as
blinded or independently verified.

## Role handoff

1. **Role T — required next action:** a human must launch a fresh authoring
   session in a disposable offline VM/container or separate account/filesystem.
   Provide that session only `physmard_blind_author.zip`; do not mount either
   repository, historical experiment files, coordinator materials, previous
   conversations, credentials, connectors or shared project directories. The
   author must send the frozen suite directly to a verifier-only store, along
   with an input/access attestation, suite hash and manifest. The coordinator
   should receive only the attestation and hashes; role I must not receive or
   access the suite.
2. **Role S — specification review:** after isolation is arranged, review the
   coordinator's source-aware ambiguity ledger against the pinned source and
   manuscript. Freeze a versioned sanitized specification and ABI for T. Keep
   source-audit notes and implementation findings out of T's environment.
3. **Role I — implementation:** do not begin the facade or mechanical refactor
   until S freezes the public ABI and T seals the independent suite. Work only
   on `research/verified-physmard`; commit behavior-preserving extractions
   separately from confirmed N-contract fixes.
4. **Role V — verification:** receive the suite in a workspace inaccessible to
   role I. After both freezes, run the unchanged suite against the pinned
   baseline first, preserve all first-run artifacts, then verify the frozen
   implementation and curated mutants. Give role I only contract-ID failure
   summaries, not hidden test source, oracles, fixtures or expected values.
   Classify normative failures separately from physical-desirability/Q
   findings.

When an isolated Role T session, verifier-only suite store and an isolation
attestation are supplied, the campaign can resume from G0/G1 without modifying
the recovery branch. Those controls must remain separate through the I/V
handoff; this shared-workspace session cannot enforce them itself.
