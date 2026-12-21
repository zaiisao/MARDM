# Physics readiness audit

The direct-only profile preserves the tested conditioning and frozen Arm C contracts. Read-only calibration is restored. A physics continuation has not been trained or validated. The legacy trainer is deliberately blocked for this profile because its data loader and optimizer do not implement the calibrated historical continuation contract.

## Verified preservation

FIX_PRESERVATION_MATRIX.csv records provenance, activation and scoped evidence. FIX_PROVENANCE.csv retains the historical records. The existing 48-source native generation replay matched archived motions exactly, with maximum absolute and RMS error zero. That replay is historical evidence from the preceding consolidation, not a new generation campaign. The direct projection receives contact features in both physical and variational paths. The direct-only MAR path bypasses state conditioning. Frozen geometry, posterior and deployment prior remain separate.

Final host CUDA checks used physical GPU 2 (RTX A6000), visible as cuda:0. The complete applicable pytest suites passed 196 + 25 tests. Historical mutation probes killed 21 mutations and direct probes killed 10. Logs and final mutation output are in verification/direct_consolidation/. An initial sandbox run had five CUDA visibility failures; the identical host suite passed. The standalone optimizer-dependent verify_final_actual.py was not run. Historical tests and reference results were retained unchanged.

## Restored

The historical eight-batch median gradient-norm calibration was reproduced on the pinned initialization using the epoch-2 schedule. The resulting coefficient is 8.147538346047993e-8. Rows, parameter names, checkpoint hashes and method are in research/physics_ready_contract/calibration.json. A preliminary epoch-0 screen is retained separately and is not the selected coefficient. Calibration used no optimizer steps. Checkpoint hashes match before and after, and parameter versions did not change during calibration.

The selected parameter policy covers 171 active generator tensors, excluding CLIP and bypassed state-attention modules. configs/physics_ready_direct_training.json specifies the proposed continuation, including fixed scale and the disabled paired-difference auxiliary. The legacy unit-weight path is blocked. The contract reader rejects mismatched calibration, parameter lists and checkpoint identities.

## Inactive and incomplete

Penetration likelihood, PIDM/additive schedules, CAWD, demanding masks, full geometry gradients and paired-difference auxiliary are retained alternatives outside the selected configuration. Their existence does not establish a benefit. The legacy trainer is not a canonical execution entry point. A matching historical-schedule continuation runner with the specified optimizer, clipping, monitoring and stop rule remains an implementation prerequisite. No optimizer-dependent smoke test or training was performed.

## Scientific limitations

Gradient scale matching establishes neither physical learning nor movement preservation. Historical gradient matching did not prevent motion suppression. Reduced sticking speed or NLL can result from less movement; inferred contact reassignment can hide violations. Velocity gating did not resolve the underlying failure. CAWD removed a specific coupling without resolving suppression after training. Contact sensitivity and teacher-forced gains do not establish native generation compliance. Zero-shot pathway removal is confounded by training with both pathways. The separately trained direct-only candidate remained weaker than dual-pathway conditioning on several endpoints. These findings do not identify a unique cause.

## Remaining checks

No new training, optimizer-dependent verification, physical-quality confirmation or alternative architecture experiment was run. Before any future authorized continuation, implement and verify the canonical runner against the recorded schedule and reductions, then evaluate fixed-plan adherence jointly with root travel, swing, penetration, timing and text alignment. LO-04 and LO-07 remain open. Existing issue closure criteria remain unchanged.
