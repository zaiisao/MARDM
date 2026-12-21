# Reproduction

Use the MARDM environment, the pinned repository and server artifacts listed in manifest.json. Set PYTHONDONTWRITEBYTECODE=1 and PYTHONPATH to the repository root. The scripts are read-only with respect to model weights. GPU indices 0 and 2 were used on the original host.

The corrected objective is selected explicitly by load_canonical_profile or configure_canonical_objective in physmard_direct_profile.py. Use CanonicalAdapter for corrected targets and plans. The original profile and historical adapter remain selectable.

Run the modules under research.canonical_objective_correction in this order on a fresh copy of the output directory.

1. calibrate with device cuda:2 and an output path for the initial calibration.
2. Repeat calibrate with the measured coefficient for hypothetical clipped AdamW directions. Update the config coefficient and calibration SHA if reproducing on different hardware.
3. calibration_manifest, integration, length_audit, compatibility.
4. landscapes with device cuda:0, directions with device cuda:2, adam_probe, latent_probe, world_trace.
5. summarize, plot, plot_directions, source_atlas with an explicit server output path.
6. provenance with verify-checkpoints to verify the pinned binaries.

Landscape and directional scripts resume from existing per-source files. Use a fresh output directory when changing experimental inputs. Reweight only applies a new scalar coefficient to fixed-input probes.

The focused and historical pytest command is recorded in test_results.json. The independent v2.1 suite requires its directory on PYTHONPATH. The superseded v2 suite has the same five failures on the untouched base.
