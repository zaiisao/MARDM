# Direct consolidation evidence

Use the MARDM environment and run from the repository root. The following
commands perform inference or tests only.

```bash
PYTHONPATH="$PWD" python -u verification/direct_consolidation/checkpoint_parity.py --device cuda:0
PYTHONPATH="$PWD" python -u verification/direct_consolidation/physical_audit.py
PYTHONPATH="$PWD" python -u verification/direct_consolidation/checkpoint_gradients.py
python verification/direct_consolidation/summarize.py
python verification/direct_consolidation/plot_residuals.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_direct_physics_ready.py
python verification/direct_consolidation/run_mutations.py
python scripts/run_mutation_checks.py
```

The bundle builder writes to a new path and refuses to overwrite an existing
file. Full Git diffs and logs are on server storage with checksums in
`history_artifacts.json`. Historical metric functions are copied from the
pinned direct-only evaluation, with the source recorded in the module.
See [the consolidation report](../../CONSOLIDATION_REPORT.md) for scope,
limitations and the blocked full-suite rerun.
