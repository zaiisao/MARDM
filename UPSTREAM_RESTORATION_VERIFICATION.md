# Restoration verification

Applied the supplied patch to 8bd94808abca8f51a4dd8ee3bf0ee9566f65866f on the isolated research/upstream-aligned-restoration branch. Git accepted the patch with four trailing-whitespace warnings in restored README text. The supplied bytes were retained.

In the existing MARDM environment:

- `python -m pytest -q -p no:cacheprovider tests/test_upstream_aligned_objective.py` passed all 4 tests, with 16 dependency deprecation warnings.
- `load_upstream_aligned_profile(coefficient=1.0, device="cuda:2")` loaded the pinned profile successfully on an NVIDIA RTX A6000 and selected `native_prediction_regularized`. The coefficient was a disposable load argument only. No optimizer or training was run.

The supplied audit describes its original environment's runtime limitations. The checks above establish runtime coverage for the included contracts and profile load on this server. They do not establish motion quality or validate a physical coefficient.
