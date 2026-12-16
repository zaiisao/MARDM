# Corrected contact-likelihood recovery

This campaign refits the fixed-floor P3 posterior, repeats the historical P0
contact-conditioning recovery, then repeats J3 with the existing
`A + B - C + D` objective. Checkpoints and generated motion arrays belong in
the external experiment directory and are recorded by path and SHA-256 in the
campaign manifests.

## Source correction

The shared classifier in `models/foot_contact/semantics.py` assigns sticking
to self transitions of states 1, 3, and 5; sliding to other transitions
within the same non-airborne region; and free motion to all remaining pairs.
Both the recorded-motion likelihood and generated-motion physical likelihood
use it. The recovered code in the sibling `zaiisao/MARDM` repository had the
same recorded-likelihood bug; its generated-motion implementation already
classified sticking states correctly.

The direct generated-motion measurement path detaches geometry at the
measurement boundary. Geometry-conditioned generation and the gradients from
the recorded-motion likelihood and geometry KL remain connected. Physical
tolerances remain detached in the generated-motion likelihood.

The user-designated PDF Section 15.1 could not be reconciled with the local
manuscript copies: their Section 15.1 is titled “Stage-specific checkpoint
contents” and does not specify a geometry stop-gradient. The explicitly
requested boundary behavior is implemented; this source discrepancy is
recorded for review.

## Training scripts

* `scripts/fit_corrected_p3.py` starts from anatomical geometry, reuses the
  historical 512/128 clip IDs, fits for 20 weakly supervised epochs, then runs
  the 64-update label-free P3 adaptation with the text geometry population
  frozen. It writes a P3 checkpoint and hash-bound configuration.
* `scripts/train_contact_arms.py` is the historical P0 intervention runner,
  adjusted to use this repository's native MARDM training path and current
  model constructor. Run the historical 3,000 + 1,000 + 1,000 continuation
  stages with the same seed, optimizer and RNG-resumable checkpoints.
* J3 uses the repository's `train_physmard.py` with the corrected P0/P3
  checkpoints and the historical full-geometry-gradient settings.

## Minimal correctness checks

`tests/test_contact_transition_semantics.py` compares scalar and vectorized
classification for all 49 state pairs. The measurement-boundary test verifies
that generated-motion residuals retain joint gradients and do not directly
differentiate through geometry. These tests are not physical-contact label
validation.
