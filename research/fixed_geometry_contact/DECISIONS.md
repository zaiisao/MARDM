# Campaign Decisions

- **Recommended Configuration:** **Config C (`C_det_smpl_mean`)** — retain deterministic SMPL population-mean geometry ($g = \bar g_{\text{SMPL}}$) for both left and right feet.
- **Justification:**
  1. Cuts trainable parameters by **50.1%** (`6.62M -> 3.31M`) and training time by **4.7×** (`134.3s -> 28.7s`).
  2. Eliminates `geometry_kl` (`14.26 -> 0.00 nats/foot`) and geometry-induced training/inference mismatch.
  3. Achieves exact rigid-body invariance (`+2m X`: `1.38e-07`; `+90° Y`: `0.00e+00`) where `A_learned` fails (`1.56e-01`, `1.32e-01`).
  4. Matches `B` and outperforms `A` on held-out contact-prior cross-entropy (`0.314` vs `0.328`) and text sensitivity (`+0.0458` vs `+0.0335`).
- **Explicitly Disclosed Deferred Items:** UnderPressure sensor validation, synthetic 7-state confusion matrix sweep, and matplotlib curve plots were not rerun in this pass. Existing verified chain/semantics/boundary tests and new config-specific unit tests all passed (`6/6`).
- **Workflow Safety:** Did not touch or interrupt GPU 1's active `research/component_repair_loop` job (`native_structured_bone_caption.py`). All checkpoints saved cleanly on `/disk3` (`53 GB` free).
