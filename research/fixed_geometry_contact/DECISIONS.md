# Campaign Decisions

- **Recommended Configuration:** **Config C (`C_det_smpl_mean`)** — retain deterministic SMPL population-mean geometry (`g = smpl_mean`) for both left and right feet.
- **Justification:**
  1. Cuts trainable parameters by **50.1%** (`6.62M → 3.31M`) and Stage I training time by **4.7×** (`134.3s → 28.7s`).
  2. Eliminates `geometry_kl` (`14.26 → 0.00 nats/foot`) and geometry train–inference distribution mismatch. (Does *not* eliminate anatomical approximation error, which is empirically `3.2 mm` pos / `1.4 mm` height / `0.02 cm/s` vel across 500 SMPL draws.)
  3. Achieves exact CRN rigid-body invariance (`+2m X`: `1.741e-06`; `+90° Y`: `0.000e+00`) where `A_learned` fails (`5.829e-02`, `5.152e-02`).
  4. Matches `A` and `B` on real UnderPressure binary foot loading (`F1 = 0.938` vs `0.940` / `0.940`; historical benchmark exposure disclosed).
  5. Achieves the lowest Stage II contact-prior CE (`0.3264`) and strong post-distillation deranged-text advantage (`+0.1297` vs `A`'s `+0.0759`).
- **Known Tradeoffs & Open Issues:**
  1. `A_learned` scores higher on synthetic 7-state Macro-F1 (`0.498 ± 0.152` vs `0.365 ± 0.059`, with high seed variance), mainly by absorbing `+2 cm` vertical offset shifts.
  2. Switching-frequency 90% predictive interval coverage remains under-calibrated (`56–65%` vs nominal `90%`) across all three configs even after Stage II exact-marginal distillation.
- **Workflow Safety:** No MARDM/diffusion training performed, no UnderPressure supervision used, Stage I checkpoints untouched on `/disk3`.
