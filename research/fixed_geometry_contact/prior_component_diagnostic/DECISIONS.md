# Prior Component Diagnostic Decisions

- **Primary Prior Bottleneck:** Time-dependent transition matrices $M_{\eta,t}$ account for **`96.4%`** of sequence-level KL, **`93.2%`** of framewise node marginal error (`LL=0.559 → LO=0.038`), and essentially all switching-frequency calibration error (`LL=75.4% → LO=87.8%`).
- **Secondary Bottleneck (Persistence):** Initial-state errors are **not** rapidly forgotten (`half-life = 1.15–1.40 s` / `23–28` frames), so improving $\pi_\eta$ still yields a real `-0.0984` `[-0.1238, -0.0720]` reduction in framewise node TV.
- **Supervision Limitation Exposed:** On real UnderPressure binary loading (64 motions disjoint from the 512 training IDs), **exact posterior reproduction (`OO`) performs worse than the learned prior (`LL`)** (`F1: 0.9428 vs. 0.9888`, `Brier: 0.1007 vs. 0.0380`) identically across A, B, and C. Therefore, further distilling the prior toward the current kinematic posterior without auditing posterior binary-loading thresholds risks degrading real contact fidelity.
- **No Speculative Repairs Taken:** Per scope constraints, no model was trained or modified.
