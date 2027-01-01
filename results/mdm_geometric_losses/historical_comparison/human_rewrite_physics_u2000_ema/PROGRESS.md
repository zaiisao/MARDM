# Human-rewrite physics checkpoint evaluation (running)

Checkpoint SHA-256 `e840c62017b2020bf8b07ba62d844cbbde80178fb02f87cf76f98426c8927fa8`, global update 2,000, EMA. It is a distinct mature-human-rewrite trajectory from the historical-optimizer B_physics model; both trace to z0u_A update 12,000 plus 2,000 updates (~14,000 cumulative). Evaluation uses the shared full HumanML3D test panel and prior-conditioned native DDPM protocol (MAR18, CFG4.5, temperature1, deployment prior, seed3407).

The first launch used the wrong 263-feature normalizer and failed before any inference; no output tensors were written. The log is preserved as `run/startup_wrong_normalizer.log`. The corrected launch uses the checkpoint’s verified 67-feature normalizer at `/home/sogang/jaehoon/MARDM/datasets/HumanML3D`, and the test loader applies its existing 67-feature crop. Evaluation is running on GPUs1–3; GPU0 training remains untouched. Physical scoring will run on CPU from saved motion chunks.
