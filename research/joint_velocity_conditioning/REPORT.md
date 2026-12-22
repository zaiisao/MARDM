# Joint velocity conditioning

**Conditioning verdict: FAIL.** Joint adaptation produced a detectable, small directional response, but did not establish meaningful control of relative foot motion or improved native contact compliance. No physics training was performed.

## Method

Starting at f484225, the same pre-adaptation generator was used with a zero-initialized ordered eight-dimensional velocity projection. Only the diffusion MLP and velocity projection were trainable. The AE, MAR, contact projection and upstream models remained frozen. One AdamW state ran for 1,000 reconstruction-NLL updates, with learning rates 2e-5 and 2e-4, betas (0.9, 0.99), zero weight decay and gradient clipping at 1. The original batch schedule offset was 2,000 and the step seed was 53000 + step. CUDA device 2 was used. The configuration and per-update log are in [results](results/).

The fixed 12-source panel was evaluated with matched masks and noise at diffusion indices 0, 12, 25, 37 and 49. The indices refer to the implementation's training diffusion schedule. Correct, zero, half, 1.5×, shifted and duration-matched other-source velocity were compared. The NLL is the production estimator evaluated at a fixed timestep, not a separately normalized conditional likelihood. Generation used matched seeds and the existing sampler and contact plans. Native outputs were measured before root enforcement. Source-level paired percentile bootstrap intervals use 10,000 resamples. Some metrics have fewer eligible sources.

## Teacher forcing

At the highest noise index, incorrect minus correct relative-support velocity error was 0.041 cm/s for zero velocity (95% CI −0.002 to 0.101), 0.038 for shifted (−0.020 to 0.128), and 0.055 for other-source velocity (0.008 to 0.111). Half-speed was 0.022 (0.001 to 0.050), and 1.5× was −0.019 (−0.052 to 0.003). Thus the small benefits are inconsistent across counterfactuals. Zero-versus-correct directional projection was 0.00136 (0.00074 to 0.00202). Full timestep and milestone estimates are in [summary.json](results/summary.json); per-source observations are in the compressed teacher files.

## Native generation

Mean across eligible sources, correct supplied velocity:

| Metric | Initial | Projection only | Joint 1000 |
|---|---:|---:|---:|
| Relative velocity error (cm/s) | 48.263 | 48.305 | 45.541 |
| Root velocity error (cm/s) | 46.953 | 46.746 | 45.202 |
| Root speed (m/s) | 0.258 | 0.262 | 0.230 |
| Root travel (m) | 1.831 | 1.862 | 1.617 |
| Swing speed (m/s) | 0.923 | 0.957 | 0.946 |
| Body speed (m/s) | 0.482 | 0.485 | 0.394 |
| Sticking speed (cm/s) | 19.612 | 19.730 | 18.574 |
| Contact event F1 | 0.176 | 0.186 | 0.132 |
| Penetration (cm) | 0.370 | 0.371 | 0.580 |
| Text cosine | 0.426 | 0.420 | 0.526 |

Joint minus projection-only relative error was −2.764 cm/s (−9.797 to 4.729). This comparison includes MLP adaptation and does not isolate velocity conditioning. Within the joint model, zero minus correct error was 0.013 cm/s (−0.266 to 0.204), and shifted minus correct was 0.297 (0.090 to 0.611). The zero-versus-correct relative directional projection was 0.0081 (0.0043 to 0.0116), versus 0.0055 (−0.0083 to 0.0185) for projection-only. A unit projection would indicate a response equal to the supplied change along the expected compensatory direction. The observed response is small.

Relative to projection-only, body speed decreased 0.091 m/s (−0.176 to −0.011), penetration increased 0.209 cm (0.120 to 0.296), and sticking speed changed −1.156 cm/s (−6.698 to 5.068). Contact F1 differences use 10 eligible sources and were −0.073 (−0.222 to 0.078). Other estimates generally use 12 sources, with swing speed using 10. Contact timing and side interventions still elicited responses, but the side-swapped score was low (0.017, 0 to 0.043). These results do not establish improved contact execution.

The previous generation gate remains **failed** in [summary.json](results/summary.json), under `previous_gate`. The enforced-root view integrates the supplied trajectory after generation; its near-zero root error is guaranteed by construction. Its sticking speed was 35.75 cm/s for the joint model versus 36.72 for projection-only. Independently generated motion can differ in phase from recorded motion, limiting interpretation of reference-relative errors. The small panel and single run also limit generalization.

## Reproduction and artifacts

Run from the repository root in the MARDM environment with GPU access:

```bash
PYTHONPATH=. python -u -m research.joint_velocity_conditioning.run --device cuda:2 --out /path/to/new/run
PYTHONPATH=. python -m research.joint_velocity_conditioning.summarize --run /path/to/new/run
```

The [checkpoint manifest](results/checkpoint_manifest.json) records the server checkpoint and SHA-256. The rolling checkpoint contains the final trainable tensors and optimizer state. Intermediate teacher results are retained at all requested milestones. The original and projection-only checkpoints were evaluated without retraining. Representative matched plots for the first three fixed panel sources are in [figures](figures/); the corresponding server run contains `visual_examples.npz`. No velocity prior or physics training was launched.
