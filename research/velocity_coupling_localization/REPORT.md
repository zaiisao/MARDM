# Minimal velocity coupling diagnostic

## Result

At reconstruction-100, unconstrained latent descent already slightly reduces mean root, relative-support and body speed. Sticking-only parameter descent reduces swing and body speed on all eight sources. Combined-objective parameter descent and fresh AdamW have different signs across movement measures. These local results do not identify AdamW as the sole source of the sustained generation collapse. They also do not establish that the small local changes are themselves undesirable or explain the size of the rollout effect.

## Matched comparison

The table gives signed changes in m/s at a 1% reduction of the batch sticking loss. All eight sources contribute to each column. Values are means of per-source changes, rounded. The same starting prediction, plans, masking, timesteps and noise were used throughout.

| Direction | Stick speed | Root | Relative support | Counterbalanced | Swing | Body |
|---|---:|---:|---:|---:|---:|---:|
| Latent, stick only | -0.000382 | -0.000034 | -0.000051 | -0.000033 | +0.000056 | -0.000042 |
| Parameters, stick only | -0.000221 | -0.000358 | -0.000053 | -0.000383 | -0.001050 | -0.000603 |
| Parameters, combined | -0.000268 | -0.000201 | +0.000075 | -0.000081 | +0.002087 | +0.000283 |
| AdamW, combined | -0.000258 | -0.000239 | -0.000008 | -0.000205 | +0.000358 | -0.000153 |

The optimized scalar is the production normalized squared sticking-velocity regularizer, not mean speed. Consequently equal loss reductions need not give equal changes in mean speed. Baseline mean speeds were root 0.3347, relative support 0.3365, swing 1.8275 and body 0.7078 m/s. Recorded references were 0.1786, 0.0430, 0.2980 and 0.1906 m/s respectively. Root speed exceeded the recorded reference on 6/8 sources, relative support and body on 8/8. Thus small decreases cannot alone be labeled harmful suppression. Sticking-only parameter descent lowered swing on 8/8 and body on 8/8. Combined parameter descent increased body on 7/8; AdamW lowered it on 7/8. These are descriptive counts from a selected panel.

Root and horizontal relative-support speeds are measured on sticking transitions. Relative support is world support velocity minus root velocity. Counterbalanced is the norm of root minus relative support as requested. The physical world-speed sum is recorded separately in results.json. Swing uses transitions airborne at both endpoints and body uses all valid frames.

The unscaled fresh AdamW update reduced loss from 5.702 to 3.082, changed root speed from 0.3347 to 0.3177, swing from 1.8275 to 1.8516 and body from 0.7078 to 0.6972 m/s. This finite step is distinct from the matched local comparison. AdamW used the canonical combined objective, coefficient 0.00012855339414233533, LR 2e-5, betas (0.9, 0.99), zero decay and clipping at 1. The gradient norm before clipping was 0.0390. This reproduces the fresh first-step procedure on the eight-source batch, not the historical training batch or its random stream.

## Checks and limits

Eight caption-selected sources include walking, running and dancing. The checkpoint is the raw reconstruction-100 state. The corrected adapter supplied fixed posterior paths; the train-mode forward was replayed with the same seed. Parameters were restored after each disposable perturbation. The latent operation acts directly on the predicted tensor, including visible positions, whereas parameter perturbations retain the model's visible-context contract. This difference limits attribution to parameterization alone.

Central finite differences at two scales checked the sticking derivative. Analytic versus the second finite difference were -39.06 versus -39.07 for latent, -15941 versus -16154 for sticking parameters, -1.580 versus -1.576 for combined parameters, and -4.777 versus -4.687 for AdamW. These derivatives use different direction units and are not comparable as effect sizes. Smaller scales were sensitive to float32 parameter rounding. Both 0.5% and 2% matches, individual source metrics, and central movement derivatives are in [results.json](results.json).

The comparison is teacher-context, one prediction and one batch. It does not reproduce iterative native generation or establish a causal decomposition of the historical training collapse. No training, architecture changes or distribution fitting occurred.

## Reproduction

From the repository root, run the following in the MARDM environment on an available GPU.

```sh
PYTHONPATH="$PWD" OMP_NUM_THREADS=2 /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u -m research.velocity_coupling_localization.run --device cuda:2
```

The checkpoint path and SHA-256, source IDs, captions, lengths, seed and full per-source measurements are recorded in results.json.
