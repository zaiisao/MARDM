# Oracle root-velocity diagnostic

## Finding

Replacing predicted horizontal root velocity in the sticking residual removes its direct dependence on root translation at fixed root-relative support motion. It does not remove coupling through shared generator parameters. On the archived batch the scratch oracle update changed actual sticking energy by −14.42%, root energy by −0.01%, and swing energy by −0.10%. The original joint update changed these by −18.94%, −1.22%, and −0.90%. Across eight fixed batches the oracle update reduced actual sticking energy in all eight, with less average movement reduction, but its own residual increased in four. This is a local, frozen-batch result, not evidence of sustained training or native-generation improvement.

## Method

The pinned base is 9851c3dd91b0889a0e97d0857dd735907ab2482b. The probe uses the existing derived-NLL initialization, four native token replicas, archived batch 2964 and the next seven fixed scheduled batches. The first batch's reconstruction, sticking and total physical losses match the archived log within the existing numerical tolerance. The selected denoiser outputs are checked for exact identity with the prediction tensor and the reconstructed independent sticking term against production. The destination support point and transition mask follow production. Horizontal root velocity is the world root difference at 20 Hz; relative support velocity is the selected support difference minus root velocity. The oracle substitutes recorded root velocity in the residual only. The original independent Gaussian quadratic and its sequence/replica reductions are retained, with parameter-independent constants omitted as in the derived objective. All other objective terms are unchanged.

Forward root substitution translates every predicted joint by the recorded-minus-predicted root translation per frame. It preserves predicted relative pose and orientation. AE uses the historical encoding path and length-aware decoding. Forward summaries below average source/crop-level values over 128 examples (126 motion IDs), then replicas. They are not independent population estimates. Energy is mean squared speed in m²/s², with horizontal components except 3D body motion. Sticking and relative error use fixed sticking transitions, swing uses airborne-to-airborne transitions, and root error uses valid transitions. An empty mask contributes zero. Episode peak is maximum displacement from the episode start, return excursion is peak minus endpoint displacement, and jitter is RMS deviation from a five-frame edge-padded moving average. Episode summaries average within each example and then across examples/replicas with episodes.

| Forward | Actual sticking energy | Oracle energy | Root energy | Root error | Relative error | Mean peak / return / jitter (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | .000933 | .000933 | .144385 | 0 | 0 | 1.08 / .32 / .07 |
| AE | .005353 | .005546 | .144298 | .000199 | .004671 | 2.48 / .31 / .16 |
| Prediction | .015641 | .021411 | .136530 | .009470 | .020650 | 4.95 / .69 / .28 |
| Root substituted | .021411 | .021411 | .144385 | 0 | .020650 | 4.47 / .91 / .31 |

Replacing the root alone worsens actual sticking on this panel. Predicted root and relative motion can cancel errors. The oracle can therefore conflict with actual world-space sticking even when the root reference is correct.

## Local gradient and scratch update

Negative Euclidean gradients are computed separately at decoded features, selected latent outputs and trainable parameters. JSON records signed directional derivatives, norms, cosines and derivatives per unit decrease of actual or own residual energy when that decrease is positive. Ratios are scale-free within a stage, not directly comparable step sizes across stages. Negative movement derivatives indicate suppression. At the decoded-feature stage the oracle root-energy derivative is numerically zero. At the parameter stage its mean root-energy derivative per unit oracle-energy decrease is −.067 (range −.189 to +.008), versus −1.717 (−5.218 to −.053) per unit actual-energy decrease for the original. These use different denominators. Mean original/oracle gradient cosine across the eight batches is .846 at decoded features, .618 at latents and .478 at parameters. Thus direct root dependence is removed, while parameter coupling remains. The JSON also records suppression relative to actual correction where actual descent is locally positive.

Scratch AdamW uses fresh moments, lr 2e−5, betas (.9,.99), zero weight decay and norm clipping at 1. Parameters are restored after each replay. The original and oracle updates include the same derived reconstruction and other physical terms. These are single disposable updates, not a training continuation. Percentages below are arithmetic means of per-batch signed changes, with ranges in parentheses.

| Scratch objective | Actual stick | Oracle stick | Root | Swing | Body |
|---|---:|---:|---:|---:|---:|
| Reconstruction only | −1.33 (−3.30, −.13) | −2.56 (−6.42, −.08) | −.05 (−.66, +1.14) | +.01 (−.36, +.94) | −.18 (−.41, +.55) |
| Original joint | −15.96 (−18.94, −10.80) | −11.49 (−13.78, −7.73) | −2.56 (−5.62, −1.22) | −1.37 (−2.35, −.66) | −2.09 (−3.64, −1.19) |
| Oracle joint | −11.16 (−15.32, −6.67) | +17.55 (−15.69, +99.64) | −.47 (−1.49, +.67) | −.27 (−.65, +.66) | −.81 (−1.62, +.28) |

The oracle update improves actual sticking on all eight but worsens its own energy on four. A combined AdamW step need not descend the isolated oracle term. The two existing step-25 controls are evaluated on the archived first batch with matched RNG and no new persistent updates. Their energy and gradient results are in the JSON. No claim is made about free-running generation, longer training, or an exact causal fraction of suppression.

## Reproduction

From the pinned worktree in the MARDM environment:

```sh
PYTHONPATH="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python -u \
  -m research.oracle_root_velocity.probe --device cuda:2 \
  --out research/oracle_root_velocity/results.json
```

The probe reuses the pinned profile, cached training batches, and checkpoint manifests in research/derived_nll_verification. It verifies control checkpoint hashes on load. No checkpoint is written. Results contain per-example forward measurements, per-batch directional results and scratch changes. The archived control comparisons and eight batches share training-source data and are diagnostic rather than held-out validation.
