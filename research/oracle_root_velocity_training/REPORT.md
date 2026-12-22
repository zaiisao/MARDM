# Oracle root-velocity continuation

## Outcome

**The frozen local benefit did not establish sustained movement-preserving correction.** At raw step 25 the oracle arm retained more movement than original physics, but reduced movement relative to reconstruction-only training. It improved native sticking versus reconstruction and the independent-position control, while the empirical temporal control achieved lower sticking and excursions with less movement. There is no demonstrated advantage over both covariance variants.

One arm completed 25 updates on CUDA 2. The existing severe-suppression gate did not fire. No control was retrained. The raw moving-caption results are the primary comparison; EMA remains close to initialization.

## Matched native generation

Fixed 48-source panel, 32 moving-caption sources. Sticking and excursion have 30 moving sources, swing has 31. Values are source means at step 25.

| Metric | Reconstruction | Original physics | Independent position | Empirical temporal | Oracle |
|---|---:|---:|---:|---:|---:|
| Root speed, m/s | .481 | .317 | .430 | .334 | .418 |
| Root travel, m | 2.305 | 1.535 | 2.091 | 1.621 | 2.038 |
| Swing speed, m/s | 1.178 | .853 | 1.114 | .895 | 1.037 |
| Body speed, m/s | .788 | .557 | .727 | .597 | .665 |
| Sticking speed, cm/s | 41.127 | 25.955 | 36.679 | 28.752 | 33.858 |
| Peak excursion, cm | 20.035 | 11.848 | 17.594 | 13.095 | 16.941 |
| Jitter RMS, cm | 1.274 | .756 | 1.134 | .863 | .982 |
| Penetration, cm | .345 | .297 | .268 | .288 | .301 |
| Contact event F1 | .306 | .281 | .302 | .284 | .293 |
| Text cosine | .537 | .518 | .527 | .512 | .533 |

Paired oracle-minus-control differences with source-bootstrap 95% intervals:

| Control | Root speed, m/s | Swing, m/s | Body, m/s | Sticking, cm/s | Peak, cm |
|---|---:|---:|---:|---:|---:|
| Reconstruction | −.063 [−.092, −.036] | −.141 [−.203, −.087] | −.123 [−.163, −.086] | −7.269 [−10.399, −4.643] | −3.094 [−4.617, −1.815] |
| Original physics | +.101 [.069, .141] | +.184 [.098, .265] | +.108 [.077, .144] | +7.903 [4.688, 11.610] | +5.093 [2.671, 7.957] |
| Independent position | −.012 [−.028, .003] | −.077 [−.173, −.008] | −.062 [−.087, −.040] | −2.821 [−5.115, −.287] | −.653 [−2.090, 1.163] |
| Empirical temporal | +.084 [.056, .118] | +.142 [.064, .216] | +.068 [.042, .098] | +5.106 [2.074, 8.603] | +3.846 [1.590, 6.621] |

Against reconstruction, root, swing and body speeds fell approximately 13%, 12% and 16%. Lower sticking and excursion therefore coincide with substantial movement reduction. F1 difference was −.013 [−.046, .021], text cosine −.004 [−.044, .041], penetration −.044 [−.066, −.024] cm. Against independent position, penetration increased .033 [.017, .050] cm. Intervals do not establish equivalence when they cross zero.

Full-panel raw oracle versus reconstruction was .328 versus .375 m/s root, .957 versus 1.082 m/s swing, .542 versus .658 m/s body and 27.531 versus 34.510 cm/s sticking. The paired sticking difference was −6.979 [−9.293, −5.024] cm/s. Full-panel and moving results for all milestones, weights and controls are in the paired tables.

## Post-generation root substitution

The paired intervention translates each generated frame horizontally to the aligned recorded root position, retaining generated relative pose and orientation. It is a diagnostic with recorded motion available, not oracle-conditioned denoising. The independent generated action may be temporally different from its reference.

At raw step 25, moving-source sticking rose from 33.858 to 48.470 cm/s, a paired increase of 14.612 [9.048, 20.593] cm/s. Jitter rose from .982 to 1.427 cm, difference +.445 [.309, .590]. Peak excursion changed from 16.941 to 19.920 cm, difference +2.979 [−5.897, 8.933]. Root velocity error became zero by construction while relative velocity error stayed 65.013 cm/s. Substitution leaves height-based contact events and penetration unchanged. Native text cosine is reported; the substituted world trajectory has no separate text-encoder score.

The result is consistent with imperfect relative-foot coordination and cancellation between generated root and relative motion. It does not show that feeding oracle root velocity into the denoiser would have the same effect.

## Training and verification

The objective replaces only the independent sticking quadratic with the oracle-root quadratic from the frozen probe. Other derived-NLL terms, the direct contact pathway, frozen upstream models, fitted variance, masking and reductions remain unchanged. Initialization, batch schedule, seeds, AdamW, clipping and EMA match the derived-NLL controls. First-batch loss parity passed, as did exact native baseline-row parity. All 48 source/frame references matched the archived reference to maximum absolute error 4.77e−7 m.

Training logs record both sticking objectives and actual/oracle energies. First and last batches had actual energy .00922 and .01150 m²/s², and oracle energy .01045 and .01522 m²/s². These are different batches and are not a paired learning curve. Across 25 updates the mean reconstruction NLL and native MSE were −20610.24 and .00607. Fixed-panel teacher-forced raw reconstruction NLL changed from −11638.83 at initialization to −10091.02 at step 25, with MSE .00999 to .01001. Continuous-density NLL can be negative.

Moving raw sticking at steps 0, 1, 5, 10 and 25 was 41.038, 34.544, 40.871, 32.555 and 33.858 cm/s. Step-25 EMA was 41.010 cm/s, with root .432 m/s and swing 1.112 m/s. Its slow averaging largely preserves initialization. All raw checkpoints passed the existing .7 root/swing severe-suppression threshold against initialization. This gate does not certify motion preservation.

## Measurement and artifacts

Generation uses CFG 1, 18 MAR iterations, 50 DDPM steps, fixed plans and matched seeds. Correct, shifted, side-swapped and slide-swapped plans are saved. Contact metrics use prescribed states and fixed geometry. Episode peak is maximum horizontal distance from the first point, RMS is RMS distance from it, pairwise is maximum pairwise distance, endpoint is final distance, and temporary return is peak minus endpoint. Jitter is RMS deviation from a centered five-frame boxcar with edge replication. Metrics are averaged within source before paired bootstrap resampling, with 10,000 draws and seed 91019. Missing state-specific observations are excluded per metric. Intervals reflect source variation, not training-seed variation.

- `results/` contains per-source milestone rows, batch-level teacher-forced evaluations, training logs, parity checks, alignment, configuration, paired CSV/JSON and checkpoint manifest. Paired comparisons cover available archived control milestones; original physics generation is available at 0 and 25.
- `figures/` shows fixed first-three source snapshots in shared world coordinates at step 25. Full example arrays and milestone visual archives are under `/disk3/jaehoon/oracle_root_velocity_training_20261222/*_vis/`.
- Raw/EMA checkpoint: `/disk3/jaehoon/oracle_root_velocity_training_20261222/step_00025.pt`. SHA-256 is recorded in `results/checkpoint_manifest.json`.

Reproduce from the pinned branch with the MARDM environment and a new output directory:

```sh
PYTHONPATH="$PWD" python -u -m research.oracle_root_velocity_training.run --device cuda:2 --out /new/path
PYTHONPATH="$PWD" python -m research.oracle_root_velocity_training.summarize --run /new/path --out /new/summary
PYTHONPATH="$PWD" python -m research.oracle_root_velocity_training.check_alignment --out /new/alignment.json
```

The first attempt stopped before updating because the parity check included extra substitution rows. The comparison was corrected and the saved baseline reused. The successful run performed exactly one 25-update continuation.
