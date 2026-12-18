# Stationary Contact Adherence Diagnostic

## Setup and replay

Inference-only paired counterfactuals were run for panel index 39 (`001212`, `ab_03`, 96 frames) and index 167 (`M010213`, `ab_09`, 196 frames). The exact `Verified_J3_EMA` generation manifest, J3 EMA checkpoint, fitted P3 posterior, P0 checkpoint, pretrained AE, panel batches, sorting, paired batch seeds, and evaluation normalization were reused. Both original samples were regenerated **exactly**: mean and maximum absolute differences against the archived normalized arrays were 0.0. In each case, changing only the target's contact states left all seven other batch motions exactly unchanged in both counterfactual arms.

The text prior's mean frame probabilities were very similar in the two cases: sticking states (1/3/5) 82.6%, sliding states (2/4/6) 7.5%, and airborne 9.8–9.9%. The sampled original plan was 97.4% state 1 for `001212`; `M010213` was 66.6% state 1 and 23.7% state 5, with only 1.5% state 2 and 1.0% state 4. Thus these two samples do **not** show the prior systematically predicting sliding during stationary captions. The small sliding probability and occasional sliding states are not, by themselves, evidence of a defect.

## Counterfactual results

Conditioned support speed is measured directly from the generated support-point trajectories during the supplied conditioning intervals; it does not depend on posterior labels. Whole-body root and local-joint speeds are included to assess movement changes.

| Motion | Plan | Conditioned support speed (cm/s) | Root speed (m/s) | Local joint speed (m/s) |
|---|---|---:|---:|---:|
| `001212` | A sampled | 13.70 | 0.0451 | 0.0839 |
|  | B flat sticking | 13.69 | 0.0449 | 0.0837 |
|  | C flat sliding | 14.46 | 0.0535 | 0.1053 |
| `M010213` | A sampled | 7.93 | 0.0796 | 0.0714 |
|  | B flat sticking | 4.19 | 0.0291 | 0.0335 |
|  | C flat sliding | 5.98 | 0.0387 | 0.0490 |

Sticking conditioning therefore did not make the support points stationary. In `001212`, B and C had nearly equal support speeds; in `M010213`, B was lower than C by about 30%. For `M010213`, B also reduced root speed by about 25% and local-joint speed by about 32% relative to C, so the stability gain accompanies substantially less overall movement. In `001212`, B likewise had slightly less root/local motion than C, and its speed advantage was small. These two cases do not establish that the generator generally follows contact plans through coordinated foot control; reduced motion is a plausible contributor, especially for `M010213`.

The fitted J3 posterior was mixed in its assessment for the generated counterfactuals. For `M010213`, it assigned an average 97.7% probability to state 1 under B and 96.1% under C, so it barely distinguished the explicitly different sticking and sliding plans. The historical B6 evaluator was more responsive: mean state-2 probability rose from 11.5% in B to 26.6% in C. For `001212`, J3's mean state-2/4 probability was about 18.6% under B and 18.9% under C, again showing little discrimination; B6 assigned state 2 more often under C (57.8%) than B (51.6%). These are diagnostics of inferred motion semantics, not ground-truth contact labels. They indicate that the fitted J3 posterior does not reliably distinguish the resulting flat sticking/sliding behavior in these examples.

## Conclusions and limitations

* The original text prior did not strongly or predominantly select sliding for either stationary caption.
* The generated support points moved appreciably under explicit sticking conditioning; the generator's sticking adherence is incomplete in these cases.
* Flat sticking was more stable than flat sliding for `M010213`, but much of that difference coincided with reduced body motion. The difference was small for `001212`.
* J3 posterior inference was weakly sensitive to the counterfactual behavior, particularly for `M010213`; B6 was somewhat more responsive.
* The evidence covers two deliberately targeted examples and one paired seed per original batch. It cannot support population estimates or separate foot coordination from reduced overall movement.

## Reproducibility and artifacts

The exact checkpoint identities, hashes, manifest, panel hash, batch membership, seeds, device, replay errors, and counterfactual invariance checks are recorded in [`diagnostic_manifest.json`](diagnostic_manifest.json). The executable inference and rendering procedure is [`run_stationary_contact_diagnostic.py`](run_stationary_contact_diagnostic.py). Per-frame posterior, support geometry, velocity, displacement, and root-motion records are in [`frame_level_results.jsonl`](frame_level_results.jsonl); dense numerical arrays are in [`stationary_counterfactual_motions.npz`](stationary_counterfactual_motions.npz). The videos are [`ab_03_A_B_C.mp4`](videos/ab_03_A_B_C.mp4) and [`ab_09_A_B_C.mp4`](videos/ab_09_A_B_C.mp4), also packaged in [`stationary_contact_videos.zip`](stationary_contact_videos.zip).

The annotated videos are [`ab_03_A_B_C_annotated.mp4`](videos/ab_03_A_B_C_annotated.mp4) and [`ab_09_A_B_C_annotated.mp4`](videos/ab_09_A_B_C_annotated.mp4), packaged in [`stationary_contact_videos_annotated.zip`](stationary_contact_videos_annotated.zip). Each shows A, B, C, and D with synchronized full-body and foot close-up views at 20 fps. Correction: D is not an independent recorded reference. It reuses the archived Verified J3 generated motion already shown in A, while re-encoding geometry for posterior analysis. The older D label was incorrect, and D must not be treated as a reference baseline. Per-frame overlays identify the supplied condition, fitted J3 MAP state, posterior confidence, grounded probability, anatomical support-point speed, and height. The seven states share one color key across the support landmarks and timelines. A moving cursor synchronizes both foot timelines. Frames with prescribed sticking and support speed above 5 cm/s are flagged. The threshold is an illustrative diagnostic. Numerical speeds and displacements in this report come from world-space support points.

The earlier `ab_03_A_B_C.mp4` and `ab_09_A_B_C.mp4` files preserve the first review render. The annotated render uses the fitted J3 posterior for its state labels.


## Correction to row D

An audit of the archived arrays established that the old D row used the same archived generated motion as A. It was not a recorded reference motion. The displayed D state estimates were obtained after re-encoding that generated motion with the fitted geometry encoder. The annotated videos have been relabeled. All earlier references to D as a recorded reference, and any interpretation treating D as ground truth, are withdrawn. The physical-likelihood transfer diagnostic uses a separately verified recorded-reference array.
