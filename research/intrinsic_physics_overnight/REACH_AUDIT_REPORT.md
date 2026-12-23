# Intrinsic Motion67 reachability diagnosis

The supplied reach audit was run on the published 10k AE, after verifying the checkpoint SHA-256 against the manifest. It analyzed the 128 primary and 45 secondary AE clips. Maximum replay disagreement against the published evaluator was 0.035 cm/s horizontal and 0.036 cm/s vertical. No ankle-span cap activated in any clip.

## Main result

There are 18 primary and 6 secondary motions with more than 5 cm maximum pelvis correction (24 total). On the primary panel, mean horizontal / vertical root-velocity RMSE (cm/s) decomposed as:

| Path | Horizontal | Vertical |
|---|---:|---:|
| Proposed pelvis | 4.469 | 1.454 |
| Temporally filtered pelvis | 4.596 | 1.520 |
| Reach constrained pelvis | 5.363 | 3.649 |
| Reach projection without temporal filtering | 5.248 | 3.635 |
| Reference ankles, predicted pelvis | 5.476 | 3.478 |
| Predicted ankles, reference pelvis | 0.470 | 1.088 |
| Reference ankles and pelvis | 0 | 0 |

The large correction subset is much worse: horizontal / vertical RMSE is 13.32 / 3.21 cm/s at the proposed pelvis, 14.21 / 3.67 after temporal filtering, and 19.16 / 15.45 after reach projection. Replacing ankles with reference ankles still gives 19.72 / 15.17. Replacing only the pelvis lowers it to 2.30 / 5.34, which identifies pelvis prediction/projection as the dominant disagreement in this diagnostic. The temporal filter is a smaller contributor. These are localization substitutions, not deployable metrics; they do not prove the source of the pelvis error.

The largest cases include `010852` (secondary; running into a cartwheel, 327 mm correction), `005336` (quick walk, turn and return, 249 mm), `012332` (walking while lifting an object, 248 mm), and `010288` (running in place while circling, 210 mm). High-error motions are enriched for turning, circular locomotion, fast transitions and complex actions; this is a descriptive caption review.

## Ground penetration

Mean penetration at the proposed pad and rendered pad is identical in this audit (6.39 mm primary, 6.14 mm secondary). Thus the measured penetration is already present before fixed-skeleton rendering; the world reconstruction does not increase this pad-based mean. Penetration is a representation output issue in these clips, not an artifact of the final leg projection.

Per-motion values and all substitution paths are in [`results/reach_audit/per_clip.csv`](results/reach_audit/per_clip.csv); panel and correction-subset means are in [`results/reach_audit/group_means.csv`](results/reach_audit/group_means.csv).
