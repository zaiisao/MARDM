# Reconstruction-only control

Completed all 1,000 updates without triggering the movement stop. The native reconstruction objective retained direct contact conditioning; physical coefficient was zero. Initialization, batch schedule, random seeds, optimizer, EMA, generation panel and movement gates were inherited from the upstream-aligned continuation. Baseline evaluation rows match the physics run exactly. Physical loss components are null because the physical graph was bypassed.

| Raw moving-source ratio to initialization | Root | Swing |
|---|---:|---:|
| 25 | 0.930 | 0.909 |
| 50 | 0.999 | 1.019 |
| 100 | 1.420 | 1.286 |
| 250 | 1.012 | 1.069 |
| 500 | 1.172 | 1.267 |
| 1,000 | 1.192 | 1.278 |

At update 25, physics versus the matched reconstruction control reduced moving sticking speed from 26.29 to 9.28 cm/s (paired -17.01, 95% CI [-25.42, -10.60], n=30). Root speed fell from 0.402 to 0.144 m/s (-0.258, CI [-0.350, -0.179], n=32), swing from 1.010 to 0.405 m/s (-0.605, CI [-0.774, -0.445], n=31). Event F1 fell from 0.149 to 0.040 (-0.109, CI [-0.161, -0.058], n=31). See [paired comparison](physics_vs_control_25.json). This supports an association with the added physical objective in this single matched run.

At update 1,000, raw all-source sticking speed was 22.19 versus 38.09 cm/s initially (paired -15.90, CI [-20.62, -11.47], n=46). Episode drift changed by -1.78 cm (CI [-6.84, 4.62]); penetration increased by 0.212 cm (CI [0.162, 0.267]). Reconstruction alone therefore also changes physical metrics, without establishing physical compliance. Text cosine rose from 0.445 to 0.549. EMA and full per-source results are in results/.

[Checkpoint hashes](checkpoints.jsonl) and [animation paths](animations.json) reference server artifacts. The control uses the native coefficient-zero path, with no new loss or architecture. Reproduce with `python -m research.upstream_aligned_continuation.control --device cuda:2` in the MARDM environment. Existing run guards prevent overwriting artifacts.
