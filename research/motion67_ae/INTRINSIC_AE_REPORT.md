# Intrinsic Motion67 AE experiment

## Decision

**Recommendation: HOLD.** The trained intrinsic representation does keep the original Motion67 planted-foot improvement and enforces the fixed HumanML3D template to floating-point precision. It does not recover root-velocity accuracy: primary-panel root-velocity RMSE is worse than the original Motion67 AE by 0.97 cm/s and worse than CAWD by 2.74 cm/s. Root speed magnitude is almost unbiased, but directional, vertical and high-frequency root errors rise. Reach-driven pelvis corrections are large on some clips and correlate with root error. Frozen-latent contact edits themselves cause little overall movement suppression on four audited clips.

This run shows that the four goals are not achieved simultaneously by the current trained representation and decoder. The fixed skeleton and contact gains are clear; root trajectory fidelity remains the blocking issue.

## Run identity and matching checks

- Branch: `research/motion67-intrinsic-ae`; base `3352e9b17cab891cdfc5e6aaa9b0b02e3c8f3036`.
- Dataset: `/tmp/physmard-gradient-audit/data/HumanML3D` (HumanML3D on `/disk1/jaehoon`). Python: `/disk1/jaehoon/sa3env/bin/python`, PyTorch 2.7.1+cu118.
- Training ran on CUDA 1 (RTX A6000); panel evaluation and latent audits ran on CUDA 0. No diffusion training, model integration, production edits or control retraining occurred.
- Training and evaluation IDs match the archived Native, CAWD and Motion67 study. Training had 20,942 eligible IDs. The sampled 10k crop stream matches the controls byte-for-byte: SHA-256 `92da7efd563bc4fa707aebe4de857eb974d1bf61d90cf46e04d14288f59ddee3`.
- The 42,914 ordered normalizer `(motion_id,start)` pairs match the original Motion67 normalizer sample. The fresh model initialization matches the requested hash `fd7a425b22bd9161099bc307a15b13404768cab22a331bcad497cd003cfe59a0`.
- The shipped template was compared with reconstructed training clips: maximum average per-bone discrepancy was about `6.1e-6 mm` over 100 clips. A real-clip encode/inverse round trip had maximum error `2.6e-14`; padding changed no valid output; a disposable optimizer step had finite gradients. The constrained output’s maximum template-length error over the primary 10k panel was `4.44e-13 mm`.
- Training ran 10,000 updates, batch 256, 64 frames, AdamW, LR `2e-4` with 2k warmup. Final logged loss was `0.00736` (initial 100-step log `0.4434`).

Checkpoint weights remain on the server under `results/intrinsic/` and are Git-ignored. Their SHA-256 values, plus stream/normalizer/log hashes, are committed in `results/intrinsic/artifact_sha256.txt`. Compact configs, normalizer/sample metadata, training log and numerical outputs are committed.

## Reconstruction and physical metrics at 10k

These are absolute source means. `rootvel` is the existing panel’s 2D horizontal vector RMSE; the next two columns are componentwise horizontal and vertical RMSE. Root speed ratio below is the ratio of panel mean reconstructed and GT speeds, avoiding unstable averaging of per-clip ratios near zero speed. Bone is length RMSE against the recording, in cm. Ground and support values use metres internally and are converted to the units in the column.

### Primary panel (128 clips)

| Metric | Native | CAWD | Motion67 | Intrinsic |
|---|---:|---:|---:|---:|
| Root velocity RMSE, 2D (cm/s) | 6.917 | 2.620 | 4.395 | 5.361 |
| Horizontal component RMSE (cm/s) | 4.891 | 1.853 | 3.108 | 3.791 |
| Vertical component RMSE (cm/s) | 3.640 | 1.371 | 1.456 | 3.649 |
| GT → reconstructed mean root speed (m/s) | .308 → .306 | .308 → .308 | .308 → .308 | .308 → .308 |
| Signed speed bias (cm/s) | −.205 | −.001 | +.031 | +.043 |
| Aggregate reconstructed/GT speed ratio | .993 | 1.000 | 1.001 | 1.000 |
| Mean direction error (degrees) | 10.15 | 4.81 | 6.67 | 7.28 |
| Root velocity jitter residual RMS (cm/s) | 2.111 | 1.337 | 1.512 | 2.203 |
| Endpoint displacement-vector error (cm) | 16.37 | 7.42 | 12.67 | 12.39 |
| Predicted root path length (m) | 2.367 | 2.382 | 2.379 | 2.383 |
| Drift error (cm) | 1.229 | .839 | .530 | .529 |
| Planted support speed mean / RMS (cm/s) | 4.906 / 5.935 | 3.308 / 4.130 | 2.497 / 3.287 | 2.472 / 3.303 |
| Planted support displacement/contact (cm) | 1.391 | 1.011 | .776 | .750 |
| Planted-foot jitter (mm) | 1.594 | 1.119 | .927 | .925 |
| Foot velocity RMSE vs recording (cm/s) | 15.879 | 7.671 | 6.610 | 6.521 |
| Foot bone RMSE vs recording (cm) | .470 | 1.018 | .371 | ~0 |
| Global world joint RMSE (cm) | 6.540 | 2.689 | 5.895 | 6.116 |
| Root-relative joint RMSE (cm) | 1.368 | .896 | 2.046 | 2.003 |
| Whole-body / upper-body mean speed (m/s) | .425 / .481 | .424 / .482 | .422 / .481 | .422 / .481 |
| Airborne support speed (m/s) | 1.999 | 2.015 | 2.016 | 2.006 |
| Airborne lift (cm) | 21.20 | 21.05 | 21.92 | 21.01 |
| Mean / mean-of-clip-peak ground penetration (mm) | 5.21 / 18.85 | 4.63 / 19.06 | 4.58 / 19.56 | 6.39 / 26.12 |

Intrinsic retains Motion67’s planted-foot gains almost exactly: RMS planted speed differs by only `+0.016 cm/s` (95% CI [−.059, .097]); displacement differs by `−.026 cm` [−.061, .010] and jitter by `−.002 mm` [−.015, .011]. Against CAWD it improves planted RMS speed by `.827 cm/s` [.713, .948], displacement by `.260 cm` [.212, .313] and jitter by `.195 mm` [.165, .226].

The root-speed bias is only `+.043 cm/s` and mean speed is preserved. That does not imply accurate velocity: versus Motion67, intrinsic adds `+.967 cm/s` 2D root RMSE `[.440, 1.597]`, `+.683 cm/s` horizontal component RMSE `[.311, 1.121]`, `+2.193 cm/s` vertical RMSE `[1.409, 3.092]`, `+.609°` direction error `[.112, 1.220]`, and `+.691 cm/s` jitter residual `[.335, 1.122]`. It is not a simple slowdown; it is a direction, vertical and temporal-accuracy regression.

### Secondary panel (45 clips)

| Metric | Native | CAWD | Motion67 | Intrinsic |
|---|---:|---:|---:|---:|
| Root velocity RMSE, 2D (cm/s) | 6.641 | 2.973 | 5.129 | 6.688 |
| Horizontal component RMSE (cm/s) | 4.696 | 2.102 | 3.627 | 4.729 |
| Vertical component RMSE (cm/s) | 4.264 | 1.620 | 1.775 | 4.847 |
| GT → reconstructed mean root speed (m/s) | .389 → .386 | .389 → .388 | .389 → .391 | .389 → .389 |
| Signed speed bias (cm/s) | −.321 | −.097 | +.177 | −.018 |
| Mean direction error (degrees) | 10.07 | 4.56 | 7.80 | 7.75 |
| Root endpoint displacement error (cm) | 16.60 | 8.47 | 18.10 | 16.31 |
| Bone RMSE vs recording (cm) | .453 | .802 | 1.091 | ~0 |
| Global / root-relative joint RMSE (cm) | 7.477 / 1.253 | 3.094 / .974 | 8.020 / 2.645 | 7.552 / 2.448 |
| Planted support RMS speed (cm/s) | 6.357 | 4.972 | 4.012 | 4.000 |
| Planted displacement / jitter (cm / mm) | 1.327 / 1.862 | 1.234 / 1.445 | .977 / 1.179 | .956 / 1.180 |
| Airborne support speed / lift (m/s / cm) | 2.340 / 24.98 | 2.372 / 24.88 | 2.368 / 25.69 | 2.365 / 24.83 |

Secondary root RMSE is `+1.559 cm/s` [`.377, 3.307`] versus Motion67 and `+3.715 cm/s` [1.915, 6.126] versus CAWD. The planted-speed difference from Motion67 is near zero (`−.013 cm/s`, CI [−.170, .141]).

### Paired source bootstrap and strata

The full paired table has 10,000 bootstrap resamples clustered by source family after exact-ID pairing; metrics based on contact windows have 124 primary or 45 secondary valid sources, and direction errors omit near-stationary edges. On the primary panel, intrinsic−CAWD root RMSE is `+2.741 cm/s` [1.772, 3.948], horizontal RMSE `+1.938` [1.263, 2.790], direction error `+2.470°` [1.841, 3.149], and endpoint error `+4.967 cm` [2.946, 7.239]. The panel score’s bone RMSE improves by `.721 cm` [.662, .785] because the intrinsic output is constrained to the exact template; its drift error and foot bone/velocity scores also improve. Root-relative joint RMSE remains `+1.107 cm` [.879, 1.366] worse than CAWD.

The high-speed root regression is concentrated at the upper end. At 10k, root RMSE for GT speed `≥0.6 m/s` (25 clips) is 11.83 cm/s intrinsic, versus 7.94 Motion67 and 3.66 CAWD. At `<0.1 m/s` (41 clips), it is 1.60 versus 1.58 and 1.30. Full bins and per-motion records are in `speed_strata_summary.csv` and `speed_strata_per_motion.csv`.

## Exact skeleton and reach behavior

The candidate forces every one of the 21 parent/child lengths to the fixed template. Across primary 10k output, per-bone maximum absolute error is at most `4.44e-13 mm`; mean per-bone RMSE against the recording is `7.1e-5 mm` (maximum `6.91e-4 mm`). This near-zero recording error is expected because the HumanML3D reference rig matches the shipped template. Template lengths and per-bone maxima are in `per_bone.csv`.

| Bone | Template (mm) | Max absolute output error (mm) | Bone | Template (mm) | Max absolute output error (mm) |
|---|---:|---:|---|---:|---:|
| LHip | 103.07 | 3.19e-13 | RHip | 109.88 | 2.91e-13 |
| Spine1 | 131.57 | 3.89e-13 | LKnee | 393.62 | 3.89e-13 |
| RKnee | 390.19 | 3.89e-13 | Spine2 | 143.19 | 3.33e-13 |
| LAnkle | 432.43 | 4.44e-13 | RAnkle | 425.64 | 3.33e-13 |
| Spine3 | 57.36 | 3.12e-13 | LFoot | 143.38 | 4.16e-13 |
| RFoot | 149.42 | 3.89e-13 | Neck | 219.36 | 2.50e-13 |
| LCollar | 137.49 | 3.61e-13 | RCollar | 143.38 | 2.50e-13 |
| Head | 103.04 | 4.16e-13 | LShoulder | 131.61 | 3.61e-13 |
| RShoulder | 122.98 | 4.44e-13 | LElbow | 256.84 | 2.78e-13 |
| RElbow | 263.09 | 4.44e-13 | LWrist | 266.01 | 3.89e-13 |
| RWrist | 269.88 | 2.78e-13 |  |  |  |

Exact lengths do not eliminate pose or root errors. Reach projection modified the pelvis in 43.8% of primary clips (mean 15.5 frames/clip); the largest single-frame reach shift was 249 mm in `005336`. Secondary coverage was 64.4%, with a 327 mm maximum in `010852`. No ankle-span cap activated. The preferred-pelvis filter moved some frames before reach projection (mean 152 frames/clip; maximum shift 38.9 mm in `010288`). Root RMSE correlates with maximum reach shift (`r=.82`) and preferred-pelvis shift (`r=.84`) across primary clips. This is consistent with the constrained pelvis path contributing to root error, but does not prove causality. Worst root-error cases include `010288` (85.5 cm/s 2D RMSE, 209.8 mm reach shift), `005336` (31.8 cm/s, 249.0 mm) and `010711` (31.7 cm/s, 156.0 mm).

## Fixed P3-reference contact states

For the 45 eligible secondary clips, I used the archived `obs_recorded.npz` frozen P3 update-64 transition assignments as a **shared reference mask**. It covers 19.4% of valid foot edges; 29/45 clips have at least one `STICK` transition. There are no `SLIDE` edges in these selected clips. These are posterior-derived assignments on the recorded reference—not ground-truth contact labels. I did not rerun a P3 posterior on intrinsic reconstructions; the CSV marks this explicitly. The same masks and pad/toe-tip geometry were used across AE arms.

Mean across the 29 active clips (cm/s):

| Fixed P3 STICK state | Native | CAWD | Motion67 | Intrinsic | GT reference |
|---|---:|---:|---:|---:|---:|
| Pad support speed RMS | 9.31 | 7.62 | 6.96 | 6.49 | 4.33 |
| Toe-tip support speed RMS | 11.98 | 9.31 | 8.45 | 7.82 | 5.00 |

Intrinsic−Motion67 paired differences are `−.472 cm/s` [−.953, −.090] for pad and `−.634` [−1.153, −.197] for toe-tip RMS speed. This check supports the plant-mask results, while showing residual motion above the archived reference’s own speed. P3 provenance and full per-source counts are in `fixed_p3_summary.csv` and `fixed_p3_paired.csv`.

## Convergence

The new AE’s primary root RMSE fell from 18.06 → 13.44 → 6.95 → 5.36 cm/s at 1k/2k/5k/10k; its world joint RMSE fell 17.48 → 14.97 → 7.61 → 6.12 cm. The exact template length result is stable at every checkpoint. Root accuracy improves with training but remains worse than Motion67 at 10k (4.40) and CAWD (2.62); the gap to Motion67 narrows through 5k, then grows slightly at 10k. One seed and four checkpoints cannot establish whether longer training would close it. The plotted trends are in [convergence.png](results/intrinsic/convergence.png).

## Frozen-decoder gradient and extended optimization

All 16 new 10% target cases (four clips × all-token/MAR masks × pad-speed/endpoint objectives) reached target; none had near-zero baselines. The matched MAR token indices agree with the archived deterministic mask for each source. Median root travel changed by −0.044% (speed/all-token), −0.031% (speed/MAR), −0.018% (endpoint/all-token) and −0.005% (endpoint/MAR). The speed objective changed swing-speed bias by about −0.04 percentage points; endpoint changes were near zero. Bone lengths remain exact. Thus the local 10% interventions do not materially suppress root travel or swing on these four clips.

The longer pure-sticking run lowered mean sticking RMS from 4.37 cm/s at baseline to .267 (all tokens) or .363 (MAR mask). It did not reach zero. The λ=1 reconstruction-preserving run reached .271 or .610 cm/s. Root travel stayed near 3.7 m and airborne support speed near 2.04–2.08 m/s; whole-body speed stayed near .72 m/s. Under λ=1, world reconstruction RMSE fell from 6.09 cm to .99 (all-token) or .80 cm (MAR). Pure sticking changed reconstruction RMSE to 6.10 or 6.70 cm. Exact bone lengths were retained throughout, while ground penetration improved under λ=1 and rose slightly under pure sticking.

| Mask / objective | Native stick / recon | CAWD stick / recon | Motion67 stick / recon | Intrinsic stick / recon |
|---|---:|---:|---:|---:|
| All tokens, pure | 1.324 / 7.173 | .679 / 3.781 | .341 / 6.145 | .267 / 6.100 |
| All tokens, λ=1 | 1.493 / 3.200 | .612 / .702 | .270 / .943 | .271 / .994 |
| MAR mask, pure | 1.058 / 5.838 | .671 / 3.899 | .307 / 7.288 | .363 / 6.700 |
| MAR mask, λ=1 | 1.911 / 1.515 | 1.019 / .711 | .599 / .855 | .610 / .795 |

Values are final absolute sticking RMS (cm/s) / world RMSE (cm), averaged over the same four motions. The 60/40-step trajectories, latent displacement, drift, jitter, root and body speed, swing/airborne speed, bone and penetration fields are in `optimization_trajectories.csv`; [optimization_convergence.png](results/intrinsic/optimization_convergence.png) plots the full curves. This is a four-motion local feasibility result, not a generalization estimate.

A separate directional derivative probe was finite for all seven requested real clips. At central-difference step `.3`, median absolute analytic-vs-finite-difference error was `7.4e-5` with maximum `1.95e-4`; small steps were notably more step-sensitive (median absolute error `1.42e-3` at `.01`, `2.14e-2` at `.0003`). Treat this as a finite-precision/decoder-branch sensitivity, not a high-precision derivative certification. Root-only perturbations of unnormalized channels 1:4 changed foot velocity by at most `3.6e-11 mm/s`. A 1 mm local ankle-code perturbation at reach-affected frames moved the pelvis by at most .32 mm in these probes; the pre-existing reach shifts themselves reached 209.8 mm in `010288` and 156.0 mm in `010711`.

## Interpretation and limits

The intrinsic decoder solves the skeletal-length constraint exactly and preserves the low planted support motion seen in Motion67. It also preserves mean root speed and whole-body speed. However, root velocity worsens against the original Motion67 and much more against CAWD, with the strongest losses on fast motion and increased high-frequency root error. Ground penetration mean is also higher than Motion67 by `1.806 mm` [1.350, 2.254] on the primary panel. Airborne speed is lower than Motion67 by `.010 m/s` [.002, .018], and lift is lower by `.912 cm` [.702, 1.127]; this is a small but measurable airborne-motion change, not evidence of broad locomotion suppression.

The evidence points to a constrained-decoder/reach trade-off as a plausible contributor to root errors: large pelvis corrections and root errors co-occur, while the latent contact edits barely change root travel. Still, this does not separate representation information loss from decoder projection, loss weighting, training duration or optimization variance. Root error improves with updates but persists at 10k; there is no longer training run or repeated seed. The fixed-length result is guaranteed by construction and therefore is not evidence that the learned code alone represents exact bone lengths. Four latent-optimized clips and posterior-derived reference masks do not establish all-motion performance. These limits favor holding for a root/reach diagnosis before advancing this representation.

## Reproduction commands

From the worktree root (`/tmp/motion67-intrinsic`):

```sh
(cd /tmp/motion67-handoff-full/Motion67_intrinsic && sha256sum -c SHA256SUMS && /disk1/jaehoon/sa3env/bin/python reproduce.py --quick)
git apply --check /tmp/motion67-handoff-full/intrinsic_train.patch
git apply /tmp/motion67-handoff-full/intrinsic_train.patch
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python /tmp/motion67-handoff-full/check_ae.py "$PWD" /tmp/physmard-gradient-audit/data/HumanML3D/new_joint_vecs/013022.npy
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python -u research/motion67_ae/train.py --arm intrinsic --gpu 1
PYTHONPATH="$PWD/research/motion67_ae:$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_eval.py
/disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_summarize.py
MOTION67_AUDIT_ARMS=intrinsic PYTHONPATH="$PWD/research/motion67_ae:$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/gradient.py
PYTHONPATH="$PWD/research/motion67_ae:$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_extended_optimization.py
PYTHONPATH="$PWD/research/motion67_ae:$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_gradient_checks.py
PYTHONPATH="$PWD/research/motion67_ae:$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_support_states.py
/disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_support_summary.py
/disk1/jaehoon/sa3env/bin/python research/motion67_ae/intrinsic_plots.py
```

Primary per-motion results, per-bone template errors, bootstrap contrasts, speed strata, fixed P3 masks and all frozen-decoder trajectories are committed under `results/intrinsic/`. We stop at this AE decision; no diffusion work was started.
