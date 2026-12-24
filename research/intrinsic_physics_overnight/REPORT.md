# Intrinsic Motion67 physical-likelihood campaign

## Status and scope

This campaign was interrupted at the user's request after publishing the 1,000-step results. The last complete checkpoints and all logs/arrays remain on the research server under `/disk2/janine/sogang_intrinsic_physics_overnight_20261224/runs_v4`; see [`INTERRUPTION_REPORT.md`](INTERRUPTION_REPORT.md) for checkpoint and log-tail steps. The retrospective cross-representation interpretation is in [`RETROSPECTIVE_AUDIT.md`](RETROSPECTIVE_AUDIT.md). Large model/optimizer checkpoints remain on the server and are intentionally not in Git. This branch does not modify the production pipeline.

Sources: intrinsic representation and AE from `research/motion67-intrinsic-ae@8aa2e1f`; historical matched training design from `research/human-rewrite-gradient-conflict@96993b5`. AE checkpoint SHA-256 is `07db6c29a90b9868450aeaed4164f74e623e62b312c1eaa2f9babb436b04dbf2`. Diffusion initial generator hash is `e2b5ee457843d32af2929080557b4179606e6bbbb49376122eacdb512180a9d7`. All arms use seed 3407, batch 64, same first-update inputs and independent A6000 GPUs. The three physics arms matched data, indices and timestep hashes through the shared update-100 checkpoint; update-100 generation contact states and geometry also match exactly.

## Integration checks

The intrinsic encoder receives unnormalized native RIC cropped at each true length; per-clip terminal normalization precedes AE encoding. The frozen AE decoder remains differentiable into the generator. Physical likelihood evaluates actual constrained world joints from `candidate.world`, not intrinsic coordinates as RIC and not `raw=True`. Preflight passed representation round trip, all 21 fixed bone lengths (maximum error about 5.1e-6 mm), root-only perturbation/foot velocity separation (2.2e-16 numerical difference), native-RIC versus world-space physical-component parity, and finite nonzero physical gradients into latent outputs.

## Reachability diagnosis

The supplied audit replayed 128 primary and 45 secondary AE clips. There were 24 motions (18 primary, 6 secondary) with over 5 cm maximum pelvis correction; no ankle-span cap activated. On the primary panel, horizontal/vertical root-velocity RMSE in cm/s was 4.469/1.454 for the proposed pelvis, 4.596/1.520 after temporal filtering, and 5.363/3.649 after reach projection. For the >5 cm subset, these were 13.32/3.21, 14.21/3.67, and 19.16/15.45. Replacing predicted pelvis with reference pelvis reduced error much more than replacing ankles, which localizes the large disagreements to pelvis prediction/projection in this diagnostic (not a causal proof). Mean pad penetration was already present before geometric rendering: 6.39 mm primary, 6.14 mm secondary.

## Matched diffusion, update 100

All four raw-weight checkpoints and both generation panels are available. The historical panel is eight prompts; the expanded panel has 32 prompts. Metrics use matched generated contact states/geometry, CFG 1, 18 MAR iterations, and paired prompt bootstrap intervals (10,000 resamples). The interval unit is the prompt and does not represent training-seed uncertainty.

On the eight-prompt panel, mean relative changes versus reconstruction-only control were:

| c_PIDM | planted sticking speed | root travel | swing-foot speed | whole-body speed |
|---:|---:|---:|---:|---:|
| 0.0001 | -0.02% | -0.01% | -0.01% | -0.01% |
| 0.001 | -0.17% | -0.14% | -0.20% | -0.08% |
| 0.01 | -1.70% | -1.36% | -2.05% | -0.86% |

These are very small early changes. At update 100 the stronger setting reduces sticking speed and locomotion/swing together; it does not yet show a selective anti-slip effect. Penetration changes are noisy and small on eight prompts. Consult `results/update100/paired_prompt_differences.csv` for absolute values, paired differences and intervals, and `per_prompt.csv` for individual motions. The 32-prompt results are stored separately in the four panel JSON files and merged per-prompt table.

The matched generator artifacts are rendered as common-camera full-body and foot-view GIFs for four representative prompts in `results/update100/`. These display the four generated arms side by side. Ground truth is not yet included in these first renders.

## Matched diffusion, update 250

The control, c=0.001 and c=0.01 arms completed update 250 and both prompt panels. The c=0.0001 arm encountered a nonfinite decoder backward at update 241 and therefore has no update-250 result. On the expanded 32-prompt panel, c=0.001 reduced mean sticking speed by 4.5% (51.17 to 48.86 cm/s; paired 95% interval for the absolute difference −2.73 to −1.91 cm/s), while root travel increased 2.2% (interval −0.003 to +0.070 m), swing speed decreased 3.7% (0.598 to 0.576 m/s; interval −0.031 to −0.013 m/s), and whole-body speed decreased 1.5%. This is a modest slip reduction accompanied by a small swing-speed reduction, with no detectable root-travel loss on this panel. However mean penetration increased from 0.057 to 0.239 cm (3.22×; interval for absolute difference +0.103 to +0.274 cm), a substantial practical regression.

At c=0.01 the expanded panel instead showed +4.0% sticking speed, +21.4% root travel, +17.3% swing speed, +13.8% whole-body speed, and penetration increasing from 0.057 to 1.367 cm. The eight-prompt panel has the same direction: c=0.001 reduced sticking speed 3.6% and swing speed 6.1%, with root travel +0.8%; c=0.01 increased sticking speed 6.6%, root travel 19.4%, swing speed 30.1%, and mean penetration from 0.019 to 1.248 cm. Thus c=0.01 does not improve sticking in this checkpoint; its greater motion also comes with much worse grounding.

At update 250, mean physical/reconstruction parameter-gradient norm ratio across four audit batches was 0.00092 for c=0.001 and 0.0138 for c=0.01. Mean gradient cosine was 0.096 and 0.104, respectively. These small positive cosine values do not establish absence of suppression; generation metrics show that movement changes are not captured by cosine alone. The c=0.0001 gradient audit is missing because that arm failed before update 250.

## Matched diffusion, update 500

At update 500 the suppression pattern is now clear and is larger than at update 250. On the expanded 32-prompt panel, c=0.001 reduced sticking speed 13.9% (42.60 to 36.69 cm/s; paired 95% interval for the absolute difference −7.73 to −4.31 cm/s), but also reduced root travel 6.4% (1.197 to 1.120 m), swing speed 20.2% (0.530 to 0.423 m/s), and whole-body speed 18.4%. Mean ground penetration rose from 0.234 to 2.740 cm (about 11.7×). On the historical eight prompts, the corresponding changes were −15.2% sticking, −9.2% root travel, −17.8% swing and −19.0% whole-body speed, with penetration rising from 0.380 to 2.598 cm.

At c=0.01, the expanded panel had −44.1% sticking speed, −21.9% root travel, −43.6% swing speed and −39.8% whole-body speed. Mean penetration rose from 0.234 to 1.138 cm. On the historical panel, these changes were −40.4%, −16.8%, −45.3% and −36.5%, respectively, with penetration rising from 0.380 to 1.086 cm. Thus c=0.01 achieves a large sticking reduction by strongly suppressing locomotion and swing, while also worsening ground contact. It repeats the historical failure mode rather than resolving it.

The update-500 gradient cosine remains modestly positive (mean 0.082 at c=0.001 and 0.118 at c=0.01), despite clear movement suppression. Physical/reconstruction gradient norm ratios are 0.00147 and 0.0161. This directly demonstrates that positive cosine alone does not rule out suppression.

## Numerical failure

The c=0.0001 arm stopped during backward at update 241. The first reported invalid operation was `motion67.py:66`, where SciPy `solve_banded` rejected a nonfinite right-hand side in the intrinsic foot-center custom backward (`chain.py:143`). Its last valid checkpoint is update 100; all update 101–240 scalar objective records are preserved. A deterministic replay from update 100 matched data, index and timestep hashes for all 140 updates 101–240, then reproduced the same failure at 241. The saved latent prediction, decoded world joints and implicit center state were finite. The cotangent entering the implicit inverse contained six NaNs at frame 125 for both feet (all xyz channels); its remaining finite values had maximum magnitude 0.1281. This localizes the first observed nonfinite to the upstream gradient through constrained world reconstruction, before the SciPy solve. The large tensor snapshot and full cotangent trace remain on the research server; a compact summary is in `results/update250/failure_analysis.json`. No numerical safeguard or loss change was applied.

## Training and audit status

All four arms reached update 100. Control, c=0.001 and c=0.01 reached updates 250, 500 and 1,000; the control also reached 2,000. Physics training took about 2,150 seconds per arm to reach update 100 and about 2 hours 50 minutes to reach update 500. c=0.0001 failed in decoder backward at update 241 as documented above. The remaining active workers were later stopped at the user's request; see `INTERRUPTION_REPORT.md`. Checkpoint metrics and gradients are in the corresponding `results/update*/` directories.

The gradient-audit script had an autograd query error at update 100; those audits were not recovered. Update-250 audits succeeded for control, c=0.001 and c=0.01. No update-250 audit exists for c=0.0001. The recurrent decoder failure at update 241 confirms that the numerical instability class is still present for at least one arm.

## Current interpretation

**Observed:** intrinsic Motion67 does not eliminate the physical-likelihood movement-suppression pattern. At update 1,000 c=0.001 sharply reduced sticking together with root, swing and whole-body speeds; c=0.01 preserved most movement but gave only modest sticking improvement and worsened penetration. c=0.0001 has a reproducible nonfinite decoder-gradient failure. The AE reach audit independently identifies large pelvis-related velocity disagreement on a small outlier set and penetration before final geometric rendering. See `RETROSPECTIVE_AUDIT.md` for the distinction between these generated-motion results and the AE reconstruction evidence, where planted-foot gains did not reduce average root or airborne speed.

**Not established:** whether later training would change these trade-offs; whether any setting obtains substantial generated-motion slip reduction while preserving locomotion; whether gradient alignment is improved; or whether reduced generated velocity is desirable smoothing versus semantic motion loss. The available evidence cannot isolate representation effects from the physical objective and training dynamics.

## Next steps

Training is stopped. The latest complete saved states are control update 2,000, c=0.001 update 1,000, c=0.01 update 1,000 and c=0.0001 update 100. The c=0.0001 deterministic replay and failure capture are complete. Ground truth/native/CAWD/Motion67 synchronized A/B visuals already exist for the retrospective AE comparison and are linked from `RETROSPECTIVE_AUDIT.md`. No production changes were made.

## Matched diffusion, update 1,000

The control, c=0.001 and c=0.01 arms completed both panels and the parameter-gradient audit. On the expanded 32-prompt panel, c=0.001 reduced sticking speed from 61.35 to 32.29 cm/s (−47.4%; paired difference −29.06 cm/s, 95% prompt-bootstrap interval −31.22 to −26.87), but root travel fell from 1.579 to 1.071 m (−32.2%; difference −0.509 m, interval −0.612 to −0.410), swing speed from 0.689 to 0.379 m/s (−45.1%; difference −0.311, interval −0.354 to −0.267), and whole-body speed from 0.518 to 0.317 m/s (−38.7%; difference −0.201, interval −0.221 to −0.181). Mean penetration fell from 2.687 to 0.518 cm (−80.7%). This is strong sticking reduction with equally strong motion suppression, although grounding improved relative to the badly penetrating control.

At c=0.01, sticking fell 8.6% (61.35 to 56.06 cm/s; paired interval for difference −6.50 to −4.02 cm/s), while root travel changed −0.4% (interval −0.051 to +0.040 m), swing speed −5.2% (−0.064 to −0.007 m/s), and whole-body speed −1.4% (interval −0.018 to +0.004 m/s). Penetration increased 45.2% from 2.687 to 3.900 cm (difference +1.214 cm, interval +0.814 to +1.653). Thus this setting preserves most motion at this checkpoint but has only a modest slip improvement and worse grounding. The historical eight-prompt panel agrees qualitatively: c=0.001 reduces sticking 47.2%, root travel 28.6%, swing 47.8%, and whole-body speed 36.5%; c=0.01 reduces sticking 10.1%, root travel 4.1%, swing 1.9%, and whole-body speed 0.2% while increasing penetration 63.4%. These are paired prompt intervals and do not quantify seed uncertainty.

Mean parameter-gradient cosine was 0.030 at c=0.001 and 0.133 at c=0.01. Physical/reconstruction gradient norm ratios were 0.00141 and 0.0157. As at earlier checkpoints, modest positive cosine does not prevent clear movement suppression at c=0.001. Update-1,000 absolute metrics, per-prompt rows and paired intervals are in `results/update1000/`.

## Training progress update

At the latest server log check, the reconstruction-only control had reached update 1,909; c=0.001 and c=0.01 had resumed after their update-1,000 audits and reached updates 1,006 and 1,007. The c=0.0001 arm remains stopped at update 241 with the reproducible decoder backward failure described above. No 2,000-step result is claimed yet.
