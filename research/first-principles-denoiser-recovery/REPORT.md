# PhysMARD — normalization correction and Stage 4/5 rerun

**Branch:** `research/first-principles-denoiser-recovery`
**Original investigated commit:** `96de98ce04580c23e35e20bd4475d5aacb5f9a24`
**Bugfix commit:** `00de0ac`
**Status:** Corrected Stage 4 and Stage 5 diagnostics complete. No model weights were updated, no generator training was launched, and Stage 6 was not run.

## Findings first

The previous Stage 4/5 physical diagnostics had a double-denormalization bug. `physical_nll()` internally computes `decoded * std + mean`, but the four frozen-AE/denoiser diagnostics supplied decoder output after that conversion. The corrected call sites now pass normalized decoder output. The main human-rewrite training implementation was already correct and remains unchanged.

The correction materially changes the interpretation:

- **Stage 4 oracle recovery:** with a clean reconstruction reference, physics now reduces target STICK speed and drift for all four injected corruption families in both panels. The earlier claim that it increased STICK error is reversed. Whole-body velocity error, root-trajectory error, root-relative velocity error, and outside-episode excursion still rise, so the target improvement is not a clean recovery of the whole motion.
- **Stage 4 optimization trajectory:** the diagnostic-panel oracle STICK reversal from 41.5 mm/s at step 40 to 48.0 mm/s at step 100 no longer occurs. It decreases to 11.9 mm/s at step 100 while physical NLL improves. Motion-fidelity errors increase during that correction.
- **Stage 5 gradients:** physical gradients are much larger than previously reported. On the archived update-zero panel, `||g_phys||/||g_rec||` changes from 0.0004 / 0.0126 / 0.0701 / 0.2709 to 0.0035 / 0.1071 / 0.5909 / 2.2800 at indices 0 / 12 / 40 / 49. At index 49 the combined gradient’s cosine with clean-latent recovery falls from 0.960 to 0.535. Physical and reconstruction gradients remain mostly non-opposing, but they are no longer close in magnitude or combined direction at high noise.
- **Stage 5 denoiser Jacobian:** direct latent physical corrections are stronger after correction; the denoiser still attenuates most of the immediate STICK-speed benefit. At index 12, after clustering by original source, STICK RMS is 72.9 mm/s at baseline, 59.7 direct, and 69.9 denoiser-mediated. About 77.5% of direct improvement is lost through the denoiser Jacobian. This is a local frozen-model result, not a generator parameter update.
- **No generator-training causal claim:** the inspected human-rewrite runner passes normalized `ae.decode(...)` output directly to `physical_nll()` in both intermediate and generated-motion branches. This bug does not explain those training results.

## Correction and numerical verification

The decoder/evaluator/likelihood contracts are now:

```python
decoded_n = ae.decode(z)
decoded = decoded_n * std + mean       # evaluator / world recovery
parts = physical_nll(decoded_n, ..., mean, std, ...)  # internal denormalization once
```

The affected files are `research/first-principles-ae-recovery/stage3_ae_recovery.py`, `stage4_gradient_attribution.py`, and `research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py`, `stage5_denoiser_jvp.py`. The production `physical_likelihood.py` was not changed.

A real archived-panel motion (`009433`, 96 valid frames) was checked with the frozen AE on an RTX A6000. Internal `physical_nll()` world recovery and evaluator world recovery had **0.0 m maximum difference**. The old double-denormalized path differed by **2.34055 m maximum**. Corrected physical loss was finite (`−335.7233`) and its latent gradient was finite (norm `16.74365`).

The calibrated observation scales match `results/contact_model/training.json` to floating-point precision. They come from the separate contact-model training record, not from the frozen AE recovery outputs, so no recalibration was performed. The main training runner at `research/human-rewrite-gradient-conflict/run.py` passes normalized decoder output to both `physical_nll()` calls; it is unchanged.

## Stage 4: oracle recovery and optimization

All original Stage 4 optimization arms were rerun for 100 Adam steps, including clean controls, on 31 archived-assignment sources and 18 diagnostic-Viterbi sources, with both corruption signs for foot drift, root drift, foot jitter, and root jitter. AE, contact plans, geometry, `c_PIDM`, variance, proximity metric, optimizer, step schedule and evaluation definitions were unchanged. Source-level bootstrap units remain original motions, with signs averaged within source.

For `oracle_clean_proximity_full_physics − oracle_clean_reconstruction_only` at step 100, each cell below is mean paired difference in **mm [source-bootstrap 95% CI]**. Positive means higher error under physics. Column order: target STICK RMS speed; target STICK drift; whole-body horizontal velocity RMSE; root trajectory RMSE; root-relative joint-velocity RMSE; maximum outside-episode excursion.

| Panel | Corruption | STICK speed | STICK drift | Body velocity | Root trajectory | Root-relative velocity | Outside excursion |
|---|---|---:|---:|---:|---:|---:|---:|
| Archived (31) | Foot drift | −31.4 [−52.5,−17.9] | −6.9 [−13.3,−3.1] | +12.2 [+6.1,+19.3] | +20.0 [+5.1,+39.5] | +0.4 [+0.2,+0.7] | +61.1 [+19.6,+111.4] |
| Archived (31) | Root drift | −32.0 [−53.7,−18.0] | −7.4 [−14.0,−3.3] | +13.3 [+6.9,+20.5] | +21.3 [+6.2,+41.0] | +0.5 [+0.3,+0.7] | +71.0 [+30.4,+123.3] |
| Archived (31) | Foot jitter | −31.4 [−53.2,−17.4] | −7.1 [−14.0,−3.2] | +13.8 [+7.6,+20.8] | +21.3 [+6.5,+41.3] | +0.5 [+0.3,+0.7] | +71.7 [+31.7,+123.1] |
| Archived (31) | Root jitter | −32.7 [−54.6,−18.7] | −7.3 [−13.7,−3.3] | +13.0 [+6.9,+20.0] | +20.2 [+5.4,+39.5] | +0.5 [+0.3,+0.7] | +68.8 [+28.9,+119.5] |
| Diagnostic (18) | Foot drift | −25.4 [−29.2,−21.5] | −3.8 [−5.0,−2.7] | +10.6 [+5.8,+16.1] | +24.0 [+6.6,+45.9] | +0.4 [+0.2,+0.6] | +64.1 [+20.4,+116.1] |
| Diagnostic (18) | Root drift | −26.0 [−30.3,−21.7] | −4.0 [−5.1,−2.9] | +10.9 [+6.1,+16.5] | +22.9 [+6.8,+42.6] | +0.4 [+0.2,+0.6] | +65.2 [+21.8,+117.8] |
| Diagnostic (18) | Foot jitter | −25.8 [−29.9,−21.7] | −4.1 [−5.3,−2.9] | +11.1 [+6.2,+16.6] | +23.9 [+7.6,+43.9] | +0.4 [+0.2,+0.6] | +67.1 [+22.9,+120.5] |
| Diagnostic (18) | Root jitter | −25.7 [−29.8,−21.7] | −3.7 [−4.9,−2.6] | +10.7 [+6.2,+15.9] | +22.1 [+6.6,+41.2] | +0.4 [+0.2,+0.6] | +63.6 [+20.5,+115.4] |

The clean controls also show lower STICK speed and drift but higher body/root-related errors. Archived clean-control STICK RMS changed by −31.1 mm/s (95% CI −53.8,−17.0) and body velocity RMSE by +13.1 mm/s (+6.9,+20.2); diagnostic values changed by −25.8 mm/s (−30.2,−21.2) and +10.7 mm/s (+6.0,+16.1). Lower STICK velocity therefore cannot be equated with full-motion recovery. These are differences from a clean-source oracle reconstruction objective; they are diagnostic and not the deployed diffusion VLB.

The ordinary `prox_full_physics − prox_only` comparison is consistent across the existing arms: target STICK RMS decreases in every corruption family, while whole-body horizontal velocity RMSE increases. For archived foot/root drift, foot/root jitter, the STICK changes are −147.1 / −145.0 / −104.2 / −114.3 mm/s and body-velocity changes are +30.1 / +22.2 / +21.5 / +18.6 mm/s. Diagnostic values are −128.3 / −125.7 / −92.6 / −108.6 mm/s and +28.5 / +21.7 / +16.9 / +14.2 mm/s. Paired 95% intervals for every method, family and available metric are in `research/first-principles-ae-recovery/results/stage4_paired_differences.csv`.

The corrected diagnostic-panel `oracle_clean_proximity_full_physics` trajectory, excluding clean controls, is:

| Step | Target STICK RMS (mm/s) | Velocity NLL* | Full physical NLL* | Whole-body horizontal velocity RMSE (mm/s) | Root path-length change (mm) | AIR foot speed (m/s) | SLIDE support speed (m/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 163.5 | −211.74 | −788.46 | 36.9 | +11.1 | 1.934 | 0.206 |
| 10 | 45.5 | −219.33 | −797.82 | 36.5 | −20.3 | 1.928 | 0.203 |
| 20 | 27.2 | −220.31 | −800.17 | 37.1 | −17.9 | 1.929 | 0.200 |
| 40 | 16.3 | −220.84 | −802.25 | 40.5 | −19.2 | 1.928 | 0.202 |
| 60 | 12.9 | −220.93 | −803.09 | 43.5 | −19.4 | 1.929 | 0.202 |
| 80 | 12.0 | −220.96 | −803.54 | 46.5 | −19.0 | 1.929 | 0.201 |
| 100 | 11.9 | −220.97 | −803.80 | 49.4 | −18.8 | 1.930 | 0.201 |

`*` Each NLL is one batch-level value per kind/sign and step, repeated on source rows. The means above deduplicate those batches; no source bootstrap is applied to duplicated NLL values. This corrected target STICK trajectory is monotonic, unlike the old double-denormalized 41.5-to-48.0 mm/s step-40-to-100 reversal. Corrected all-arm trajectories, source CIs and step metrics are in [`stage4_optimization_bugfix_comparison.csv`](results/stage4_optimization_bugfix_comparison.csv). Corrected aggregate tables and plots are under [`Stage 4 results`](../first-principles-ae-recovery/results/).

## Stage 4 gradients

The corrected four-source Stage 4 gradient audit changes component magnitudes substantially. Archived mean velocity norm changed 3.302 → 40.149 and full physical norm 3.317 → 41.337; diagnostic values changed 6.492 → 65.347 and 6.618 → 163.239. Corrected penetration norms are nonzero. The Stage 4 direct-motion comparison now differentiates the corrected likelihood input and evaluates the direct direction at correctly denormalized motion. The frozen decoder still couples latent changes into root, opposite foot, upper body and distant frames; see [`archived_gradient_attribution.csv`](../first-principles-ae-recovery/results/archived_gradient_attribution.csv), [`diagnostic_gradient_attribution.csv`](../first-principles-ae-recovery/results/diagnostic_gradient_attribution.csv), [`stage4_gradient_root_relative.png`](../first-principles-ae-recovery/results/stage4_gradient_root_relative.png), and [`stage4_temporal_locality.png`](../first-principles-ae-recovery/results/stage4_temporal_locality.png).

## Stage 5: frozen denoiser and VLB gradient

The update-zero run used the same 31 archived and 18 diagnostic sources; clean plus both signs of four corruptions; three matched Gaussian draws; indices `0, 1, 4, 12, 24, 40, 49`; and full, local, training-mask, and oracle-context natural denoising conditions. Native VLB wrapper parity passed with zero loss discrepancy and identical `pred_xstart`. Natural denoising metrics do not call `physical_nll()`; their rerun matched every numeric row from the original at maximum absolute difference **0.0**. The contact-plan output intervention also does not call `physical_nll()` and was reused unchanged.

At index 12 under local episode masking, the corrupted-input output retains a positive target-STICK excess relative to the matched clean-input denoiser for all families. It still attenuates, rather than source-correctly removes, much of the AE-only error:

| Panel | Corruption | STICK excess (mm/s), 95% CI | AE corruption projection retained, 95% CI |
|---|---|---:|---:|
| Archived | Foot drift | +25.6 [19.0,32.5] | 0.282 [0.247,0.318] |
| Archived | Root drift | +8.5 [5.8,11.4] | 0.145 [0.114,0.177] |
| Archived | Foot jitter | +6.4 [4.5,8.4] | 0.209 [0.179,0.239] |
| Archived | Root jitter | +14.1 [10.4,18.0] | 0.191 [0.154,0.230] |
| Diagnostic | Foot drift | +21.2 [16.2,26.8] | 0.338 [0.288,0.385] |
| Diagnostic | Root drift | +6.6 [3.3,10.3] | 0.171 [0.123,0.222] |
| Diagnostic | Foot jitter | +2.7 [1.3,4.3] | 0.172 [0.135,0.211] |
| Diagnostic | Root jitter | +8.3 [5.1,11.6] | 0.185 [0.142,0.232] |

The retained projection is a signed projection ratio, not a probability. The corruption’s component allocation is mixed: for archived root drift, retained root and relative-foot projections were 0.212 [0.173,0.252] and 0.194 [0.074,0.312]. Paired whole-body horizontal velocity-error increases at index 12 ranged from 0.10 to 1.67 mm/s in the archived panel and 0.13 to 1.71 mm/s in the diagnostic panel. This natural denoising result is unaffected by the normalization bug and its exact rerun matched the original numerical rows.

The table shows old → corrected source-averaged gradient ratio and cosine metrics, averaging source conditions consistently. Reconstruction/physics cosine remains small, but physical/reconstruction norm ratio is now much larger and the combined direction rotates away from clean recovery at high noise.

| Panel | Index | `||g_phys||/||g_rec||` old → corrected | Cosine `g_rec,g_phys` old → corrected | Cosine `−(g_rec+g_phys)`, clean recovery old → corrected |
|---|---:|---:|---:|---:|
| Archived | 0 | 0.0004 → 0.0035 | 0.0172 → 0.1043 | 1.000 → 1.000 |
| Archived | 12 | 0.0126 → 0.1071 | 0.0171 → 0.0597 | 1.000 → 0.990 |
| Archived | 40 | 0.0701 → 0.5909 | 0.0120 → 0.0562 | 0.997 → 0.875 |
| Archived | 49 | 0.2709 → 2.2800 | 0.0133 → 0.0554 | 0.960 → 0.535 |
| Diagnostic | 0 | 0.0003 → 0.0029 | 0.0132 → 0.1222 | 1.000 → 1.000 |
| Diagnostic | 12 | 0.0084 → 0.0985 | 0.0314 → 0.1086 | 1.000 → 0.995 |
| Diagnostic | 40 | 0.0448 → 0.5252 | 0.0289 → 0.0972 | 0.999 → 0.894 |
| Diagnostic | 49 | 0.1738 → 2.0326 | 0.0281 → 0.0972 | 0.981 → 0.539 |

The velocity component remains the largest physical gradient, but the old claim that penetration was inactive is false. On the archived panel at index 0, velocity/height/pitch/penetration norm means changed from `3.58/0.27/0.0003/0` to approximately `41.2/0.99/0.15/3.31`. At index 49 they changed from `0.0043/0.0003/0/0` to about `0.0436/0.0011/0.0002/0.0035`. Corrected source-bootstrap intervals are in [`stage5_gradient_aggregate.csv`](results/stage5_gradient_aggregate.csv); paired old-versus-corrected values are in [`stage5_gradient_bugfix_comparison.csv`](results/stage5_gradient_bugfix_comparison.csv).

The three requested cases remain distinct. Case A (noisy clean input, clean target) has a **negative** reconstruction gradient exactly aligned with `z_clean − zhat` under direct-x0 VLB, as expected algebraically. Case B (noisy corrupted input, clean target) tests recovery with oracle source information and is summarized above. Case C (corrupted input and corrupted target) explicitly treats injected corruption as valid target motion: the **negative** reconstruction gradient’s mean cosine with the clean-recovery direction is 0.679 / 0.852 / 0.858 / 0.859 at archived indices 0 / 12 / 40 / 49, and 0.784 / 0.920 / 0.929 / 0.929 on the diagnostic panel. Those values must not be interpreted as a source-correct training signal.

The four-context subset is small (eight panel entries, seven unique source IDs). At index 49, archived foot-drift physical/reconstruction norm ratios were full mask 0.506, training mask 1.468, local mask 3.168 and oracle context 3.280; corresponding combined-gradient cosines with clean recovery were 0.894, 0.672, 0.407 and 0.393. Oracle surrounding context did not restore a source-aligned physical gradient. These values replace the old much smaller ratios. See [`stage5_context_gradient_aggregate.csv`](results/stage5_context_gradient_aggregate.csv).

Update-100 raw A/B/C checkpoints were rerun on the same four sources per panel and one draw. Their archived index-49 ratios changed A `0.347 → 2.109`, B `0.346 → 2.066`, C `0.360 → 2.103`; diagnostic values changed A `0.240 → 2.182`, B `0.241 → 2.171`, C `0.238 → 2.120`. The corrected checkpoint-specific per-source outputs are under `results/checkpoint_A100/`, `checkpoint_B100/`, and `checkpoint_C100/`. Their natural motion evaluations are descriptive small-subset checks, not population comparisons.

The reused contact-plan intervention was a single archived motion at index 12 and is not a physical-likelihood score. Update-zero output remains invariant because `physical_embed` has zero norm. At update 100 the target support-speed deltas for A/B/C remain +0.000153 / −0.000116 / +0.000001 m/s; the earlier update-2000 A/B deltas remain +0.001395 / +0.001454 m/s. It is still too small a panel to establish general contact responsiveness.

## Corrected denoiser-mediated correction

The same matched latent-step RMS convention was retained. The subset comprises 32 panel/corruption rows per timestep from eight panel entries (seven unique source IDs); all 32 rows improved in target STICK speed for both direct and denoiser-mediated corrected steps. For source-cluster means across panels:

| Index | Baseline STICK (mm/s) | Direct (mm/s) | Through denoiser JVP (mm/s) | Direct benefit | JVP benefit retained | Direction cosine | FD relative error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 72.9 | 59.7 | 69.9 | 13.1 mm/s (18.0%) | 3.0 mm/s (4.1%) | 0.212 | 0.078 |
| 40 | 77.5 | 64.6 | 74.9 | 12.9 mm/s (16.6%) | 2.7 mm/s (3.5%) | 0.202 | 0.409 |

Thus about 77.5% of the index-12 direct benefit and 79.2% at index 40 is attenuated by the denoiser Jacobian. At index 12 mean root speed changed 0.37481 → 0.37430 m/s for the direct step and 0.37478 through the Jacobian; root travel changed by −0.20 mm direct and −0.04 mm mediated. Whole-body velocity collateral metrics were 0.00094 and 0.00047 m/s. At index 40 root speed changed 0.37514 → 0.37486 direct and 0.37487 mediated; root travel changed by −0.09 and −0.17 mm; collateral values were 0.00096 and 0.00044 m/s. The direction cosine fell from about 0.40 before correction to 0.21. Finite-difference agreement remains reasonable at index 12 and weak at index 40. These are local tensor interventions, not full MAR rollout or generator parameter updates. Detailed paired rows are in [`stage5_jvp.csv`](results/stage5_jvp.csv) and [`stage5_jvp_bugfix_comparison.csv`](results/stage5_jvp_bugfix_comparison.csv).

## Provenance, checkpoints, and execution

- Common raw update-zero generator: `/disk2/janine/mardm_diffgen_physics_100/C/step_0000.pt`, SHA-256 `8315048ff45398dd899debb8a973a0f94764e01cf0b5b07aeaf030476d1e52ec`; direct `x0`, 50-step cosine `RESCALED_KL` VLB, fixed-small variance. `physical_embed.weight` is zero at update 0.
- Update-100 raw checkpoint hashes: A `c84d7357faeae1f4c45c58f6c428adbdd0e10f062a090159f92cbde094f98c49`; B `6124cd348857f725318d2db0e129c9625ab5d5c8cbd255d72461b846faefebe0`; C `75c50daf7a84bdaee086b5eabeaccc9cfbdbdbd363d74aede3cd55ad2e58a289`.
- Native AE SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; mean/std hashes `b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c` / `3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704`.
- Input hashes: recorded panel `c2774e0c7eb4562e2cdff15928a6ada7b1fd86def7055226ea2200ed0374f370`; contact-observation panel `b6dbf6520b01c622cac920fa877a71dc3496aa7d95bc059bf2d379fa6bfa511b`. Input order, motion IDs and lengths are unchanged.
- Physical scales match the contact-model `training.json`; geometry is still mean support geometry from `load_support_geometry()`. Same first caption per source, text encoder, mask choices, t/noise draws, c_PIDM, posterior variance and component definitions.
- Device: project Python environment `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`; four RTX A6000 GPUs were used concurrently. No unrelated job was interrupted.

The GPU reruns used the following commands (all checkpoints, panels, seeds and scripts are the existing ones):

```bash
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-ae-recovery/stage3_ae_recovery.py --stage optimize --panel archived --device cuda:0 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-ae-recovery/stage3_ae_recovery.py --stage optimize --panel diagnostic --device cuda:1 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=research/first-principles-ae-recovery:. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-ae-recovery/stage4_gradient_attribution.py --panel archived --device cuda:2 --sources 4 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=research/first-principles-ae-recovery:. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-ae-recovery/stage4_gradient_attribution.py --panel diagnostic --device cuda:3 --sources 4 --out /disk2/janine/physmard_ae_recovery/corrected_00de0ac
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:2 --sources-per-panel 31 --draws 3 --out research/first-principles-denoiser-recovery/results
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:3 --sources-per-panel 8 --draws 1 --grad-all-contexts --out research/first-principles-denoiser-recovery/results/context_gradient_subset
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:1 --sources-per-panel 4 --draws 1 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/A_reconstruction/step_0100.pt --out research/first-principles-denoiser-recovery/results/checkpoint_A100
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:1 --sources-per-panel 4 --draws 1 --checkpoint /disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_0100.pt --out research/first-principles-denoiser-recovery/results/checkpoint_B100
PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_recovery.py --device cuda:1 --sources-per-panel 4 --draws 1 --checkpoint /disk2/janine/mardm_diffgen_physics_100/C/step_0100.pt --out research/first-principles-denoiser-recovery/results/checkpoint_C100
CUDA_VISIBLE_DEVICES=1,2,3 PYTHONPATH=. /home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/stage5_denoiser_jvp.py
/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python research/first-principles-denoiser-recovery/summarize_stage5.py
```

The Stage 4 summary and plot commands are recorded in `research/first-principles-ae-recovery/REPORT.md`. The exact source changes are in commit `00de0ac`. Full corrected Stage 4 per-source trajectories and original pre-fix server copies remain under `/disk2/janine/physmard_ae_recovery/`; old committed Stage 5 numerical artifacts remain available in Git history at `96de98c`.

## Conclusion and evidence status

| Original conclusion | Corrected status | Evidence |
|---|---|---|
| Oracle physics made target STICK error worse | **Reversed** | Corrected STICK RMS and drift improve in every corruption family/panel; source-bootstrap CIs exclude zero. |
| Oracle physics worsened whole-body fidelity | **Confirmed** | Body/root-related errors and outside-episode excursion increase. |
| Diagnostic oracle trajectory worsened target STICK after step 40 | **Reversed** | It decreases monotonically through step 100 while NLL improves. |
| Physical gradients were negligible and combined direction stayed near reconstruction | **Reversed at moderate/high noise; still true near t=0** | Ratio is 2.0–2.3 at t=49; combined recovery cosine is about 0.54. |
| Physical gradients were nearly orthogonal to reconstruction | **Weakened, not fully reversed** | Corrected cosine remains small (roughly 0.05–0.15) but is consistently larger than the old 0.01–0.03. |
| Velocity was the only material physical component | **Weakened** | Velocity remains largest; penetration and diagnostic pitch gradients are now nonzero. |
| Denoiser Jacobian attenuates a local physical correction | **Confirmed and somewhat stronger** | Corrected direct benefit is larger, but around 78–79% is still lost in the matched local JVP. |
| Context fixes source attribution | **Unsupported** | Oracle context changes scale but does not align the physical gradient with known recovery. |
| This bug explains generator-training failures | **Unsupported** | Human-rewrite training calls already pass normalized decoder output. |

Corrected evidence makes Stage 6 a useful **fixed-weight isolation** question: it can test whether the outer MAR rollout further attenuates or redistributes the corrected physical direction. This does not justify training, and Stage 6 was not started. The corrected Stage 4/5 findings still do not establish the cause of any generator-parameter-update failure.
