# PhysMARD foundational implementation discrepancy audit

**Branch:** `audit/foundational-discrepancies`  
**Base:** `0614f35a414992062a3ea3b43a12d2554de028e0`  
**Scope:** Diagnostic only. No production behavior was modified, no training or optimizer update was performed.

## Findings at a glance

| Topic | Finding | Historical exposure / consequence |
|---|---|---|
| Sliding-transition likelihood | Confirmed semantic discrepancy: posterior classifies every same-state self-transition as sticking; generated-motion likelihood recognizes sticking only in states 1, 3, 5. | On the existing P3 checkpoint and matched geometry samples over 128 held-out motions, posterior effects were small but measurable. This is sensitivity analysis for a posterior trained with the original likelihood, not an evaluation of a retrained corrected posterior. |
| Hard pseudo-reordering | Confirmed mathematical alignment defect when enabled with aligned-local contact attention. | No evidence the option was enabled in inspected historical P0/J0–J3 or generation configurations. It is an opt-in CLI flag defaulting false; Scheme 1 training did not use generation reordering. |
| Ordered contact projection init | Confirmed initialization overwrite: standalone projection is zero initialized, then complete MARDM's recursive initializer changes its weight to random normal. Base checkpoint lacks these ordered projection keys. | P0 and J3 raw/EMA deltas include both keys. Two independent constructions loaded with identical base plus each tested delta produced identical outputs (max/mean absolute difference 0), so tested checkpoint reconstruction is reproducible. No frozen random conditioning keys were omitted from both base and P0 delta. |
| Physical tolerance schedule | Historical J3 enables tolerance gradients immediately and uses LR `1e-6`, with a 75-step linear warmup shared by all groups. Current `train_physmard.py` has the same nominal LR groups but no warmup/freeze schedule. | Historical J3 tolerance drift through step 1000 was small: maximum absolute relative change 0.244%. New script does not preserve the historical warmup. Available manuscript PDF is an earlier draft and does not specify this joint-training schedule. |
| Joint objective pathway | Shared `joint_posterior_terms` and duplicate in `train_physmard.py` matched values and gradients under matched randomness. | Actual checkpoint/AE CPU smoke on one 196-frame held-out clip succeeded. CUDA smoke was blocked because this container exposes no CUDA device. |

## 1. Sliding-transition discrepancy

The original posterior uses `stick = (prev == cur) & (cur != 0)`. The corrected isolated comparison uses `stick = (prev == cur) & ((cur == 1) | (cur == 3) | (cur == 5))`; same-region self-transitions in sliding states are assigned to sliding. The production implementation was not changed. Original and corrected inference used identical per-motion geometry samples and matched FFBS random seeds.

Across 128 HumanML3D test motions, mean state occupancy was nearly unchanged. Original to corrected occupancy for states 0–6: `[0.161918, 0.617010, 0.038952, 0.051245, 0.037791, 0.069645, 0.023439]` to `[0.161928, 0.617008, 0.038901, 0.051247, 0.037684, 0.069753, 0.023479]`. Mean absolute marginal change was `0.000497`; matched-seed path disagreement was `0.00408` of valid state positions. Mean log-partition delta was `+0.02007` nats and posterior entropy changed from `0.158353` to `0.158554` nats. Maximum cell change in mean normalized 7×7 transition occupancy was `0.000104`.

Sliding episodes (contiguous frames in any sliding state) changed from 10.3047 to 10.2969 per motion, or 44.7802 to 44.7462 per foot-minute. Mean duration changed from 2.4464 to 2.4460 frames (about 0.12232 to 0.12230 s). State-conditioned support-point speed, height and pitch quantiles and speed-stratified flat/forefoot/toe region mass are in the machine-readable summary. These distributions changed only slightly on this panel. No independent contact annotations were found in the selected test assets; heuristic contact labels were not scored as ground truth.

Matched native P0 diffusion loss comparison used 16 paired CPU samples with identical masks, timesteps, noise and geometry. Fifteen differences were zero; one was `-2.0757e-6`. Mean paired difference was `-1.30e-7`, maximum absolute difference `2.08e-6`. This measures the loss impact for this sample only, not posterior retraining effects.

## 2. Hard pseudo-reordering

Historical configuration/source search found no enabled setting in inspected P0, J0–J3, or generation run configurations. The CLI is `store_true` (default false); known evaluation invocations explicitly used false. Scheme 1 training calls the native training loss and does not use generation reordering. This is absence of observed exposure in available artifacts, not proof about unrecorded invocations.

A synthetic aligned-local attention test permuted four motion queries while leaving contact keys in original order. Two of four permuted query positions no longer had their original token in the local key window. After restoring output order, max and mean absolute output changes were `0.149935` and `0.053305`. Thus the option changes aligned correspondence when enabled: locality is indexed in current query coordinates while contact keys remain in original token order.

## 3. Ordered contact projection initialization and checkpoint reproducibility

`ordered_state_projection` standalone initialization has weight/bias norms `0/0`. After complete MARDM construction, norms are `7.25089/0`; the parent recursive initializer overwrites the intended zero weight initialization. The S2-B base checkpoint has neither ordered projection key, so loading it leaves that random constructor weight. P0 raw/EMA and J3 raw/EMA deltas contain both keys; weight/bias norms are respectively `7.88250/0.02409`, `7.86202/0.02172`, `7.92816/0.03277`, and `7.89120/0.03152`.

Conditioning key coverage: 23 of 25 keys in base, 14 in P0 delta (with overlap); no conditioning key was absent from both. Eleven frozen conditioning keys are covered by base; they are not random omissions. The geometry attention output weight starts at norm zero in the constructor and is loaded from base at norm `0.41325`.

Two independently seeded MARDM constructions loaded from identical base plus P0 EMA, P0 raw, J3 raw, and J3 EMA had exactly zero output difference in each tested case. Although base-only loading alone is seed-dependent due to the missing ordered projection, the tested P0/J3 deltas overwrite it, so the evaluated complete reconstructions were deterministic.

## 4. Physical tolerance schedule

Historical Scheme 1 J3 uses AdamW (`betas=(0.9, 0.99)`, weight decay `1e-5`), with generator LR `1e-4`, geometry posterior/population and contact prior LRs `1e-5`, and physical tolerance LR `1e-6`. All posterior parameters, including tolerances, require gradients from the first update; there is no tolerance freeze. Every optimizer group is linearly warmed by `min(1, step/75)` immediately before optimizer step. In the inspected new `train_physmard.py`, parameter groups have the same nominal learning rates but no warmup or freeze schedule, so it does not preserve the historical optimizer schedule.

J3 step 0 → 1000 tolerance changes were small. Maximum relative magnitude change was `0.244%` (other pitch mean); each of the nine parameter deltas is in `audit/results/tolerance_schedule.json`. Thus measured calibration drift was not substantial over these 1000 updates. The available repository PDF is a 27-page earlier draft (not the later authoritative manuscript); it treats physical tolerances as calibrated constants and does not give a numeric Scheme 1 joint-training warmup/freeze schedule. A later internal recommendation mentions warmup/freeze but is not an executable schedule.

## 5. Joint objective pathway

On the same actual frozen AE and MARDM/P0/P3 checkpoints, clip `004822` (196 frames), matched geometry and path randomness produced exact agreement between the helper and duplicated inline objective: geometry max difference 0, paths equal, `-C` difference 0, and `D` difference 0. Values were `-C=499.343414` and `D=5.420764`.

Term values and gradient norms by parameter group are in `audit/results/joint_objective_path.json`. In brief, A/B gradients reach the generator (norms `0.0103295` / `0.00098293`) and geometry posterior (`2.08e-7` / `2.63e-8`); `-C` reaches geometry posterior/contact prior/tolerances (`146.458` / `2337.559` / `790.700`); D reaches geometry posterior/population (`129.019` / `736.513`). All helper-versus-duplicate gradient norm differences were exactly zero. No optimizer update was performed. The actual smoke ran on CPU because `nvidia-smi` could not communicate with a driver and PyTorch reported CUDA unavailable/device count zero in this execution container.

## Checkpoint identities and artifacts

Checkpoint paths, SHA-256 values, split hash, and the 128 selected IDs are recorded in `audit/results/checkpoint_panel_manifest.json`. Principal SHA-256 identities: P3 `25d8a73120d5f2ddde2803337bc1755ac56d3a2d0418b63b2b8e550288cd81b7`; MARDM S2-B base `20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57`; P0 `7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5`; AE `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`; J3 step 0 `1acfdd24e3af53c4797aaeeb564d400ca2260e8509175c97cc8ed44c027f8135`; J3 step 1000 `ce046cbc71fde0fdff42ec75d70351298617e8ee23aaaedfdf192926cfdfbbf8`.

Scripts are in `audit/`. Per-motion transition outputs are in `audit/results/transition_per_motion.jsonl` (128 records), paired P0 loss outputs in `audit/results/p0_native_loss_pairs.jsonl` (16 records); summary JSONs and other diagnostic outputs are alongside them. All results are diagnostic and use existing artifacts only.
