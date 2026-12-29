# Stage 6 — Frozen MAR contact-conditioning and propagation audit

## Findings first

The update-2000 generators do distinguish STICK from SLIDE. The direct physical projection is nonzero, and the diffusion MLP changes its predicted clean latent when the noisy input and MAR context are held fixed. The inner DDPM chain preserves a latent difference. After a directly affected token commits, the outer MAR transformer propagates differences into later predictions. The frozen decoder turns these differences into real world-space foot changes in some cases.

The typical physical response is small, varies by source and seed, and is not reliably better in physics-trained B than reconstruction-only A. Large means are outlier-sensitive. The evidence therefore locates no single point where contact information vanishes. It instead shows that a nonzero condition signal becomes a small, variable physical response, while the outer context can redistribute or interact with the local change. This audit does not apportion the broader motion suppression seen in parameter-update experiments between frozen generation and shared-parameter learning.

For raw checkpoints, the per-source median target support-speed change was about **+5–7 mm/s** for STICK→SLIDE and **−5 mm/s** for SLIDE→STICK. Mean responses were much larger because a few motions dominate. B did not show a statistically established selective advantage over A; nonsignificant comparisons are not equivalence tests.

## Experimental integrity and provenance

Branch `research/first-principles-mar-recovery` is based on corrected Stage 4/5 revision `a5a6be92524a93d0c5b3dccc86d330cb2aa8c22d`. The audit uses the capped localized 32-source panel, its exact original source ordering and episodes, two original generation seeds, all four update-2000 raw/EMA checkpoints, and native `model.generate()` with CFG=1, 18 MAR iterations, stochastic 50-step DDPM, and temperature 1. Only the selected foot's contact state changes. Text, geometry, lengths, contact regions, masks, reveal order, and random streams remain matched.

- Panel `/disk2/janine/mardm_historical_optimizer_recovery_2k/controlled_localized_2000_32.npz`, SHA-256 `8a0483ae0b16ae8f07725e218181108bf726e9766e8c2c41729baecac9bd9b73`.
- A checkpoint `/disk2/janine/mardm_historical_optimizer_recovery_2k/A_reconstruction/step_2000.pt`, SHA-256 `edcceb9acfe651519e6861017987a36260c0b2689b7f359372b5b2648e235787`.
- B checkpoint `/disk2/janine/mardm_historical_optimizer_recovery_2k/B_physics/step_2000.pt`, SHA-256 `0158048de51d95c9a592909a78b22dfd97ab3cfdffcdbe8778584d75df0cc0c1`.
- AE SHA-256 `a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79`.
- Mean SHA-256 `b90becd7146f8e4fbc1ff31b5f42fef01de3242556886bb9a704a7ae922b006c`; std SHA-256 `3a56040b9310af9fc575f6229c8b90be97013216d49ef6491fc3b481e6429704`.
- Source panel indices: `0, 2, 3, 5, 9, 10, 29, 42, 48, 63, 67, 72, 91, 96, 121, 128, 131, 134, 140, 155, 157, 182, 183, 202, 216, 244, 250, 251, 252, 253, 254, 255`. Every valid length is stride-4 aligned.
- Four RTX A6000s were used concurrently, one frozen replay per GPU. Each took about 74 s, peaked at 1.80 GB allocated / 2.01 GB reserved. No gradients, optimizer updates, or weight changes were made.

All four replays matched the archived generated world arrays to at most `4.29e-6 m` absolute coordinate error; mean absolute errors were below `8.4e-8 m`. This verifies the paired random draws and that the temporary hooks did not change the native generation result. The run JSONs record each actual device, checkpoint, hashes, parity, runtime, memory and physical projection norm.

Normalization sanity check: the correct convention is `decoded_n = ae.decode(z)`, `decoded = decoded_n * std + mean`, then evaluator recovery from `decoded`; if calling `physical_nll`, pass `decoded_n` because it denormalizes internally. Evaluator world coordinates and likelihood-internal world coordinates agreed exactly in the check. The former double-denormalized path differed by up to 1.74885 m. Stage 6 contact results use saved world arrays and do not call `physical_nll`, so they are independent of that previous Stage 4/5 bug. Root-relative velocity evaluation uses the proper 20 Hz scale.

## Where the condition goes

`models/MARDM.py:197` constructs tokenwise one-hot contact states (both feet, four frames per token) plus geometry. `models/DiffMLPs.py:292` adds `physical_embed(physical_condition)` to the text/MAR and timestep embeddings. `models/MARDM.py:204` handles CFG; with CFG=1 the condition is directly supplied once. `models/MARDM.py:244` implements nested-mask generation.

Every STICK/SLIDE contrast tested is nonzero in the learned projection. Across feet, regions and frame offsets, projected contrast norms range from 0.106–0.234 for raw A, 0.113–0.242 for raw B, 0.063–0.141 for EMA A, and 0.066–0.146 for EMA B. For example, raw left-flat contrast averaged 0.229 in A and 0.238 in B. The projections are not degenerate. The direct plan change averages norm 2.523 before projection; the projected delta at first-round affected tokens averages 0.674 (A raw), 0.699 (B raw), 0.411 (A EMA), and 0.425 (B EMA). The projected context-plus-time magnitude is about 146.7 (raw) and 145.5 (EMA): the plan delta is small relative to this scale, but an embedding norm ratio alone does not establish ineffectiveness.

At inner index 49, paired runs have identical noisy input and MAR context. The predicted-clean latent changes by average affected-token norm 0.126 in both raw arms and 0.074 in both EMA arms. So the MLP uses the contact difference. In raw A, x0 difference norm across the evolving chain grows from 0.308 at index 49 to 0.326 (40), 0.384 (24), 0.409 (12), 0.434 (4), and 0.451 (0); B is nearly identical. Its direction retains moderate alignment to the final affected-token difference (about cosine 0.58–0.60 across these indices). This supports persistence with reshaping, not wholesale sampler attenuation. These are latent norms/cosines, not physical effect sizes.

The MAR transformer itself has no direct contact-plan input. As expected, original and edited MAR hidden states match before any changed latent is committed. In round 0 and round 1, input/context differences are zero. A token still under the mask is reset and regenerated in a later round; its temporary prediction is discarded. Once revealed, the token is committed and not regenerated. From round 2 onward, committed differences enter MAR context and alter subsequent hidden features and predictions. At round 17, average unaffected-token hidden difference is 0.762 (A raw), 0.806 (B raw), 0.989 (A EMA), and 0.602 (B EMA); non-direct DiffMLP outputs also differ. This shows propagation, not whether every propagated change helps.

## Physical effect and direct/indirect hybrid decodes

For each generation pair, the report compares four decodes: original final latent; only directly contact-conditioned token positions replaced by edited-run values; only the remaining edited tokens; and the complete edited latent. These hybrid swaps are diagnostic interventions, not an exact causal decomposition: the direct token can already contain earlier context effects, and decoder interactions are nonlinear. Source is the bootstrap unit; the two seeds are averaged within source. CIs below use 20,000 source resamples.

| Raw arm and edit | Direct-token Δ target support speed | Indirect-token Δ | Full Δ | Full source median Δ |
|---|---:|---:|---:|---:|
| A, SLIDE→STICK (13 sources) | −67.0 mm/s [−162.6, −6.8] | −29.1 [−84.9, +4.5] | −88.5 [−209.3, −8.0] | −4.8 mm/s |
| B, SLIDE→STICK (13) | −46.5 [−108.6, −6.9] | −38.9 [−117.8, +4.7] | −86.2 [−223.2, −7.4] | −5.0 |
| A, STICK→SLIDE (19) | +34.5 [+12.0, +66.6] | +4.9 [+0.9, +9.9] | +38.2 [+13.6, +70.5] | +5.1 |
| B, STICK→SLIDE (19) | +39.5 [+15.5, +71.3] | +2.7 [+0.5, +5.9] | +41.2 [+16.2, +73.7] | +6.9 |

A few outliers inflate means. Direct and indirect contributions can reinforce or cancel by source. The decoder therefore does not erase every useful latent change, but it can distribute a change into root and other body motion. For raw SLIDE→STICK, the full-clip ground-contact coverage change is +0.00006 for A [−0.00114,+0.00114] and −0.00259 for B [−0.00733,+0.00010]. It is not an apparent broad contact-avoidance effect. Full-clip metrics dilute these short interventions and are kept secondary to prescribed target-interval measurements.

![Hybrid direct-token and indirect-token response by root response](results/stage6_hybrid_localization.png)

## Root, relative foot, and collateral response

Support velocity is decomposed in world coordinates as root translation plus `(support point - root translation)`, differenced at 20 Hz. This retains heading-induced motion. The recorded identity residual is numerical zero up to floating-point tolerance.

For raw SLIDE→STICK, signed projection of support-velocity change onto its original direction is −0.111 m/s for A [−0.277,−0.008] and −0.089 for B [−0.233,−0.008]. A's signed root component is −0.0167 [−0.0418,−0.00036] and relative-foot component −0.0946 [−0.2354,−0.0069]. B's root component is −0.00076 [−0.0113,+0.0111], and relative-foot component −0.0887 [−0.2379,−0.0067]. Thus B's aggregate signed reduction mainly comes from relative foot motion; A uses both root and relative-foot changes. Signed projections are not scalar speed differences. For STICK→SLIDE the aggregate signed projections are smaller and less certain even though mean speed increases.

Paired A/B response correlations are high (Spearman 0.833 and 0.978 raw; 0.923 and 0.984 EMA for STICK→SLIDE and SLIDE→STICK). Previously published paired B−A intervals include zero for all four comparisons. For raw STICK→SLIDE, B−A is +3.05 mm/s [−1.48,+8.91]; raw SLIDE→STICK is about +2 mm/s with a wide interval around −32 to +39 mm/s. This does not establish a B advantage and is not an equivalence test.

## Index 67 and panel variability

Panel index 67 is the caption “a person dodges left/right, then performs a kick with the left leg”; left flat-foot SLIDE→STICK, frames 28–31, four frames and three interior edges. The intervention lies within one latent token, so token boundary alignment does not explain it.

For B raw, seed 2026121501 support speeds are 1.86, 2.98, 3.06 → 0.36, 0.93, 1.79 m/s (mean 2.634→1.025). Seed 2026121502 is 0.37, 0.38, 0.12 → 0.26, 0.21, 0.09 (mean 0.290→0.186). Thus one seed supplies most of its average effect. Root speeds in the first seed are about 0.49/0.39/0.31 → 0.63/0.59/0.32 m/s: the reduction mostly comes from relative-foot motion rather than root stopping.

B EMA seed 1 instead rises about 5.09→5.76 m/s, with support height 0.59–1.14 m before and 0.54–1.11 m after. That is an airborne high-speed kick/contact-plan conflict, not planted-foot stabilization. Seed 2 is near 0.1 m/s. Index 255 (walking, toe-tip), 121 (walks then stops, flat STICK→SLIDE), and 72 (toon walking/turning, toe-tip SLIDE→STICK) also show seed/state-dependent behavior; 72 includes a deeply penetrating support. Frame-level selected edges are retained in `stage6_selected_case_edges.csv`.

Across the full panel, raw STICK→SLIDE changes moved in the permitted direction in 18/19 A and 19/19 B sources, with both seeds agreeing in 17/19 each. Raw SLIDE→STICK reduced speed in 11/13 A and 12/13 B sources; both seeds agreed in 7/13 A and 5/13 B. Source-paired response summaries (two seeds averaged inside each source; 20,000 bootstrap draws) are:

| Weight / edit | A mean (median), 95% CI | Expected direction A | B mean (median), 95% CI | Expected direction B |
|---|---:|---:|---:|---:|
| raw STICK→SLIDE | +38.2 (+5.1) mm/s [13.5, 71.1] | 18/19; both 17/19 | +41.2 (+6.9) [16.2, 73.6] | 19/19; both 17/19 |
| raw SLIDE→STICK | −88.5 (−4.8) [−216.0, −7.9] | 11/13; both 7/13 | −86.2 (−5.0) [−223.1, −7.7] | 12/13; both 5/13 |
| EMA STICK→SLIDE | +22.7 (+3.4) [4.9, 48.7] | 18/19; both 14/19 | +20.5 (+2.6) [4.2, 41.9] | 18/19; both 13/19 |
| EMA SLIDE→STICK | −69.2 (−2.0) [−278.1, +75.2] | 10/13; both 8/13 | +20.5 (−1.9) [−10.4, +76.2] | 9/13; both 6/13 |

A slide plan permits movement but does not mandate a nonzero response. The highly skewed means and seed disagreements establish H7 (large source/seed dependence), but do not identify a unique cause such as action class or token order. The paired B−A mean intervals include zero for all four direction/raw-EMA comparisons; this fails to demonstrate a B advantage but is not an equivalence test.

## Answers and decision

| Question | Assessment | Finding |
|---|---|---|
| 1. Distinguishes STICK/SLIDE at projection? | **Demonstrated** | All tested learned state contrasts are nonzero. |
| 2. MLP uses contrast at fixed noisy input/context? | **Demonstrated** | Paired x0 changes are nonzero with identical input/context. |
| 3. Inner sampler preserves or weakens it? | **Supported, incomplete** | Difference persists and grows in norm, with moderate direction reshaping; physical usefulness is not measured by norm. |
| 4. Does MAR discard influential predictions? | **Contradicted after commitment** | Masked temporary predictions are discarded; revealed tokens stay committed. |
| 5. Does the difference spread to later tokens? | **Demonstrated** | Later MAR hidden/output features change after edited latents commit. |
| 6. Does spread help, cancel, or redistribute? | **Supported, incomplete** | Hybrid effects vary by source and interact; both reinforcement and collateral changes occur. |
| 7. Does decoder preserve useful latent changes? | **Supported** | Target speed changes are present; decoder also exposes root/body collateral. |
| 8. Root or relative foot? | **Supported** | B raw SLIDE→STICK aggregate signed response is mostly relative-foot. A uses both. |
| 9. Why does index 67 differ? | **Inconclusive** | One-token kick episode, extreme seed dependence, and EMA airborne heights; no single mechanism identified. |
| 10. Is B better at an intermediate stage? | **Not demonstrated** | Projection, inner sensitivity, outer propagation and final paired response are similar to A. |
| 11. Frozen generation or parameter optimization? | **Inconclusive** | Frozen generation has weak/variable typical effects; it cannot apportion shared-parameter suppression. |
| 12. What prior approach merits reconsideration? | **Supported, not proven** | A MAR-side contact route/dual conditioning is motivated by observed propagation and historical contextual results. |

Historical dual-pathway training reported higher event/timing/laterality measures than direct-only, but used a different architecture/objective and included paired-difference supervision. It is not pooled here and does not isolate which change caused its gain. The smallest next experiment, if selected later, is a frozen-backbone MAR-side projection-only addition against the current direct-only route on these same episodes and seeds, with target response and root/opposite-foot collateral. No such change was implemented or trained here.

The Stage 6 evidence does not justify a production change or full-generator retraining. It motivates that narrow controlled conditioning experiment, but does not establish it will solve broad movement suppression. Stop at Stage 6.

## Reproduction and artifacts

Run from repository root in the MARDM environment; use one command per GPU in parallel when all four A6000s are free:

```bash
PYTHONPATH=. python research/first-principles-mar-recovery/stage6_mar_trace.py --arm A --weight raw --device cuda:0
PYTHONPATH=. python research/first-principles-mar-recovery/stage6_mar_trace.py --arm B --weight raw --device cuda:1
PYTHONPATH=. python research/first-principles-mar-recovery/stage6_mar_trace.py --arm A --weight ema --device cuda:2
PYTHONPATH=. python research/first-principles-mar-recovery/stage6_mar_trace.py --arm B --weight ema --device cuda:3
MPLBACKEND=Agg python research/first-principles-mar-recovery/summarize_stage6.py
```

The trace uses the existing `controlled_contact_generation.py` and native `model.generate()` implementation. It does not replace the sampler. Summary code reuses `evaluate_contact_conditioning.py`. Compact source/round traces, per-source hybrid results, root-relative attribution, selected edge trajectories, paired bootstrap summaries, full-clip contact metrics, and the plot are under `results/`. Full generated arrays and checkpoints stay on the server. Per-round traces are gzip-compressed after summarization; the summarizer reads CSV or `.csv.gz`.
