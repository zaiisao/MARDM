# PhysMARD — Corrected Contact Prior Evaluation and Failure Localization

**Branch / Worktree:** `research/contact-prior-corrected-diagnostics` (`/home/sogang/jaehoon/MARDM/contact_prior_diag_wt`, from `research/full-dataset-frozen-likelihood` at `712f9bb`)  
**Scope:** Frozen-checkpoint diagnostic only — zero retraining, zero parameter/architecture/dataset changes.  
**Primary Model:** **Arm C** (`C_frozen_stage{1,2}_best_3407.pt`). **Controls:** **A** (512-motion baseline), **B** (full-dataset learned likelihood), all seed `3407`.

---

## 1. Audited Evaluation Defects & Corrected Comparisons (`EB-01`–`EB-05`)

See [EVALUATION_BUGS.md](EVALUATION_BUGS.md) and [METRIC_DEFINITIONS.md](METRIC_DEFINITIONS.md).  
- **Previous `roll(2)` derangement contamination:** **`3.70%`** same canonical source, **`2.78%`** same caption ID. Replaced by strict source-disjoint & caption-disjoint derangement (`n = 567` canonical validation sources).
- **Exact transition classification:** Replaced destination-state parity with production `classify_contact_transitions`.
- **Exact bilateral pairing:** Explicitly paired `(canonical_source_id, mirror_flag, cap_id, start_f, end_f)`.

| Model | Verified Deranged Text Adv | Node Marginal TV ↓ | Exact Prior `STICK / SLIDE / FREE` | Bilateral `Alt / Sync` | Prior `phys_3 ≤3f` (ep) | Prior `reg_3 ≤3f` (ep) | Prior `bin ≤3f` (ep) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: 512 motions** | `+9.06` | **`0.470`** | `0.753 / 0.092 / 0.155` | `0.165 / 0.835` | `63.7%` | **`55.5%`** | **`23.3%`** |
| **B: Full learned lik** | **`+24.86`** | `0.660` | `0.388 / 0.379 / 0.233` | `0.201 / 0.799` | **`41.3%`** | **`44.0%`** | `24.7%` |
| **C: Full frozen lik** | **`+12.31`** | **`0.476`** | **`0.768 / 0.054 / 0.178`** | `0.157 / 0.843` | **`46.4%`** | `64.6%` | `27.4%` |

**Paired source-level bootstrap 95% CIs (`n = 567` canonical sources):**
- `C − A` text advantage: **`+3.2546`** `[+1.9113, +4.4635]` (statistically significant!)
- `C − B` text advantage: **`-12.5444`** `[-14.7427, -10.4010]`
- `C − A` marginal TV: `+0.0060` `[-0.0023, +0.0146]` (statistically indistinguishable)
- `C − B` marginal TV: **`-0.1846`** `[-0.1988, -0.1713]` (massive improvement over B!)

> **Major correction (`EB-01`):** In the previous report, `GROUP_3` measured **support regions** (`air/flat/anterior`), NOT **physical states** (`air/stick/slide`). When measured properly, Arm C **reduced** physical (`air/stick/slide`) short-episode prevalence from **`63.7% → 46.4%` (`-17.3 pts`)** vs. Arm A!

---

## 2. Laterality Failure Localization (`LATERALITY_AUDIT.json`)

### 2.1 Full-Dataset Caption Coverage (All Captions)
- **Train:** `ambiguous_other = 1,252`, **`kick = 682`**, **`step = 519`**, `raise_leg = 201`, `hop = 122`, **`single_leg_balance = 12`**, **`supporting_leg = 2`**.
- **Val:** `ambiguous_other = 72`, `step = 28`, **`kick = 24`**, `raise_leg = 10`, `supporting_leg = 2`, **`single_leg_balance = 0`**.

**The previously tested phrase `"balances on left/right leg"` appears only `12` times in the entire 56,290-pair HumanML3D training set (`0.02%`, `0` in val)!**

### 2.2 Frozen Posterior Target Responsiveness (`C_stage1`, Val Examples)
- **`kick` (`n = 24` / checked `12` pairs):** instructed **`0.558`**, contralateral **`0.912`**, **`diff = -0.353`** (strong, clean supervision!).
- `ambiguous_other` (`n = 16`): `0.832` vs `0.922`, `diff = -0.090`.
- `step` (`n = 8`): `0.544` vs `0.546`, `diff = -0.002`.

### 2.3 Single-Input Counterfactual Swaps (`C_stage2`)
| Prompt Pair | `text_swap` `|Δgr|` | `side_emb_swap` `|Δgr|` | `geom_side_swap` `|Δgr|` |
|---|---:|---:|---:|
| **`balance`** (12 train pairs!) | `0.0041` | **`0.0327`** (`8×` larger) | `0.0021` |
| **`stand_one`** (`"stands on L/R foot"`) | **`0.0602`** | `0.0342` | `0.0024` |
| **`lift`** (`"lifts L/R leg"`) | **`0.0302`** | `0.0213` | `0.0013` |
| **`kick`** (`"kicks with L/R foot"`) | `0.0149` | `0.0204` | `0.0011` |

**Diagnosis:** The model uses **both** `side_embedding` and linguistic laterality when phrasing is in-distribution (`stand_one: 6.0%`, `lift: 3.0%`). Near-zero response on `"balances on left/right leg"` (`0.4%`) is primarily **severe prompt sparsity (`12 / 56,290`)** in HumanML3D!

---

## 3. Temporal Fragmentation, Hazards, Oracle & Markov Projection

### 3.1 Episode-Count-Weighted vs. Frame-Weighted Short Episodes (`C_full_frozen`)
| Representation | Prior `med` (unc) | Prior `ep ≤3f` | **Prior `frame ≤3f`** | Post `med` (unc) | Post `ep ≤3f` | **Post `frame ≤3f`** | Prior / Post `sw` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`7state`** | `1.0f` (`1.0f`) | `73.3%` | `11.6%` | `1.0f` (`1.0f`) | `69.7%` | `10.6%` | `0.119 / 0.110` |
| **`region_3`** | `1.0f` (`1.0f`) | `64.6%` | `7.2%` | `2.0f` (`1.0f`) | `56.6%` | `5.5%` | `0.081 / 0.070` |
| **`physical_3`** | **`4.0f` (`3.0f`)** | **`46.4%`** | **`5.6%`** | **`4.0f` (`3.0f`)** | **`45.5%`** | **`5.7%`** | **`0.065 / 0.066`** |
| **`binary`** | `10.0f` (`6.0f`) | `27.4%` | **`1.6%`** | `12.0f` (`7.0f`) | `19.2%` | **`1.3%`** | **`0.026 / 0.025`** |
| **`transition_3`** | `2.0f` (`2.0f`) | `58.5%` | `7.7%` | `3.0f` (`2.0f`) | `54.1%` | `6.8%` | `0.082 / 0.080` |

**Key finding:** Physical (`air/stick/slide`) fragmentation is **NOT excessive relative to the posterior** — Arm C's prior matches its own posterior on median (`4.0f` vs `4.0f`), switch rate (`0.065` vs `0.066`), episode-weighted `≤3f` (`46.4%` vs `45.5%`), **and** frame-weighted `≤3f` (`5.6%` vs `5.7%`). Binary short episodes occupy only **`1.6%`** of total motion frames (`1.3%` in posterior).

### 3.2 Oracle Substitution (`C_full_frozen`, `oo_max_node_err = 9.8e-4`, `fallback = 21.0%`)
| Arm | Node TV ↓ | `binary ≤3f` (ep) | `physical_3 ≤3f` (ep) | `region_3 ≤3f` (ep) |
|---|---:|---:|---:|---:|
| **LL** | `0.5058` | `27.4%` | `46.4%` | `64.6%` |
| **OL** | `0.4193` | `27.9%` | `46.3%` | `64.6%` |
| **LO** | **`0.0307`** | **`20.7%`** | `46.6%` | `57.7%` |
| **OO** | `0.0000` | `19.2%` | `45.5%` | `56.6%` |

### 3.3 First-Order Markov Projection of Heterogeneous Posterior Mixtures (`MARKOV_PROJECTION_AUDIT.json`)
| Action (`T = 80`) | `n` | Mixture `bin ≤3f` → **Projected `bin ≤3f`** | Mixture `phys ≤3f` → **Projected `phys ≤3f`** |
|---|---:|---:|---:|
| `stand` | `24` | `11.9% → 8.3%` (`-3.6 pts`) | `46.5% → 36.1%` |
| `walk` | `24` | `24.4% → 27.1%` (`+2.7 pts`) | `48.6% → 48.1%` |
| **`jump`** | `24` | **`24.9% → 39.3%` (`+14.4 pts`!)** | `65.1% → 66.0%` |
| **`run`** | `14` | **`22.5% → 35.1%` (`+12.6 pts`!)** | `61.3% → 63.2%` |

**Even with ZERO neural-network error**, projecting heterogeneous `jump` and `run` posterior chains into a single first-order Markov chain generates **`+12.6` to `+14.4` percentage points** of extra short binary episodes!

---

## 4. Temporal Language Conditioning (`TEMPORAL_PROMPTS.json`)
- **Action-category separation is sensible:** `stand` (`mean_gr = 0.998`, `sim_air = 0.0000`) vs `walk` (`0.717`, `0.0825`) vs `jump_repeat` (`0.847`, `0.0278`) vs `jump_once` (`0.960`, `0.0036` — a single brief jump in 5s really is mostly grounded!).
- **Reversed temporal action-order blindness originates in frozen CLIP ViT-B/32:**
  - `walk_then_run` vs `run_then_walk`: **`clip_cos = 0.9911`**, `gr_L_L1 = 0.0356`
  - `walk_then_stop` vs `stand_then_walk`: **`clip_cos = 0.9532`**, `gr_L_L1 = 0.0169`

See [figures/temporal_prompt_trajectories.png](figures/temporal_prompt_trajectories.png) and [figures/exit_hazards_C.png](figures/exit_hazards_C.png).

---

## 5. Offline Artifacts
- Server artifact: `/disk3/jaehoon/contact_prior_diag_20261221/diag_subset_C_seed3407.npz` (`4.32 MB`, SHA-256 recorded in [artifacts/ARTIFACT_MANIFEST.json](artifacts/ARTIFACT_MANIFEST.json)).
- JSON diagnostics: `SUMMARY.json`, `DURATION_AUDIT.json`, `ORACLE_COMPARISON.json`, `MARKOV_PROJECTION_AUDIT.json`, `LATERALITY_AUDIT.json`, `TEMPORAL_PROMPTS.json`.

---

## 6. Answers to Required Questions & Recommended Next Steps
1. **Does the posterior contain adequate laterality info?** **Yes** on in-distribution actions (`kick`: `-0.353`).
2. **Does the prior fail to use it?** **Partially:** responds to `"stands on L/R foot"` (`6.0%`) and `"lifts L/R leg"` (`3.0%`), but ignores rare `"balances on L/R leg"` (`0.4%`, only `12` train pairs).
3. **Is physical sticking/sliding fragmentation excessive?** **No** relative to the posterior (`46.4%` vs `45.5%` ep, `5.6%` vs `5.7%` frame, median `4.0f` vs `4.0f`). The earlier alarm was caused by `EB-01` conflating support regions with physical states.
4. **How much binary fragmentation is prior error vs. Markov projection?** Both contribute: `LL → LO` closes `27.4% → 20.7%` (`-6.7 pts`), while pure first-order Markov projection adds **`+12.6` to `+14.4 pts`** on dynamic heterogeneous actions (`run`, `jump`).
5. **Does temporal action-order conditioning fail?** **Yes — rooted directly in frozen CLIP ViT-B/32** (`clip_cos = 0.9532` and `0.9911` for reversed orders!).
6. **Necessity before downstream diffusion integration:** No semi-Markov rewrite is justified solely by `physical_3` duration stats. The **smallest justified next intervention** before scaling further is either (a) testing downstream MARDM conditioning with **Arm C** (`own_tv = 0.441`, `SLD_lt2 = 0.35%`) as-is, or (b) improving linguistic temporal/laterality representation only if targeted prompt following is required in downstream generation.
