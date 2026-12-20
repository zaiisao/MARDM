# PhysMARD — Full-Dataset Standalone Contact Model Training

**Branch:** `research/full-dataset-contact-training` (isolated worktree from `research/region-balanced-contact-training` at `fae44fe`)  
**Model:** Config A — original categorical `ContactMarkovPrior` + deterministic SMPL mean geometry + 9 learnable likelihood parameters (zero architectural modifications).  
**GPU / Isolation:** `CUDA_VISIBLE_DEVICES=2` (unoccupied NVIDIA RTX A6000; Codex worktrees/GPUs untouched).  
**Seed Completed:** `3407` (Stage I: 19 epochs / `11,172` steps, best ep 15; Stage II: 6 epochs / `3,528` steps, best ep 3; total wall time `29m 9s`).

---

## 1. Full HumanML3D Dataset Coverage (`DATA_MANIFEST.json`)

| Partition | Usable / Total IDs | Original / Mirrored | Caption Pairs | Seg / Lat Pairs | Valid Frames | Hours (20 fps) | Max Len |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train** | **`18,810 / 23,384`** (`36.7×` vs 512) | `9,405 / 9,405` | **`56,290`** (`110×` vs 512) | `1,918 / 20,644` | `2,631,870` | **`36.55 h`** | `469` |
| **Val** | `1,134 / 1,460` | `567 / 567` | `3,388` | `120 / 1,214` | `159,728` | `2.22 h` | `199` |
| **Test** | `3,516 / 4,384` | `1,758 / 1,758` | `10,524` | `404 / 3,906` | `492,260` | `6.84 h` | `281` |

- `45,590` unique captions encoded once with frozen CLIP ViT-B/32 (`caption_embs.pt`).
- Strict source-ID disjointness verified across train/val/test (mirrored `M*` entries grouped with originals).
- Non-zero `start#end` timestamps sliced to exact frame segments (`1,918` train pairs; `nan#nan` guarded).

---

## 2. Stage I Physical Likelihood Collapse at Full Scale

| Parameter | **512-Motion Baseline (`400` steps)** | **Full HumanML3D (`11,172` steps)** | Ratio |
|---|---:|---:|---:|
| `air_height_mean` (m) | `0.12672` | `0.18538` | `1.46×` |
| `air_height_sd` (m) | `0.07806` | `0.24226` | `3.10×` |
| `contact_height_sd` (m) | `0.02029` | **`0.01281`** | `0.63×` |
| `flat_pitch_sd` (rad) | `0.09402` | `0.06981` | `0.74×` |
| `other_pitch_mean` (rad) | `-0.56346` | `-0.47506` | `0.84×` |
| `other_pitch_sd` (rad) | `0.32256` | `0.33167` | `1.03×` |
| **`stick_speed_sd` (m/s)** | **`0.03264`** (`3.26 cm/s`) | **`0.00429` (`0.43 cm/s`)** | **`0.13×` (7.6× collapse!)** |
| **`slide_speed_sd` (m/s)** | **`0.20922`** (`20.9 cm/s`) | **`0.03449` (`3.45 cm/s`)** | **`0.16×` (6.1× collapse!)** |
| `free_speed_sd` (m/s) | `0.63808` | `1.14812` | `1.80×` |

**Crucial insight:** Full-dataset unsupervised Stage I fitting drives `slide_speed_sd` (`3.45 cm/s`) all the way down to what `stick_speed_sd` (`3.26 cm/s`) was in the 512-motion baseline! Because static frames in HumanML3D reward ultra-tight zero-velocity Gaussians, planted feet get reassigned to `SLIDE` (occupancy jumps `10.6% → 41.5%`).

---

## 3. Side-by-Side Comparison: Full Dataset vs. 512-Motion Baseline (`seed 3407`)

### 3.1 Held-Out Prior Evaluation (Full `val.txt`: `1,134` motions / `2,268` feet)

| Metric | **512-Motion (`base_512_s2`)** | **Full Dataset (`full_s2`, own teacher)** | **Full Dataset (`full_s2`, common 512 teacher)** |
|---|---:|---:|---:|
| **`KL_π` (per seq)** | `0.956` | `1.120` | `1.131` |
| **`KL_M` (per trans)** | `0.198` | `0.349` | `1.120` |
| **`KL_total` (per seq)** | `28.40` | `49.52` | `156.47` |
| **Deranged-Text Advantage (`nats/seq`)** | **`+8.76`** | **`+28.38` (`3.24×`!)** | **`+16.39` (`1.87×`!)** |
| **Node Marginal TV** | `0.467` | `0.604` | `0.625` |
| **Switch Rate** | `0.090` | `0.160` | — |
| **Grounded / STICK / SLIDE / FREE** | `0.896 / 0.778 / 0.106 / 0.116` | `0.839 /` **`0.406 / 0.415`** `/ 0.179` | — |
| **Bilateral Alt / Sync** | `0.168 / 0.832` | `0.234 / 0.766` | — |
| **7-State Episode Med / Short≤3f** | `1.0 f / 64.2%` | **`2.0 f / 60.1%`** | — |
| **3-Cat Episode Med / Short≤3f** | `2.0 f / 55.6%` | **`5.0 f / 42.5%`** | — |
| **Binary Episode Med / Short≤3f** | **`13.0 f / 23.5%`** | `9.0 f / 27.7%` | — |

### 3.2 Controlled Prompt Responsiveness (`L - R` Grounded Diff)
| Prompt Contrast | **512-Motion Baseline** | **Full Dataset (`full_s2`)** |
|---|---:|---:|
| **Laterality (`left leg` − `right leg`, `L − R`)** | `-0.0051` (wrong sign) | **`+0.0020`** (right sign, still near zero) |
| **Stop temporal shift (`end − start`)** | `-0.0862` | `-0.0391` |

### 3.3 Independent Retargeted UnderPressure Test (Evaluation-Only, `605` Level-Ground Windows, `37` Seqs)
| Metric (`uniform7` prior) | **512-Motion (`base_512_s1`)** | **Full Dataset (`full_s1`)** | Change |
|---|---:|---:|---:|
| **Binary F1** | **`0.9266`** | `0.9135` | `-0.0131` |
| **Balanced Accuracy** | `0.7915` | **`0.7968`** | `+0.0053` |
| **Precision / Recall** | `0.8733 / 0.9868` | **`0.8835`** `/ 0.9456` | `+0.010 / -0.041` |
| **Brier Score ↓** | **`0.0805`** | `0.0941` | `+0.0136` (+16.9%) |
| **NLL ↓** | **`0.2803`** | `0.3854` | `+0.1051` (+37.5%) |
| **Regional Macro-F1** | **`0.7428`** | `0.6480` | **`-0.0948`** |
| **Compatible Mass** | **`0.7917`** | `0.7037` | **`-0.0880`** |
| **STICK / SLIDE Fraction** | **`0.4499 / 0.1038`** | `0.2780 / 0.2119` | **-17.2 pts / +10.8 pts** |

---

## 4. Answers to Central Research Questions
**How much of the apparent contact prior failure survives full-dataset training?**

- **Substantially IMPROVED by scale:**
  1. **Text-conditioning sensitivity:** jumps **`+8.76 → +28.38` nats/seq (`3.24×`)** against own teacher, and **`+8.76 → +16.39` (`1.87×`)** even on the **common 512 teacher**.
  2. **3-category & 7-state episode coherence:** 3-cat median duration improves `2.0 f → 5.0 f` (`short≤3`: `55.6% → 42.5%`); 7-state median improves `1.0 f → 2.0 f` (`short≤3`: `64.2% → 60.1%`).
- **SURVIVES (or WORSENS) under full-dataset training:**
  1. **Near-zero laterality responsiveness:** flips sign from `-0.0051` to `+0.0020`, but remains practically zero (`0.2%` grounded difference).
  2. **Weak temporal stop shifting:** `-0.0862 → -0.0391`.
  3. **Short binary episodes:** median `13.0 f → 9.0 f` (`short≤3`: `23.5% → 27.7%`).
  4. **Prior-to-posterior disagreement:** `node_marginal_tv` worsens `0.467 → 0.604` (`KL_M/t: 0.198 → 0.349`).
  5. **NEW CRITICAL FINDING — Unsupervised Stage I likelihood collapse (`SCI-09`):** full-dataset unsupervised fitting drives `stick_speed_sd` down **7.6×** (`3.26 → 0.43 cm/s`) and `slide_speed_sd` down **6.1×** (`20.9 → 3.45 cm/s`), degrading real UnderPressure regional F1 (`0.7428 → 0.6480`), NLL (`0.2803 → 0.3854`), and halving `STICK` occupancy (`0.4499 → 0.2780`).

## 5. Artifacts & Reproducibility
- Curves plot: [figures/curves_seed3407.png](figures/curves_seed3407.png)
- Checkpoints & SHA-256 hashes: [TRAINING_CONFIG.json](TRAINING_CONFIG.json)
- Raw logs & summaries: [train_log_seed3407.json](train_log_seed3407.json), [SUMMARY_seed3407.json](SUMMARY_seed3407.json)

```bash
cd /home/sogang/jaehoon/MARDM/full_dataset_contact_wt
CUDA_VISIBLE_DEVICES=2 python -u research/full_dataset_contact_training/build_full_dataset.py
CUDA_VISIBLE_DEVICES=2 python -u research/full_dataset_contact_training/train_full.py --seed 3407
CUDA_VISIBLE_DEVICES=2 python -u research/full_dataset_contact_training/eval_compare.py --seed 3407
```

## 6. Recommended Next Decision
**Do NOT run seeds `3408`/`3409` or initiate MARDM integration with collapsed Stage I velocity scales (`stick_speed_sd = 0.43 cm/s`).** Before further scaling or architectural edits, address the **unsupervised Stage I velocity-variance collapse** (e.g., physically grounded variance floors / frozen likelihood scales during full-dataset Stage I fitting) so that full-dataset training gains in text conditioning (`3.24×`) are paired with physically valid posterior targets.
