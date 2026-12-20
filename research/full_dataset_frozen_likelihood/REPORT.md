# PhysMARD — Full-Dataset Training with Frozen Physical Likelihood (Arm C)

**Branch / Worktree:** `research/full-dataset-frozen-likelihood` (`/home/sogang/jaehoon/MARDM/full_dataset_frozen_wt`, branched from `research/full-dataset-contact-training` at `5188e57`)  
**Seed:** `3407` (isolated on **GPU 1**; `0%` prior util, `33.7 GB` free).  
**Intervention:** Exact bitwise freezing of all **9 raw physical likelihood parameters** copied from `A_stage1_3407.pt` (`max_diff = 0.0e+00`, excluded from optimizer, verified bitwise unchanged after every epoch of both stages).  
**Training Wall Time:** `6m 34s` (Stage I: early-stopped ep `12 / 7,056` steps, best ep `8`, `val = -657.20 / -4.7057/f`; Stage II: early-stopped ep `6 / 3,528` steps, best ep `3`, `val = 35.94 / 0.2574/f`).

---

## 1. Main A / B / C Comparison (`seed 3407`)

| Metric | **A: 512 motions** | **B: Full learned lik** | **C: Full frozen lik** |
|---|---:|---:|---:|
| **Common-teacher text advantage (`nats/seq`)** | `+8.76` | **`+16.39`** | **`+16.32`** (`99.6%` retained!) |
| **Own-teacher text advantage (`nats/seq`)** | `+8.76` | `+28.38` | **`+14.58`** (`+66.4%` vs A) |
| **Own-teacher `KL_π` / `KL_M/t` / `KL_total`** | `0.956 / 0.198 / 28.40` | `1.120 / 0.349 / 49.52` | **`0.803 / 0.195 / 27.81`** |
| **Own-teacher marginal TV ↓** | `0.467` | `0.604` | **`0.441`** (BEST) |
| **Common-teacher marginal TV ↓** | `0.467` | `0.625` | **`0.451`** (BEST) |
| **UnderPressure loading F1** (`uniform7`) | **`0.9266`** | `0.9135` | **`0.9266`** (exact parity) |
| **UnderPressure regional macro-F1** | **`0.7428`** | `0.6480` | **`0.7428`** (exact parity) |
| **UnderPressure NLL ↓** | **`0.2803`** | `0.3854` | **`0.2803`** (exact parity) |
| **Short 3-cat episodes (`≤3f`)** | `55.6%` | **`42.5%`** | `60.6%` (persists) |
| **Short binary episodes (`≤3f`)** | **`23.5%`** | `27.7%` | `26.9%` (persists) |
| **Laterality response (`L − R`)** | `-0.0051` | `+0.0020` | `-0.0024` (near zero) |
| **Stop temporal shift (`end − start`)** | `-0.0862` | `-0.0391` | `-0.0369` (weak) |

*(Dataset note: same 18,810 train / 56,290 pairs / 1,134 val / 3,516 test manifest as B; 4,570 excluded vertical-foot train entries left unmodified per controlled protocol.)*

---

## 2. Posterior Physical Consistency (Held-Out HumanML3D, Learned-Prior Posterior)

| Metric | **A: 512 motions** | **B: Full learned lik** | **C: Full frozen lik** |
|---|---:|---:|---:|
| **`STICK / SLIDE / FREE` occupancy** | `0.743 / 0.068 / 0.189` | `0.404 / 0.366 / 0.230` | **`0.748 / 0.066 / 0.186`** |
| **Weighted mean `STICK` / `SLIDE` speed (cm/s)** | `1.76 / 20.43` | `0.48 / 3.74` | **`1.77 / 22.04`** |
| **`STICK` > `5 / 10 / 20 cm/s`** | `8.22% / 0.81% / 0.0%` | `0.0% / 0.0% / 0.0%` | `8.27% / 0.69% / 0.0%` |
| **Grounded `SLIDE < 2 cm/s` ↓** | `1.35%` | **`32.34%` (collapsed)** | **`0.35%`** (`92×` cleaner than B!) |
| **Grounded region-change freq** | `5.37%` | `3.58%` | `4.99%` |
| **5-frame `STICK` acc / net disp (cm)** | `0.38 / 0.29` | `0.11 / 0.08` | `0.38 / 0.29` |
| **Coord perturbation `γ` TV (`1 / 2 / 5 mm`) ↓** | `0.0715 / 0.1420 / 0.5940` | **`0.3587`** `/ 0.4088 / 0.5453` | **`0.0568 / 0.1334 / 0.5548`** |

**Freezing the likelihood completely prevents B's catastrophic velocity-variance collapse and `1 mm` hypersensitivity (`0.3587 → 0.0568`, `6.3×` more robust).**

---

## 3. Matched-Budget vs. Best-Validation Check
Arm C's best Stage II validation checkpoint occurred at **epoch 3 (`step 1,764`, `val = 35.94`)**, which is identical to Arm B's best Stage II epoch (`ep 3`, `step 1,764`). Common-teacher metrics at `C_frozen_stage2_ep3_3407.pt`:
- `KL_π = 0.902`, `KL_M/t = 0.831`, `text_advantage = +16.32`, `marginal_tv = 0.451`.

---

## 4. Answers to the 7 Research Questions
1. **Does full-dataset training improve the prior when likelihood is fixed?** **Yes** on text conditioning (`+8.76 → +16.32` common teacher, `+14.58` own teacher) and prior-to-posterior fit (`KL_π: 0.956 → 0.803`, `KL_M/t: 0.198 → 0.195`, `own_tv: 0.467 → 0.441`).
2. **How much of B's text-conditioning improvement survives?** **`99.6%`** on the common 512 teacher (`+16.32` vs `+16.39`).
3. **Does freezing the likelihood prevent the shift from sticking toward sliding?** **Yes completely:** `STICK/SLIDE` occupancy restores to `0.748 / 0.066` (vs B's `0.404 / 0.366`), and grounded `SLIDE < 2 cm/s` drops **`32.34% → 0.35%`**.
4. **Does the learned prior produce more physically coherent posterior targets?** Slightly: `SLIDE < 2 cm/s` drops `1.35% → 0.35%`, region-change freq `5.37% → 4.99%`, `1 mm` perturbation TV `0.0715 → 0.0568`, `STICK > 10 cm/s` `0.81% → 0.69%`.
5. **Does prior-to-posterior agreement improve?** **Yes:** `own_tv` drops **`0.467 → 0.441`** (vs B's regression to `0.604`), and `KL_total` drops `28.40 → 27.81` (`49.52` in B).
6. **Does laterality responsiveness remain near zero despite adequate coverage?** **Yes:** `-0.0024` despite `20,644` explicit laterality training pairs.
7. **Does temporal fragmentation persist?** **Yes:** short 3-cat episodes `60.6%` (vs A's `55.6%`), short binary episodes `26.9%` (vs A's `23.5%`).

---

## 5. Verdict
# **`PARTIAL`**
Freezing the 9 physical likelihood parameters during full-dataset training **cleanly solves** the Stage I velocity-variance collapse (`SCI-09`: `SLD_lt2: 32.34% → 0.35%`, `1 mm` perturbation TV `0.3587 → 0.0568`, exact UnderPressure parity), **retains `99.6%` of the common-teacher text-conditioning gain (`+16.32`)**, and **improves** prior-to-posterior agreement (`own_tv: 0.467 → 0.441`).  
However, **three core prior limitations remain unresolved** under the current architecture and objective even at full HumanML3D scale: (a) **near-zero laterality responsiveness (`-0.0024`)**, (b) **short-episode fragmentation (`60.6%` 3-cat / `26.9%` binary `≤3f`)**, and (c) **weak temporal stop shifting (`-0.0369`)**.

## 6. Artifacts & Reproduction Commands
- Curves: [figures/curves_C_vs_B.png](figures/curves_C_vs_B.png)
- Checkpoints & SHA-256: [TRAINING_CONFIG.json](TRAINING_CONFIG.json)
- Results & logs: [SUMMARY.json](SUMMARY.json), [train_log_seed3407.json](train_log_seed3407.json)
```bash
cd /home/sogang/jaehoon/MARDM/full_dataset_frozen_wt
CUDA_VISIBLE_DEVICES=1 python -u research/full_dataset_frozen_likelihood/train_frozen.py --seed 3407
CUDA_VISIBLE_DEVICES=1 python -u research/full_dataset_frozen_likelihood/eval_abc.py
```
