# PhysMARD — UnderPressure Supervised Contact Posterior Calibration

**Branch:** `research/underpressure-supervised-contact` (branched from `research/fixed-geometry-contact` at `b3a6aa8`)  
**Scope:** Controlled observation-likelihood calibration only — no architectural changes, no MARDM/diffusion training, no new neural networks, no pretrained UnderPressure estimator predictions used as labels.  
**Checkpoints:** `/disk3/jaehoon/underpressure_supervised_20261220/{B_supervised,D_unsupervised}_seed{3407,3408,3409}.pt`  
**Data Audit & Mask Spec:** See [DATA_AUDIT.md](DATA_AUDIT.md), [ANNOTATION_SPEC.md](ANNOTATION_SPEC.md), and [split_manifest.json](split_manifest.json).  
**Unit Tests:** `pytest -q research/underpressure_supervised_contact/test_supervised_loss.py` → **`4 passed`** (exact brute-force `log Z_C` value & gradient agreement `<1e-12`, unconstrained mask `L_sup=0`, impossible mask raises, frozen velocity params unchanged).

---

## 1. Controlled Experimental Design
All arms use deterministic SMPL mean geometry (`C_det_smpl_mean`), uniform initial/transition prior (isolating observation likelihood from temporal planning), **3 matched seeds** (`3407, 3408, 3409`), **`300` Adam steps** (`batch_size=32`, `lr=2e-2`), **6 trainable height/pitch parameters**, and **3 bit-for-bit frozen velocity parameters** (`raw_stick_sd`, `raw_slide_increment`, `raw_free_increment`).
- **A (`A_baseline`):** Existing Config C likelihood parameters, no training.
- **B (`B_supervised`):** Exact partially supervised loss $\mathcal{L}_{\mathrm{sup}} = \log Z - \log Z_C$ using raw measured Moticon plantar pressure masks on train subjects `S1–S5`.
- **C (`C_learned_prior`):** **BLOCKED** — UnderPressure lacks natural-language text captions; captions were **not** fabricated.
- **D (`D_unsupervised`):** Matched unsupervised continuation control minimizing $-\log Z / \text{frame}$ on `S1–S5`.

---

## 2. Held-Out Test Results (`S8, S9, S10` — Mean across 3 Seeds)
Source: `results/experiment_results.json`.  
Level-ground loaded prevalence: **`73.84%`** | Always-loaded majority-class baseline: **`F1 = 0.8495`**.  
*(Compare to the previous train-aligned cache `underpressure_t2m_humanml3d_train_v1.npz`, which had **`95.60%`** loaded prevalence and a trivial always-loaded majority **`F1 = 0.9775`**, explaining the prior-only `LL = 0.9888` artifact.)*

### 2.1 Binary Loading & Regional 3-Class (`unloaded_conf` / `flat` / `anterior_only`)
| Metric | **A — Baseline** | **B — Supervised ($\mathcal{L}_{\mathrm{sup}}$)** | **D — Unsupervised ($-\log Z$)** |
|---|---:|---:|---:|
| **Loading F1** | `0.9012` | `0.9176` | **`0.9213`** |
| **Precision / Recall** | `0.8268 / 0.9904` | `0.8521 / 0.9939` | **`0.8776`** `/ 0.9696` |
| **Balanced Accuracy** | `0.7025` | `0.7535` | **`0.7939`** |
| **Brier Score ↓** | `0.1133` | **`0.0892` (-21.3%)** | `0.0933` |
| **Loading NLL ↓** | `0.3824` | **`0.3019` (-21.1%)** | `0.3678` |
| **Onset / Offset MAE (s) ↓** | `0.219 / 0.276` | `0.136 / 0.213` | **`0.056 / 0.110`** |
| **Regional 3-Class Macro-F1** | `0.6993` | `0.7445` | **`0.7720`** |
| **Per-Class F1 `[UNL, FLAT, ANT]`** | `[0.584, 0.867, 0.647]` | `[0.689, 0.876, 0.668]` | **`[0.740, 0.880, 0.696]`** |
| **Compat Posterior Mass** | `0.7871` | `0.7906` | **`0.8166`** |
| **Switch Rate / trans** | `0.3286` | **`0.2441`** | `0.3014` |
| **Posterior Entropy** | `0.6865` | `0.7821` | `0.5256` |
| **Test All (incl. stairs) F1 / Brier** | `0.8744 / 0.1529` | **`0.8973 / 0.1203`** | `0.8926 / 0.1342` |

### 2.2 Per-Subject Consistency (Level-Ground, `S8`, `S9`, `S10`)
| Subject | F1 (`A / B / D`) | Bal Acc (`A / B / D`) | Brier ↓ (`A / B / D`) |
|---|---|---|---|
| **S8** | `0.9091 / 0.9147 / 0.9219` | `0.7110 / 0.7279 / 0.7816` | `0.1087 /` **`0.0917`** `/ 0.0940` |
| **S9** | `0.9006 / 0.9195 / 0.9194` | `0.7186 / 0.7700 / 0.8075` | `0.1112 /` **`0.0910`** `/ 0.0948` |
| **S10** | `0.8903 / 0.9196 / 0.9223` | `0.6721 / 0.7699 / 0.7950` | `0.1223 /` **`0.0834`** `/ 0.0906` |

Every single held-out subject follows the exact same pattern: **Arm B wins Brier on all 3 subjects**, while **Arm D wins balanced accuracy on all 3 subjects**.

---

## 3. All Nine Physical Likelihood Parameters (Mean across 3 Seeds)
| Parameter | Status in B/D | **A — Baseline** | **B — Supervised** | **D — Unsupervised** |
|---|---|---:|---:|---:|
| `air_height_mean` (m) | Trainable | `0.12732` | **`0.04006`** | `0.07641` |
| `air_height_sd` (m) | Trainable | `0.07865` | `0.03758` | `0.10886` |
| `contact_height_sd` (m) | Trainable | `0.02035` | **`0.03601`** | `0.01084` |
| `flat_pitch_sd` (rad) | Trainable | `0.09412` | `0.13707` | `0.08733` |
| `other_pitch_mean` (rad) | Trainable | `-0.55877` | `-0.63129` | `-0.68900` |
| `other_pitch_sd` (rad) | Trainable | `0.32405` | `0.21603` | `0.32470` |
| `stick_speed_sd` (m/s) | **Frozen** | `0.03279` | `0.03279` | `0.03279` |
| `slide_speed_sd` (m/s) | **Frozen** | `0.20988` | `0.20988` | `0.20988` |
| `free_speed_sd` (m/s) | **Frozen** | `0.63641` | `0.63641` | `0.63641` |

---

## 4. Key Findings & Interpretation
1. **The matched unsupervised control (Arm D) was essential.** Without D, `A → B` (`F1: 0.901 → 0.918`, `bal_acc: 0.703 → 0.754`, `regF1: 0.699 → 0.745`) would be misattributed solely to pressure supervision. In reality, **domain adaptation of height/pitch scales from HumanML3D (`air_mean = 127 mm`) to real UnderPressure Xsens mocap (`40–76 mm`)** explains most of the classification jump.
2. **Supervised calibration (Arm B) substantially improves probability calibration & robustness.** On held-out `S8–S10`, `B_supervised` achieves the **lowest Brier (`0.0892`), lowest NLL (`0.3019`, `-17.9%` vs. D), lowest switch rate (`0.2441`), and best full-dataset (incl. stairs) F1 (`0.8973`) and Brier (`0.1203`)** — consistently across all 3 test subjects.
3. **Why B and D trade off calibration vs. hard-threshold accuracy:** `B` widens `contact_height_sd` (`20.4 → 36.0 mm`) and lowers `air_height_mean` (`127 → 40 mm`) to avoid overconfident penalties on noisy/heel-only/transition frames, whereas `D` sharpens `contact_height_sd` (`10.8 mm`) yielding lower entropy (`0.526` vs. `0.782`) and tighter hard-threshold timing (`onset 0.056s`, `offset 0.110s`) at the cost of worse NLL (`0.3678`).
4. **Identifiability limitations confirmed:**
   - **Heel-only loading (`5.4%` of level-ground frames)** has no dedicated state in PhysMARD's 7-state space (`h = +15.4 ± 19.1 mm`, `pitch = +0.040 ± 0.104 rad`).
   - **Forefoot vs. toe-tip** and **sticking vs. sliding** are not independently identifiable from Moticon regional pressure alone.
   - **Arm C (frozen learned text prior)** is blocked because UnderPressure has no natural-language captions.
5. **Previous `LL = 0.9888` artifact resolved:** The prior HumanML3D train-aligned cache had **`95.60%` loaded prevalence** (trivial majority baseline `F1 = 0.9775`). Real raw UnderPressure has `73.84%` definite-loaded prevalence (majority baseline `F1 = 0.8495`).

## 5. Recommended Next Decision
**Do not blindly replace HumanML3D likelihood parameters with Arm B** (because `air_height_mean` shifts from `127 → 40 mm` due to dataset/skeleton domain shift). Instead:
- Retain **deterministic SMPL mean geometry (`C_det_smpl_mean`)**.
- Use the **measured-pressure calibration findings** (`contact_height_sd` widened to avoid over-sharpening; explicit awareness of the missing `HEEL_ONLY` state) before returning to the **primary open bottleneck identified in the prior diagnostic (`SCI-05`): transition-matrix ($M_{\eta,t}$) error and temporal calibration in the contact prior**.
- Do not claim downstream MARDM diffusion problems are resolved.

## 6. Figures
- [figures/sync_pressure_motion.png](figures/sync_pressure_motion.png) — Synchronized `S8 WalkForwardsNormal` pressure, height, pitch, and posterior probabilities (`A` vs. `B`).
- [figures/confusion_and_calib.png](figures/confusion_and_calib.png) — Held-out `S8–S10` reliability diagram & 3-class regional confusion matrices (`A` vs. `B`).
- [figures/likelihood_calibration.png](figures/likelihood_calibration.png) — Empirical height & pitch distributions vs. fitted Gaussian densities (`A` vs. `B` vs. `D`).

## 7. Reproduction Commands
```bash
cd /home/sogang/jaehoon/MARDM/fixed_geom_wt
pytest -q research/underpressure_supervised_contact/test_supervised_loss.py
python -u research/underpressure_supervised_contact/build_dataset.py
CUDA_VISIBLE_DEVICES=3 python -u research/underpressure_supervised_contact/train_and_eval.py
```
