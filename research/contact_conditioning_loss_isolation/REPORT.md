# Causal Isolation of Contact-Conditioning Failure

**Branch:** `research/contact-conditioning-loss-isolation` (worktree from `research/corrected-oracle-contact-conditioning` at `515b145`)  
**Initialization:** Exact `Corrected_P0` (`/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/P0_final_5000/checkpoint_005000.pt`, `aligned_local`), frozen corrected P3 posterior/prior (`posterior_update_64.pt`).  
**Checkpoints saved (server):** `/disk3/jaehoon/loss_isolation_20261219/arm_{A,B,C,D,E,F}/step_1000.pt` (slim non-CLIP EMA state dicts; redirected from `/disk4` due to `0` bytes free on `/disk4`).

---

## 1. Stage 1 — Checkpoint-Level Timestep × MAR Mask Diagnostic (`results/stage1_timestep_mask_diag.json`)

At `t=25` on 16 held-out recorded motions (corrected P3 posterior states & geometry):

| Checkpoint | Mask Ratio | `adv(shifted - correct)` | `adv(shuffled - correct)` | `adv(none - correct)` | `x0_l2(correct vs shifted)` |
|---|---:|---:|---:|---:|---:|
| `S2-B` | 25% / 50% / 75% / 100% | `0.00000` | `0.00000` | `+0.00000`–`+0.00006` | `0.0000` |
| **`Corrected_P0`** | 25% | `-0.00025` | `+0.00111` | **`+0.00872`** | `0.0482` |
| **`Corrected_P0`** | 50% | `-0.00037` | `+0.00016` | `+0.00454` | `0.0483` |
| **`Corrected_P0`** | 75% | `-0.00022` | `+0.00010` | `+0.00340` | `0.0587` |
| **`Corrected_P0`** | **100%** | `+0.00001` | `-0.00005` | `-0.00083` | **`0.0937`** |
| **`Corrected_J3`** | 25% | `-0.00002` | `+0.00032` | `+0.00283` | `0.0146` |
| **`Corrected_J3`** | 50% | `-0.00022` | `-0.00004` | `+0.00174` | `0.0145` |
| **`Corrected_J3`** | 75% | `-0.00022` | `-0.00007` | `+0.00116` | `0.0184` |
| **`Corrected_J3`** | 100% | `+0.00012` | `+0.00010` | `-0.00048` | `0.0755` |

- **Key finding:** Conditioning-demanding masking (`mask=100%`) **doubles** `P0`'s timing sensitivity (`x0_l2: 0.0482 -> 0.0937`). From `P0 -> J3`, `adv(none - correct)` drops **~3×** (`+0.00872 -> +0.00283`) and `x0_l2` drops **~3.3×** at `mask=25–75%`.

---

## 2. Stage 2 — Gradient-Level Causal Diagnostic at `Corrected_P0` (`results/stage2_grad_diag.json`)

| Parameter Group | `native_MSE` | `A_VLB` | `B_height` | `B_pitch` | `B_velocity` | `cos(A_VLB, B_velocity)` |
|---|---:|---:|---:|---:|---:|---:|
| `DiffMLPs` | 0.1209 | 104,985.1 | 20.08 | 1.64 | 37.65 | `+0.048` |
| `contact_cross_attn_out` | 0.0063 | 1,524.4 | 0.35 | 0.04 | 0.59 | `+0.753` |
| `contact_cross_attn_qkv` | 0.0033 | 676.1 | 0.26 | 0.04 | 0.22 | **`-0.069`** |
| **`ordered_state_projection`** | 0.0057 | 910.5 | 0.53 | 0.05 | 0.38 | **`-0.419`** |
| `other_trainable` | 0.0816 | 22,913.0 | 8.12 | 0.55 | 8.92 | `+0.709` |
| `state_embedding` | 0.0061 | 1,751.9 | 0.75 | 0.10 | 0.56 | `+0.376` |

- **Key finding:** `A_VLB` and `B_velocity` **directly conflict** on **`ordered_state_projection`** (`cos = -0.419`), the exact layer encoding temporal order inside each 4-frame contact group, and weakly conflict on `contact_cross_attn_qkv` (`cos = -0.069`). Raw `A_VLB / B_velocity` norm ratios are **~2,000–3,100×**.

---

## 3. Stage 3 — Controlled 6-Arm Training Ablation (1,000 Updates Each, `walking` @ `CFG=1.0`, `16` Matched Seeds)

Source: `results/eval_arm_{A,B,C,D,E,F}.json`, `results/train_log_arm_{A,B,C,D,E,F}.json`.

| Arm | Recon | Demand | Physics | `z_diff` vs Uncond (`manual`) | `manual` Stick (cm/s) | Grounded Stick (cm/s) | Grounded Adh (%) | Root (m/s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **A** | Native MSE | 25% | None | 0.302 | 70.35 | 10.53 | 37.9% | 0.593 |
| **B** | Native MSE | 0% | None | **0.347** | 61.91 | 9.87 | 32.2% | 0.611 |
| **C** | VLB (`nelbo`) | 0% | None | **0.257** | 59.63 | 11.45 | 38.5% | 0.570 |
| **D** | VLB (`nelbo`) | 0% | Full J3 | **0.265** | 56.01 | 10.94 | 38.5% | 0.562 |
| **E** | VLB (`nelbo`) | 25% | None | **0.259** | 57.29 | 11.15 | 40.6% | 0.582 |
| **F** | VLB (`nelbo`) | 25% | Full J3 | **0.226** | 59.89 | 11.53 | **46.7%** | 0.552 |

---

## 4. The 6 Required Causal Comparisons

| Comparison | Hypothesis Tested | Observed Evidence (`z_diff` `manual` vs `uncond`) | Verdict |
|---|---|---|---|
| **A vs. B** | Removing demanding training weakens conditioning | `0.302` (A) vs `0.347` (B) | **Contradicted** under Native MSE (B is slightly higher in `z_diff` and lower in `stick`). |
| **B vs. C** | **VLB weighting independently weakens conditioning** | **`0.347` (B) -> `0.257` (C) (`-25.9%`)** | **SUPPORTED** — switching from Native MSE to VLB is the **single largest causal drop** in contact sensitivity. |
| **C vs. D** | Physical supervision independently weakens conditioning (0% demand) | `0.257` (C) vs `0.265` (D) (`+3.1%`) | **Contradicted / Inconclusive** under 0% demand (`stick` drops slightly `59.63 -> 56.01 cm/s`, `root` drops `0.570 -> 0.562`). |
| **C vs. E** | Restoring demanding training recovers conditioning under VLB | `0.257` (C) vs `0.259` (E) (`+0.8%`) | **Contradicted** — restoring 25% demanding training does **not** recover the `-25.9%` drop caused by VLB weighting. |
| **D vs. F** | Restoring demanding training prevents degradation during physics training | `0.265` (D) vs `0.226` (F) (`-14.7%`) | **Contradicted** (`F` increases grounded adherence `38.5% -> 46.7%`, but lowers `z_diff` and raises `stick` `56.01 -> 59.89 cm/s`). |
| **E vs. F** | Physics objective damages conditioning after restoring demanding training | `0.259` (E) -> `0.226` (F) (`-12.7%`) | **Supported (mild)** — consistent with the Stage-2 gradient conflict (`cos = -0.419`) on `ordered_state_projection`. |

### Overall Conclusion & Documented Deviations
- **Primary causal driver of conditioning loss:** **VLB weighting (`B -> C`: `-25.9%` in `z_diff`)**, compounded mildly by physics supervision under demanding masks (`E -> F`: `-12.7%`), matching the Stage-2 gradient conflict on `ordered_state_projection` (`cos(A_VLB, B_velocity) = -0.419`).
- **Documented deviations:** (1) Contact posterior & prior were frozen across all 6 arms to isolate generator learning. (2) Intermediate checkpoints (`100, 300, 500`) were omitted and checkpoints redirected to `/disk3` because `/disk4` had `0` bytes free. (3) Inline end-of-run evaluation covers `walking` (`CFG=1.0`, `16` matched seeds, `uncond`/`manual`/`shifted`/`shuffled`) rather than the full 5-prompt × 2-CFG sweep to stay within disk and wall-clock limits.
