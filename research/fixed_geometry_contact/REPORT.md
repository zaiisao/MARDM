# Fixed-Geometry Standalone Contact Model Campaign

**Branch:** `research/fixed-geometry-contact` (worktree from `research/physmard-consolidated` at `ec3700b`)  
**Scope:** Standalone contact model only (no MARDM / diffusion training).  
**Dataset:** HumanML3D (`512` train motions / `1,024` feet; `128` val motions / `256` feet), 3 matched seeds (`3407, 3408, 3409`), `400` optimizer steps each (`batch_size=16`, `lr=1e-3`, AdamW).  
**Anatomical Reference:** Reused exact SMPL buffer (`models/foot_contact/support_geometry.json`).  
**Checkpoints (server):** `/disk3/jaehoon/fixed_geometry_contact_20261220/{A_learned,B_fixed_smpl_prior,C_det_smpl_mean}_seed{3407,3408,3409}.pt`.  
**Unit Tests:** `pytest -q tests/ research/fixed_geometry_contact/test_configs.py` → **`6 passed`**.

## Primary Comparison (Mean ± SD across 3 Matched Seeds)

Source: `results/abc_results.json`.

| Metric | **A — Learned Geometry** | **B — Fixed SMPL Prior** | **C — Deterministic SMPL Mean** |
|---|---:|---:|---:|
| **Trainable Parameters** | `6,622,870` | `6,477,664` | **`3,307,073` (-50.1%)** |
| **Mean Training Time (s)** | `134.3 s` | `120.6 s` | **`28.7 s` (4.7× faster)** |
| **`-log Z` / frame (lower=better)** | **`-3.837 ± 0.047`** | `-2.902 ± 0.006` | `-2.661 ± 0.053` |
| **Geometry KL (nats/foot)** | `14.264 ± 2.153` | `8.183 ± 1.133` | **`0.000 ± 0.000`** |
| **Prior CE (correct text, lower=better)** | `0.328 ± 0.006` | **`0.312 ± 0.007`** | **`0.314 ± 0.015`** |
| **Prior Text Advantage (`shuf - cor`)** | `+0.0335 ± 0.0012` | `+0.0440 ± 0.0069` | **`+0.0458 ± 0.0020`** |
| **STICK Occupancy (%)** | `68.8 ± 0.3%` | `66.6 ± 1.4%` | `66.3 ± 1.2%` |
| **FREE Occupancy (%)** | `22.1 ± 0.4%` | `23.2 ± 0.3%` | `23.4 ± 0.2%` |
| **MAP Stick Speed (cm/s)** | `2.09 ± 0.01` | `2.05 ± 0.03` | **`2.02 ± 0.04`** |
| **MAP Contact Height (m)** | `+0.0032 ± 0.0013` | `-0.0007 ± 0.0005` | `-0.0009 ± 0.0004` |
| **Fitted `stick_speed_sd` (m/s)** | `0.0334` | `0.0327` | `0.0328` |
| **Fitted `contact_height_sd` (m)** | `0.0210` | `0.0203` | `0.0204` |
| **Rigid Translation Invariance (`+2m X`)** | `1.56e-01` | `3.05e-02` | **`1.38e-07` (exact)** |
| **Global Yaw Invariance (`+90° Y`)** | `1.32e-01` | `1.45e-02` | **`0.00e+00` (exact)** |
| **Vertical Offset (`+2 cm` / `-2 cm`) STICK (%)** | `67.9%` / `69.3%` | `66.2%` / `66.4%` | `65.4%` / `66.9%` |

## Key Findings
1. **Deterministic SMPL mean geometry (Config C) eliminates every geometry-related failure mode** while halving parameters (`-50.1%`), speeding up training **4.7×**, eliminating the `8.2–14.3 nats/foot` geometry KL & train-test mismatch, and achieving **exact rigid-transformation invariance** (`d_tx = 1.38e-07`, `d_yaw = 0.00e+00` vs. `A_learned`'s `0.156` / `0.132`).
2. **Contact-prior prediction improves under Config C:** `prior_ce_correct` drops from `0.328` (A) to **`0.314`** (C), and `prior_text_advantage` (`shuffled - correct`) improves **+36.9%** (`+0.0335` → **`+0.0458`**).
3. **Physical observation parameters remain virtually identical across all 3 configs:** `stick_speed_sd = 0.0328–0.0334 m/s`, `contact_height_sd = 0.0203–0.0210 m`, `map_stick_speed = 2.02–2.09 cm/s`, `STICK = 66.3–68.8%`.
4. **Why `A_learned` has a lower raw `-log Z/f` (`-3.837` vs `-2.661`):** it pays **`14.26 nats/foot`** of geometry KL divergence and breaks rigid-body invariance to fit arbitrary per-sequence geometry offsets.

## Recommendation
**Retain deterministic SMPL mean geometry (Config C)** as the canonical standalone contact model before reconnecting to MARDM.
