# UnderPressure Data Audit

## 1. Local Dataset Found
Raw synchronized UnderPressure dataset is present at `/disk4/jaehoon/physmard_sensor_research/UnderPressure/dataset/` containing all **10 subjects (`S1`–`S10`)** with extracted `moticon.txt/`, `sync.csv/`, `xsens.mvnx/`, and synchronized `preprocessed/*.pth` files.

## 2. Contents of Synchronized `.pth` Files
| Key | Shape | Dtype | Units / Semantics |
|---|---|---|---|
| `angles` | `[F, 23, 4]` | `float32` | Quaternions (Xsens MVNX, 100 Hz) |
| `skeleton` | `[1, 23, 3]` | `float32` | Local bone offsets (meters) |
| `trajectory` | `[F, 1, 3]` | `float32` | Pelvis trajectory (meters, **Z-up**) |
| `pressures` | `[F, 2, 16]` | `float32` | Raw measured plantar pressure (`N/cm²`, L/R × 16 cells) |
| `forces` | `[F, 2, 16]` | `float32` | Body-weight-normalized cell forces (`area * P / (9.81 * m)`) |
| `force` | `[F, 2, 1]` | `float32` | Total foot force (`N`) |
| `CoP` | `[F, 2, 2]` | `float32` | Center of pressure (`-0.5…+0.5`) |
| `contacts` | `[F, 2, 2]` | `bool` | `[F, FB (0=front, 1=back), LR (0=left, 1=right)]` |

## 3. Spatial Sensor Layout & Anatomical Mapping
- `BACK_CELLS = [0, 1, 2, 3]` (heel)
- `FRONT_CELLS = [8, 9, 10, 11, 12, 13, 14, 15]` (anterior foot / forefoot + toes)
- Midfoot cells `[4, 5, 6, 7]` are excluded from `Forces.gather`.
- Verified `contacts` dimension order via correlation with `forces.sum(-1)`:
  - `contacts[:, 0, 0]` vs `force_L`: `r = +0.859` (`force_R`: `-0.727`)
  - `contacts[:, 0, 1]` vs `force_R`: `r = +0.863` (`force_L`: `-0.695`)
  - `contacts[:, 1, 0]` vs `force_L`: `r = +0.652` (`force_R`: `-0.690`)
  - `contacts[:, 1, 1]` vs `force_R`: `r = +0.655` (`force_L`: `-0.615`)

## 4. Coordinate System, Sampling Rate & Joint Correspondence
- **Coordinate frame:** Xsens MVNX is **Z-up** (meters; pelvis `z ≈ 0.88–0.94 m`, foot `z ≈ 0.00–0.20 m`). PhysMARD / HumanML3D is **Y-up** right-handed. Applied exact proper rotation (`det = +1`): `(x, y, z) → (x, z, -y)`.
- **Sampling rate:** UnderPressure is **100 Hz**; stride `5` yields **exact 20 Hz** matching PhysMARD.
- **Joint correspondence:** `left_ankle=21 → left_foot=22`, `right_ankle=17 → right_foot=18`.

## 5. Audit of Previous Cache (`underpressure_t2m_humanml3d_train_v1.npz`)
The previous train-aligned cache contained **`95.60%` loaded prevalence** across `6,483,680` foot-frames. Consequently, a **trivial always-loaded majority baseline** achieves **`F1 = 0.9775` (`balanced_accuracy = 0.5000`)**. This explains why the smoothed prior (`LL`: `F1 = 0.9888`) outperformed the kinematic posterior (`OO`: `F1 = 0.9428`) in the preceding diagnostic. In contrast, real raw UnderPressure (`S1`–`S10`) has realistic swing prevalence (`~19.7%` confident unloaded + `~18.9%` low-force ambiguous frames).

## 6. Subject-Disjoint Splits
- **Train:** `S1, S2, S3, S4, S5` (`1,253` total / `1,186` level-ground foot windows of `120` frames @ 20 Hz)
- **Dev:** `S6, S7` (`428` total / `401` level-ground foot windows)
- **Held-out Test:** `S8, S9, S10` (`646` total / `605` level-ground foot windows) — official UnderPressure test subjects.
- Full per-subject counts are saved in `split_manifest.json`.
