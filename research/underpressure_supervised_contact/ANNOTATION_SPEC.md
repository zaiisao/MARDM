# Partial Supervision Annotation Specification

## 1. Distinction Between Measured, Derived, and Heuristic Quantities
- **Measured sensor data:** `pressures` (`N/cm²`), `forces` (body-weight units), `contacts` (`front`, `back` booleans) from Moticon insoles.
- **Derived kinematic data:** world-space ankle/toe positions (`anim.FK` + proper rotation `Z-up → Y-up`), SMPL-mean support-point heights, foot pitch, horizontal support-point velocities.
- **Heuristic partial-label mask:** Boolean compatibility set $C_t \subseteq \{0,\dots,6\}$ derived strictly from measured insole loading (never from kinematic thresholds or model predictions).

## 2. Seven-State Boolean Compatibility Mask (`build_compat_mask`)
| Category | Sensor Rule | Allowed States $C_t$ | Level-Ground Share | Empirical Pad Height (mm) | Empirical Rel Pitch (rad) |
|---|---|---|---:|---:|---:|
| **`unloaded_conf`** | `~front & ~back & total_bw < 0.01` | `{0}` (`AIRBORNE`) | `19.7%` | `+64.2 ± 94.4` | `-0.388 ± 0.342` |
| **`flat`** | `front & back` | `{1, 2}` (`FLAT_STICKING/SLIDING`) | `38.9%` | `+1.9 ± 19.0` | `-0.067 ± 0.083` |
| **`anterior_only`** | `front & ~back` | `{3, 4, 5, 6}` (`FOREFOOT_*/TOE_TIP_*`) | `17.0%` | `+7.0 ± 16.8` | `-0.408 ± 0.226` |
| **`heel_only`** | `~front & back` | `{1, 2, 3, 4, 5, 6}` (grounded) | `5.4%` | `+15.4 ± 19.1` | `+0.040 ± 0.104` |
| **`ambiguous`** | `~front & ~back & total_bw >= 0.01` | `{0, 1, 2, 3, 4, 5, 6}` (all 7) | `18.9%` | `+55.6 ± 110.4` | `-0.333 ± 0.372` |

## 3. Documented Identifiability Limitations
1. **Sticking vs. sliding:** Plantar pressure alone does not distinguish sticking from sliding; both transition variants remain allowed in every loaded state.
2. **Forefoot vs. toe-tip:** The 16-cell Moticon insole layout groups anterior cells `[8..15]` together without reliable geometric toe-tip isolation; all four anterior states `{3, 4, 5, 6}` remain allowed for `anterior_only`.
3. **Heel-only loading (`5.4%`):** PhysMARD's 7-state space has **no dedicated `HEEL_ONLY` state**. Empirical heel-only frames show positive relative pitch (`+0.040 ± 0.104 rad`) and raised pad height (`+15.4 ± 19.1 mm`). These frames are masked to grounded `{1..6}` rather than forced into `FLAT`.
4. **No text captions:** UnderPressure contains action sequence names (e.g., `WalkForwardsNormal`) but no natural-language captions, so **Arm C (frozen text-conditioned prior)** is explicitly blocked rather than evaluated with fabricated captions.
