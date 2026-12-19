# PhysMARD Consolidation Report

**Canonical Branch:** `research/physmard-consolidated`  
**Base Commit:** `origin/research/verified-physmard` (`a617375`)  
**Scope:** Single authoritative research branch consolidating verified production fixes, independent tests, and explicitly optional subsystems (CAWD/BWDR) without merging divergent experimental forks or overwriting any existing branch.

## 1. Why `research/verified-physmard` Was Chosen as Base
Comparing `origin/research/verified-physmard` (`a617375`) against `origin/research/nelbo-full-geometry-gradient` confirmed that `verified-physmard` is a **strict superset** containing:
- `physmard_contract.py` (585 lines — canonical contract)
- `utils/physmard_metrics.py` (101 lines)
- `models/foot_contact/semantics.py` (51 lines — exact 7-state / 49-transition rules)
- `models/AE.py` (valid-length decoding), `models/contact_conditioning.py` (`aligned_local` + `ordered_state_projection`), `models/PhysMARD.py`, `models/nelbo.py`, `models/joint_objective.py`, and `train_physmard.py`.

## 2. Classification of Historical Work

| Item | Classification | Location / Notes |
|---|---|---|
| Direct-$z_0$ continuous VLB, reductions, masking | **Already Present** | `models/nelbo.py`, `models/DiffMLPs.py`, `models/MARDM.py` |
| 7-state / 49-transition contact semantics | **Already Present** | `models/foot_contact/semantics.py` (`pytest` passed) |
| Singular geometry & boundary validation | **Already Present** | `models/foot_contact/geometry.py` (`pytest` passed) |
| `aligned_local` attention + `ordered_state_projection` | **Already Present** | `models/contact_conditioning.py` |
| Valid-length AE decoding & padding invariance | **Already Present** | `models/AE.py` |
| BWDR & CAWD ($\lambda=0.10$) transforms + adapter + training stats | **Ported (Optional)** | `utils/bwdr.py`, `utils/cawd.py`, `utils/cawd_adapter.py`, `research/cawd_ae/results/cawd_stats.npz` |
| CAWD as end-to-end physics-informed solution | **Not Validated (AE-level only)** | Contradicted in `f5a1360`, `ec723e9`, `1583950` |
| Additive variance / full geometry gradient / penetration | **Preserved as Separate Historical Branches** | Not silently activated in default config |

## 3. Verification Executed
- `pytest -q tests/` (from `consolidated_wt`): **`3 passed`** (`test_contact_geometry_boundary.py`, `test_contact_transition_semantics.py`).
- CAWD round-trip & world-joint parity check (`ric_to_cawd` / `cawd_to_ric` / `cawd_to_world_joints` vs. `recover_from_ric`): **`ric_err=2.38e-07`, `world_err=2.38e-07`**.

## 4. Workflow Going Forward
1. Branch all new PhysMARD experiments from **`research/physmard-consolidated`**.
2. Call canonical modules (`physmard_contract.py`, `train_physmard.py`, `models/foot_contact/`) directly — do not duplicate or simplify production J3 logic inside ad-hoc scripts (TE-07).
3. Reference the relevant IDs from `ISSUE_REGISTER.md` in every new report and commit.
