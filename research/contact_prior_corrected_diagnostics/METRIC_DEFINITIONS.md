# Corrected Metric Definitions & State Mappings

## Canonical Seven Contact States (`models/foot_contact/geometry.py`)
| ID | Name | Support Region (`GROUP_REGION`) | Physical Category (`GROUP_PHYSICAL`) | Binary (`GROUP_BINARY`) | Support Point |
|---:|---|---:|---:|---:|---|
| `0` | `AIRBORNE` | `0` (`AIR`) | `0` (`AIR`) | `0` (`AIR`) | pad (`1`) |
| `1` | `FLAT_STICKING` | `1` (`FLAT`) | `1` (`STICK`) | `1` (`GROUNDED`) | pad (`1`) |
| `2` | `FLAT_SLIDING` | `1` (`FLAT`) | `2` (`SLIDE`) | `1` (`GROUNDED`) | pad (`1`) |
| `3` | `FOREFOOT_STICKING` | `2` (`ANTERIOR`) | `1` (`STICK`) | `1` (`GROUNDED`) | pad (`1`) |
| `4` | `FOREFOOT_SLIDING` | `2` (`ANTERIOR`) | `2` (`SLIDE`) | `1` (`GROUNDED`) | pad (`1`) |
| `5` | `TOE_TIP_STICKING` | `2` (`ANTERIOR`) | `1` (`STICK`) | `1` (`GROUNDED`) | toe tip (`2`) |
| `6` | `TOE_TIP_SLIDING` | `2` (`ANTERIOR`) | `2` (`SLIDE`) | `1` (`GROUNDED`) | toe tip (`2`) |

## Exact NumPy Group Mappings
```python
GROUP_7STATE   = np.array([0, 1, 2, 3, 4, 5, 6])
GROUP_REGION   = np.array([0, 1, 1, 2, 2, 2, 2])  # 0=air, 1=flat, 2=anterior
GROUP_PHYSICAL = np.array([0, 1, 2, 1, 2, 1, 2])  # 0=air, 1=stick, 2=slide
GROUP_BINARY   = np.array([0, 1, 1, 1, 1, 1, 1])  # 0=air, 1=grounded
```

## Transition Classes (`models/foot_contact/semantics.py`)
Always computed via `classify_contact_transitions(prev, cur)` returning `STICK`, `SLIDE`, or `FREE`. Grounded transitions that change support region (e.g., `FLAT_STICKING → FOREFOOT_STICKING`) receive **`FREE`** in production semantics. Never approximate transition classes using destination-state parity.

## Episode Statistics & Hazards
- **Episode-count-weighted** duration statistics: mean, median, q10/q90, exact fraction lasting `1`, `2`, and `3` frames (`≤3f`).
- **Frame-weighted** short-episode share: fraction of total motion frames residing inside episodes of length `≤3` frames.
- **Boundary censoring:** Episodes touching `t=0` or `t=T-1` are flagged as censored; uncensored-only duration quantiles are reported alongside all-episode stats.
- **Empirical exit hazard:** $h_c(d) = P(D_c = d \mid D_c \ge d)$ computed over uncensored episodes of category $c$ for $d \in [1, 15]$.

## Evidence Hierarchy
1. **Independently measured physical evidence:** none added in this frozen HumanML3D diagnostic (UnderPressure remains evaluation-only).
2. **Model-derived posterior targets:** exact forward-backward marginals `γ, ξ` from frozen Stage I teacher.
3. **Counterfactual / synthetic diagnostics:** single-input swaps (`text`, `side`, `geometry`), controlled prompts.
4. **Prior predictions:** exact `π_η, M_η` forward marginals and sampled paths.
5. **Oracle upper bounds:** `OL`, `LO`, `OO` posterior-derived Markov chains.
