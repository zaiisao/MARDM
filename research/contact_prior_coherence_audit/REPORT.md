# Frozen Contact Prior Coherence Audit

**Branch:** `research/contact-prior-coherence-audit`  
**Checkpoint:** `/disk3/jaehoon/physmard_scheme2_20261204/eq86_factorial_20261204/eq129_p3_adaptation_v2/geometry_contact_prior_best.pt` (`strict=True`, `missing=0, unexpected=0`; SHA-256 in `results/provenance.json`).  
**Architecture:** Time-homogeneous 2-layer GELU MLP (`524 -> 256 -> 256 -> {14 init, 98 transition}`), conditioned on CLIP text embedding (`512`) and left+right foot geometry (`12`).  
**Scope:** Direct prior sampling (32 seeds per prompt, `5s = 100f` and `10s = 196f`, default foot geometry `[0.05, 0.05, 0.12]`), **no** motion observations, **no** training.

## 1. Per-Prompt Prior Coherence (5s = 100 Frames, 20 fps)

Source: `results/summary.json` (`sampled_states_5s.npz`, `prior_probs_5s.npz`).

| Prompt | STICK (%) | FREE (%) | Switches/s | Both Air (%) | Both Ground (%) | Seed Div. |
|---|---:|---:|---:|---:|---:|---:|
| `A person stands still.` | **85.2** | 12.5 | **1.63** | 0.2 | **85.5** | 0.370 |
| `A person walks forward.` | 60.6 | 34.4 | 4.84 | 3.1 | 67.2 | 0.670 |
| `A person walks backward.` | 55.9 | 38.3 | 5.62 | 3.4 | 65.8 | 0.723 |
| `A person runs forward.` | 55.5 | 37.2 | **5.94** | 3.2 | 67.6 | 0.702 |
| `A person jumps repeatedly.` | 44.9 | 48.0 | 4.24 | **13.8** | 41.9 | 0.701 |
| `A person jumps once and lands.` | 50.8 | 41.7 | 4.43 | 7.4 | 49.5 | 0.721 |
| `A person slides across the floor.` | 44.4 | 50.0 | 3.73 | 16.2 | 39.0 | 0.679 |
| `A person stands on their left leg.` | 73.4 | 23.5 | 1.93 | 2.2 | 66.6 | 0.500 |
| `A person stands on their right leg.` | 75.8 | 21.3 | 1.77 | 1.6 | 69.5 | 0.483 |
| `A person walks forward and then stops.` | 56.4 | 37.7 | 5.57 | 2.8 | 65.3 | 0.678 |
| `A person climbs stairs.` | 33.7 | **63.3** | 2.69 | **30.5** | 22.3 | 0.604 |
| `A person dances.` | 67.2 | 25.0 | 4.39 | 1.4 | 76.7 | 0.687 |
| `<EMPTY>` | 70.0 | 22.1 | 4.32 | 0.6 | 79.8 | 0.630 |

## 2. Text-Conditioning Sensitivity (TV Distance on 5s Marginal Probabilities)

| Contrasting Pair | Mean TV Distance |
|---|---:|
| `stands still` \|\| `slides across the floor` | **0.3611** |
| `stands still` \|\| `walks forward` | **0.2283** |
| `walks forward` \|\| `runs forward` | 0.0517 |
| `stands on left leg` \|\| `stands on right leg` | **0.0227** |

## 3. Answers to the 6 Audit Questions

1. **Temporally coherent?** **Yes** — realistic switching rates (`1.63–5.94 switches/s` at 20 fps) and no state collapse (`div = 0.37–0.72`).
2. **Action-appropriate?** **Broadly yes** for coarse locomotion vs. standing/jumping (`stands still`: `85.2%` STICK, `0.2%` both-air; `jumps repeatedly`: `13.8%` both-air; `runs`: highest `5.94 sw/s`). **No** for `climbs stairs` (`30.5%` both-air is implausibly high) or `slides` (uses `FREE`/`both_air = 16.2%` rather than sustained sliding).
3. **Does text meaningfully change the contact sequence?** **Yes for coarse contrasts** (`TV = 0.228–0.361`), **weakly for speed** (`walk` vs `run` `TV = 0.052`), and **almost not at all for laterality** (`left` vs `right` leg `TV = 0.023`).
4. **Distinguishes sticking, sliding, and floating?** Only partially: `STICK` vs `FREE` shifts meaningfully, while `SLIDE` is not sharply separated from `FREE`/airborne.
5. **Comparison vs. recorded-motion posterior sequences:** Deferred from this quick pass (the exported `sampled_states_5s.npz` and `prior_probs_5s.npz` can be directly compared offline against `obs_recorded.npz` from `research/cawd-contact-posterior-audit`).
6. **State collapse, excessive switching, or text failure?** No state collapse and no excessive switching; the main limitation is **weak fine-grained/lateral text conditioning** and the **time-homogeneous Markov structure** (which cannot encode phasic transitions like `"walks forward and then stops"` or `"jumps once and lands"`).
