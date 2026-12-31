# Full-test physical metrics — complete

**Scored:** 2027-01-01 06:19 KST, CPU only  
**Checkpoint:** corrected-run EMA, update 24,895  
**Snapshot SHA-256:** `3fc7cd913dbaeaa61212220ef5fd2d2f9675ec38d0efd04edd5b6e10a41a6cd2`  
**Coverage:** 4,648 / 4,648 unique HumanML3D evaluator test entries (100%). The scorer verified every integer dataset index exactly once. This is the complete sample set of the distributed FID run, not the earlier 256-prompt physical panel. Those samples/checkpoints differ, so no matched comparison is implied.

Ground-truth motion for each entry was reconstructed from the same dataset index and deterministic per-index crop/caption seed used by the evaluator. Means below weight evaluator entries equally, not source IDs.

| Metric | Generated | Recorded test motion | Difference | Relative change vs recorded |
|---|---:|---:|---:|---:|
| Root horizontal speed (cm/s) | 25.92 | 32.50 | -6.57 | -20.2% |
| Root horizontal path (m) | 1.702 | 2.159 | -0.457 | -21.2% |
| Mean joint velocity (m/s) | 0.4407 | 0.4397 | +0.0010 | +0.2% |
| Mean joint acceleration (m/s²) | 5.967 | 2.764 | +3.203 | +115.9% |
| Foot sliding proxy speed (cm/s) | 44.08 | 12.50 | +31.59 | +252.7% |
| Geometric contact proxy fraction | 45.27% | 74.01% | -28.74 pp | -38.8% |
| Geometric contact proxy episode duration (s) | 0.101 | 2.155 | -2.054 | -95.3% |
| Joint-center penetration fraction | 6.26% | 0.00% | +6.26 pp | n/a |
| Jitter, joint jerk RMS (m/s³) | 215.43 | 82.26 | +133.17 | +161.9% |

Contact fraction/duration and sliding are **geometric proxies**, not contact labels. The proxy uses decoded distal foot joints 10/11 below 8 cm with absolute vertical speed below 10 cm/s. Penetration is the fraction of ankle/distal-foot joint centers (7, 8, 10, 11) below ground height zero. Definitions are reused from `evaluate_physical_panel.summarize_motion` at 20 Hz.

## FID run context

One full-test-set FID repetition (multimodality disabled): FID **4.2322**; R-Precision top-1/2/3 **0.3406 / 0.5142 / 0.6291**; matching distance **4.2921**; diversity **8.5874**; CLIP score **0.4904**. Ground-truth panel values were R-Precision **0.5054 / 0.6992 / 0.7935**, matching distance **3.2548**, diversity **9.9603**, and CLIP score **0.6428**.

The three-GPU run took **1,042.9 s wall time** (about **4.46 examples/s** end to end). Summed worker ODE sampling time was 2,991.1 s; AE decoding 0.94 s; embedding extraction 6.57 s; pooled FID calculation 0.18 s. Max inference batch was 128; max allocated GPU memory per worker was about 4.23 GB. The full motion tensors and embeddings remain on the research server; hashes and paths are recorded in `summary.json`.

The prior 256-prompt physical panel at update 9,958 is reported separately in [`PHYSICAL_PANEL_UPDATE_9958.md`](../../physical_panels/PHYSICAL_PANEL_UPDATE_9958.md). Its values are not a matched baseline for this 4,648-entry update-24,895 evaluation.

Per-entry generated and ground-truth measurements are in `per_motion.csv`. Machine-readable aggregate, FID, coverage, checkpoint, and artifact identities are in `summary.json`.
