# Reproduction

Run from the pinned repository root with the MARDM environment. GPU indices are examples for the original host. All commands are read-only with respect to checkpoints. Output files are written under this directory, except the PDF atlases.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
P=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
M=research.reconstruction_motion_preservation_diagnostic
$P -m $M.landscape --device cuda:2 --variants recorded,00000_raw,00100_raw,00100_ema,00250_raw,00250_ema --refresh
$P -m $M.directions --device cuda:0 --refresh
$P -m $M.native_directions --device cuda:0 --refresh
$P -m $M.finite_checks
$P -m $M.support_trace
$P -m $M.latent_directions --device cuda:0
$P -m $M.latent_local
$P -m $M.trajectory
$P -m $M.pathways --device cuda:2
$P -m $M.responses --device cuda:0
$P -m $M.native_rollout
$P -m $M.plots --variants recorded,00000_raw,00100_raw,00100_ema,00250_raw,00250_ema
$P -m $M.summarize
$P -m $M.extras
$P -m $M.final_stats
$P -m $M.validation_summary
$P -m $M.paired_pathways
$P -m $M.source_atlas --out /disk1/jaehoon/reconstruction_motion_preservation_20261221/atlases
```

Most evaluation commands resume by skipping existing per-source files. Use a fresh output tree for a completely independent rerun. `results/` holds aggregate summaries and landscape grids, and the other `*_results/` directories hold per-source observations. The existing canonical animation manifest points to representative matched clips.
