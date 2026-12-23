# Matched PIDM training

Run `run.py` from the repository root with the MARDM Python environment.
The script uses the 67-channel HumanML3D view at
`/tmp/physmard-gradient-audit/data/HumanML3D`, the frozen AE and contact
checkpoints listed in each run configuration, and a CUDA device.

```bash
export PYTHONPATH="$PWD"
python research/human-rewrite-gradient-conflict/run.py --c 0 --out /path/to/control --device cuda:0
python research/human-rewrite-gradient-conflict/run.py --c 0.0001 --out /path/to/c_0.0001 --device cuda:0
python research/human-rewrite-gradient-conflict/run.py --c 0.001 --out /path/to/c_0.001 --device cuda:0
python research/human-rewrite-gradient-conflict/run.py --c 0.01 --out /path/to/c_0.01 --device cuda:0
python research/human-rewrite-gradient-conflict/analyze.py --root /path/to/runs --out research/human-rewrite-gradient-conflict/results
python research/human-rewrite-gradient-conflict/report.py --root /path/to/runs --results research/human-rewrite-gradient-conflict/results
python research/human-rewrite-gradient-conflict/render.py --root /path/to/runs --out research/human-rewrite-gradient-conflict/videos
```

The four runs use separate GPUs on the server. The control computes physical
metrics at c=0.0001 for auditing and excludes the physical loss from its
backward pass. RNGs are reset per update for matched crops, masks, timesteps
and noise. Checkpoint evaluation uses independent fixed seeds.
