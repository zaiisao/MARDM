# Motion67 matched autoencoder experiment

## Run identity

- Research branch: `research/motion67-ae`
- Base: `3a925722dd2e4a8a249fcea9d15e35d0a075f692`
- Dataset: `/tmp/physmard-gradient-audit/data/HumanML3D` (source symlink to `/disk1/jaehoon/motion-diffusion-model-dataset/HumanML3D`)
- Python: `/disk1/jaehoon/sa3env/bin/python`, PyTorch `2.7.1+cu118`
- Devices: CUDA 1 native, CUDA 2 CAWD, CUDA 3 motion67; host GPUs are RTX A6000
- Training: seed 3407, batch 256, 64-frame windows, 10,000 updates, AdamW `(0.9, 0.99)`, zero weight decay, `2e-4` with 2k warmup, same fresh initialization and sampled stream in every arm.
- Stream SHA-256 (all arms): `92da7efd563bc4fa707aebe4de857eb974d1bf61d90cf46e04d14288f59ddee3`
- Initial state SHA-256 (all arms): `fd7a425b22bd9161099bc307a15b13404768cab22a331bcad497cd003cfe59a0`
- CAWD and motion67 normalizer crop sample: 42,914 train-only `(motion_id, start)` records, SHA-256 `bcb37f139af067ac3d6cbb79ed87dbd7acd11e25ce3a84c114f3a8dcba479169` (saved as `normalizer_sample.npz` in each arm directory).

Train arms independently with:

```bash
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/train.py --arm native --gpu 1
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/train.py --arm cawd --gpu 2
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/train.py --arm motion67 --gpu 3
```

Then evaluate and summarize:

```bash
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/evaluate.py
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/summarize.py
PYTHONPATH="$PWD" /disk1/jaehoon/sa3env/bin/python research/motion67_ae/gradient.py
```

## Verification and panels

`motion67.py` matches the handoff SHA-256 and `selftest.py` passes 12 lengths, round trips, isolation and inverse-derivative checks. Real HumanML3D clips passed round-trip, world-reconstruction and padding-independence checks. A 64-frame real-clip torch gradient check is in `results/gradient_path_validation.json`; the custom `centre_vjp` directional derivative relative error was `3.5e-9`.

The primary panel is the historical 128-motion array at the requested revision. Every source ID and raw reference frame matched local HumanML3D exactly; all 128 are in `val.txt`. The secondary panel is the available intersection of `panel.EXTRA_IDS` with the historical recorded 64-motion array: 45 sources, all in `val.txt`. Neither panel has a `train.txt` overlap after stripping a leading `M`.

## 10k primary-panel mean metrics

Distances are in cm for `drift_err`, mm for `jitter_err`, cm/s for `rootvel`, and cm for bone RMSE. Speed fields in `summary.json` retain the units from `panel.score` and the added evaluator fields.

| Arm | Drift error | Jitter error | Root velocity RMSE | Foot velocity RMSE | Bone RMSE | Shin RMSE | Foot bone RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native | 1.229 | 1.343 | 6.917 | 15.879 | 0.426 | 0.506 | 0.470 |
| CAWD (λ=0.10) | 0.839 | 0.787 | 2.620 | 7.671 | 0.721 | 0.771 | 1.018 |
| Motion67 | 0.530 | 0.495 | 4.395 | 6.610 | 0.912 | 0.915 | 0.371 |

Paired 95% bootstrap intervals by source are recorded in `results/paired_differences.csv` and `results/paired_summary.json`. On the primary panel, motion67 minus CAWD is `−0.309 cm` drift error (CI `−0.356` to `−0.263`), `−0.292 mm` jitter error (CI `−0.330` to `−0.255`), `+1.775 cm/s` root velocity RMSE (CI `+1.265` to `+2.468`), and `+0.191 cm` bone RMSE (CI `+0.136` to `+0.254`). Mean foot velocity RMSE improves by `1.061 cm/s`; mean foot bone RMSE improves by `0.646 cm`. The worst primary root-velocity regression is source `010288` at `+34.53 cm/s`; the worst bone RMSE regression is `010711` at `+1.95 cm`.

## Frozen-decoder diagnostic

`results/frozen_decoder_gradient.json` records separate pad-speed and planted-window endpoint objectives, each with an all-token adjustment and a deterministic MAR loss-mask adjustment matched across arms. Four fixed sources with both planted windows and swing phases were used: `013022`, `008859`, `005095`, and `012044`. The binary-refined line search aimed for a 10% reduction; target attainment uses a 0.1% tolerance. Near-zero baselines and failures are explicit fields. Ancillary before/after fields include root and foot velocity errors, bone and shin errors, swing speed bias, drift, jitter, total-speed change, upper-body speed and root travel.

## Artifacts

Each arm directory under `results/` contains its configuration, normalizer, stream, per-update log and 1k/2k/5k/10k checkpoints. The panel outputs include the combined per-motion CSV and paired summaries. Checkpoint files are retained on the research server; numerical results and run metadata are committed with this branch.

No diffusion training or production integration was run.

At a 10% pad-speed target, the all-token motion67 interventions reduced median planted speed by 10.0%; across four motions, median swing-speed bias changed by `−5.67` percentage points and total-speed change by `−1.44` percentage points. With the matched MAR masked-token subset adjustable, median swing-speed bias changed by `−6.55` points and total-speed change by `−1.77` points. This indicates that pad-speed reduction can come with swing suppression. Endpoint-target interventions were quieter: median drift error changed by `−0.097 cm` (all tokens) or `−0.093 cm` (MAR mask), with negligible median bone and swing-speed changes. All 48 arm/objective/mask cases reached at least 9.9% reduction; no baseline was near zero.

## Recommendation

Hold diffusion training for now. Motion67 produces repeatable planted-foot gains and lower foot bone and velocity errors than CAWD, but the primary-panel root velocity RMSE and overall bone RMSE regress significantly, and shin RMSE also rises. The frozen decoder can reduce endpoint displacement with little skeletal or swing change, while speed reduction shows swing suppression. The tradeoff does not satisfy the handoff's advance gate without a decision on the root and skeletal regressions. No diffusion work was started.
