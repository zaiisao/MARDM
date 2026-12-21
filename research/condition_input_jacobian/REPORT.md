# Contact-conditioning sensitivity audit

The frozen audit completed on an NVIDIA RTX A6000 using the branch's MARDM environment. It evaluated EMA initialization, EMA at 10,000 updates and J3 reference on the same eight validation examples. Four examples also received native reverse-chain replay. The 426 cases produced 426 compressed sensitivity maps. No weights were updated.

## Findings

Contact sensitivity is already present at the state embedding and contact-token stages. It becomes smaller in relative RMS at the contextual hidden representation and often again at the physical x0 prediction. This occurs in both the initial and trained EMA. The data do not establish a single layer where training destroys contact information.

For example, at the first native MAR call and first reverse step, median relative tangent RMS across the 17 edits was as follows. Each stage is normalized to its own baseline RMS, so these are descriptive ratios, not directly comparable physical gains.

| Checkpoint | Embedding E | Contact K | Hidden H | x0 prediction |
|---|---:|---:|---:|---:|
| EMA 0 | 0.2153 | 0.3222 | 0.0367 | 0.0316 |
| EMA 10000 | 0.2017 | 0.3297 | 0.0404 | 0.0173 |
| J3 reference | 0.2064 | 0.2627 | 0.0139 | 0.0072 |

The trained EMA has a smaller median x0 response than EMA 0 in this context, despite a slightly larger hidden response. At the final sampled native context (MAR 9, reverse 25), x0 ratios are 0.0071, 0.0074 and 0.0020 respectively. Thus the EMA difference is context dependent. J3 is a separate historical reference.

Physical endpoint effects also vary by edit and metric. At the first native context, signed height effects were positive for 10/12, 11/12 and 10/12 edits respectively, with medians 0.00525, 0.00578 and 0.00028 m. Signed pitch effects were positive for 4/4, 3/4 and 0/4, with medians 0.00767, 0.00901 and −0.00161 rad. These are small, selected edit samples, not independent population estimates. Speed has only one eligible edit per native context. Inspect sensitivity_by_edit.csv and maps for individual edits and spatial leakage.

422/426 directional derivatives passed the supplied finite-difference and chain checks. Exclude the four unresolved cases from derivative-sign interpretation. Maximum discrete replay discrepancy was 9.54e-7. Native x0 replay matched exactly. The measured derivative follows a straight line between learned state embeddings at fixed native or teacher contexts. It is not a derivative of discrete labels or of the full sampling rollout.

## Reproduction

Run from the repository root with the documented MARDM environment and an available GPU. Choose a new output directory for each run.

```sh
PY=/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. "$PY" -u research/condition_input_jacobian/physmard_condition_input_jacobian.py --repo . --device cuda:0 --output research/condition_input_jacobian/new_results
"$PY" research/condition_input_jacobian/summarize_audit.py --results research/condition_input_jacobian/new_results
```

run.json records checkpoint hashes and the panel. cases.jsonl contains directional measurements, replay checks and stage statistics. Each maps/*.npz contains signed masks, physical baseline and endpoint maps, finite-difference tangents and embedding-gradient norms. summary.json contains edit-specific aggregates. matched_stage_changes.json pairs source, context and edit against EMA 0 using only validated derivatives. Load arrays with NumPy and allow_pickle=False. No checkpoint files are included or modified.
