# Same-prediction gradient diagnostic

The supplied script ran unchanged on GPU 2, exposed as `cuda:0`, in the MARDM environment. It verified the original step-10,000 resume checkpoint against the saved SHA-256 and restored its raw parameters and AdamW moments. No persistent optimizer updates or training occurred.

The default panel uses four training and four validation batches of four, at t=25 and t=49. The 16 batch–timestep cases are recorded in [cases.jsonl](results/cases.jsonl). [run.json](results/run.json) records the exact source IDs, checkpoint hash and settings. [summary.json](results/summary.json) contains the directional and AdamW estimates.

The matched candidate replaces native reconstruction with a norm-matched MSE on the exact latent decoded by the physical estimator. The physical coefficient and gradient remain fixed. This is a hypothetical next update with the saved moments and clipping, not a training arm.

| Validation timestep | Median native/same gradient cosine | Median same/physics cosine | Median current swing change | Median matched swing change |
|---|---:|---:|---:|---:|
| 25 | 0.097 | 0.026 | -0.0110 m/s | +0.0186 m/s |
| 49 | 0.032 | -0.009 | -0.0352 m/s | -0.0238 m/s |

Each row summarizes four batches. Matched reconstruction reduced the median predicted swing loss at t=49 but did not eliminate it. At t=25 only two validation batches had a swing metric. Sticking speed decreased under both candidates in the validation medians. A finite replay on the first validation batch at t=49 passed baseline parity. The current and matched steps changed sticking speed by -0.00488 and -0.00504 m/s respectively, and world MSE by -0.00115 and -0.00120. The corresponding training replay also passed.

These results concern local updates on fixed proxy inputs. They do not establish a free-running generation benefit. The script restored the temporary in-memory parameter perturbations after each replay.
