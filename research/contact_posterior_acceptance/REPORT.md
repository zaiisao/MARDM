# Final posterior physical consistency validation

**INCONCLUSIVE — do not provisionally freeze for diffusion supervision yet.**
The frozen posterior distinguishes moving from stationary rigid support
reasonably well on the available recorded-motion proxies. It assigns some
strong constraints to moving points, particularly around jumps. The
importance of these assignments for legitimate sliding and rolling remains
unresolved. Sliding and unilateral-support coverage is limited, and there
are no independent sticking/sliding labels or measured landmark noise in
these data. This result does not establish a downstream diffusion failure.

## Protocol

Config A, deterministic SMPL mean, original likelihood and exact temporal
posterior; seeds 3407–3409, both stages. No parameters were updated.
The original source-disjoint validation cache contains 128 entries, 119
canonical IDs after mirror grouping. A second caption-enriched panel
contains 29 additional canonical validation sources, excluding canonical
training IDs and original validation IDs. Selection was shuffled with a
fixed seed and based on caption wording before evaluation. Panels are
reported separately. Tags overlap and are caption proxies, not verified
motion labels. Single-leg tags require explicit wording, which still
cannot verify actual support.

The original panel has 15 standing, 41 walking/running, 3 turning/pivoting,
8 jumping/landing, 1 sliding/shuffling and 1 explicit single-leg tagged
entries. The enriched panel adds 2, 9, 13, 13, 2 and 4 respectively.
The target of 12 sources per sparse category was not reached for sliding
or single-leg support. Selection and captions are in
[expanded/selection.json](expanded/selection.json).

Positions are metres in world Y-up coordinates, X/Z horizontal, at 20 Hz.
An independent NumPy implementation constructs heel, pad and tip from
ankle/toe direction, projected world up and the fixed SMPL coefficients.
On three selected sequences its maximum discrepancy from the production
implementation was 8.32e−8 m. This is numerical parity for the same
rigid approximation. Original posed mesh landmarks were unavailable in
the HumanML3D joint-vector cache used here. The source anatomical
distribution is not a posed-mesh reference. Heights are relative to the
assumed zero ground plane. No framewise ground subtraction is applied.

## Results

All percentages below are posterior-weighted unless stated otherwise.
A STICK edge requires the same odd contact state at both ends. SLIDE
includes same-region non-STICK transitions; FREE includes region changes
and airborne transitions. The selected support is the pad for states 0–4
and the tip for 5–6, matching the production edge likelihood. The heel is
also measured independently. Frame-state sticking is a different statistic.

| Original panel | Stage I | Stage II |
|---|---:|---:|
| STICK mean horizontal speed (cm/s) | 1.97 | 1.98 |
| SLIDE mean horizontal speed (cm/s) | 19.18 | 19.44 |
| STICK speed >5 cm/s | 10.57% | 10.74% |
| STICK speed >10 cm/s | 0.96% | 1.00% |
| STICK speed >20 cm/s | <0.00001% | <0.00001% |
| Grounded SLIDE speed ≤2 cm/s | 1.76% | 1.60% |

Stage II 95% source-bootstrap intervals are 8.68–13.05% for STICK >5,
0.75–1.29% for >10, and 1.08–2.29% for grounded SLIDE ≤2.
The >20 estimate is about 4×10⁻⁹ as a fraction, reflecting the narrow
velocity factor. It is not independent evidence of accurate labels.
Across Stage II seeds, >10 ranges from 0.93% to 1.11%. Sampled paths
give a mean 16.6% per-foot STICK >5 rate, versus 10.7% when pooling
posterior edge mass. These have different weighting and should not be
interpreted as a sampling bias.

Region changes account for 6.15% of grounded-current edges
(95% CI 4.84–7.61%). Such edges receive FREE, even when both states
are grounded. This can release a constraint at a rolling transition;
it does not prove that the release is physically wrong. Among grounded
FREE edges, 1.20% have speed ≤2 cm/s. The selected support can change
between regions, so the fixed-pad and fixed-tip analyses are also provided.

For frame-state sticking, conditional on posterior grounding, the
probabilities at pad speeds at or below / above each threshold are

| cm/s | ≤1 | ≤2 | ≤5 | ≤10 | ≤20 |
|---|---:|---:|---:|---:|---:|
| Slow group | .998 | .996 | .983 | .962 | .924 |
| Faster group | .764 | .689 | .498 | .312 | .246 |

These overlapping thresholds are descriptive, not ground-truth labels.
At 200 ms, requiring *all* transitions to be STICK, 5.98% of
posterior segment mass has accumulated speed >5 cm/s
(95% CI 4.47–7.87%); mean accumulated/net displacement is
0.340/0.252 cm. At 100 and 500 ms the >5 fractions are 8.83%
and 2.53%. These windows condition on continuous same-state sticking.
Endpoint-only windows, net displacement, and all thresholds are also
recorded. [Displacement curves](displacement_curves.png) compare
posterior mass with fixed-point displacement over several windows.

At 200 ms and a 5 cm/s equivalent net-speed threshold, the full
posterior correctly classifies 95.7% of slow and 49.0% of fast
ground-weighted pad intervals. Velocity-only inference gives 97.8% and
46.1%; a one-frame geometric threshold gives 89.5% and 81.1%.
This is a proxy comparison using the same geometry and fixed full-model
ground weights. It does not establish superiority against physical truth.

For jumping/landing, Stage II STICK >5 is 22.3% on 8 original tagged
sources and 18.5% on 13 enriched sources. Walking/running gives 10.2%
on 38 original sources. The two enriched sliding sources give 3.7%;
the single original sliding source gives 32.5%. These small, selected
samples cannot establish population sliding performance. Per-source
and per-category estimates and intervals are in the summaries.

## Physical gradients and perturbations

The actual likelihood was differentiated on recorded coordinates with
posterior weights detached. For a horizontal translation of both ankle
and toe at each frame, scaled about the first ankle, positive directional
derivative means increasing the trajectory's horizontal displacement
raises the expected negative log likelihood. Stage II derivatives per
frame are 0.466 for STICK, 0.099 for SLIDE and 1.552 for FREE.
The STICK contribution from speeds >5 is 0.287 per frame and >10
is 0.056. Frame terms have zero derivative under this horizontal
translation by construction. This local direction is a sensitivity
probe, not an assessment of physically valid alternatives or of gradients
through the diffusion model. NLLs and coordinate gradient norms are
in the summaries.

Independent per-frame Gaussian translations of ankle and toe at
1, 2 and 5 mm per axis give Stage II mean node TV of 0.039, 0.142
and 0.556, and edge TV of 0.054, 0.200 and 0.648. The corresponding
mean sticking probability changes are −0.012, −0.098 and −0.489.
These are synthetic perturbations, not estimates of recording noise.
They show sensitivity to coordinate differences at 20 Hz.

## Decision and limitations

The grounding result is consistent with the earlier independent loading
evaluation, which validates loading only. The strong speed separation
partly follows from the velocity likelihood itself. A 5 cm/s speed
corresponds to 2.5 mm per frame, so its apparent violations are sensitive
to landmark and coordinate uncertainty. Higher thresholds give far fewer
STICK assignments. Neither rolling nor deliberate sliding has independent
state labels or posed landmarks here. A small number of tagged sources,
plus the fixed rigid geometry approximation, prevent a defensible PASS
or a verified causal diagnosis of inappropriate constraints in legitimate
motion. The minimum missing evidence is independently measured moving
support and rolling/sliding intervals with a landmark uncertainty estimate.
No repair or diffusion experiment was run.

## Artifacts and reproduction

[SUMMARY.json](SUMMARY.json) contains pooled, per-seed and category
statistics, with 2,000 canonical-source bootstrap resamples. Seeds and
feet are repeated measurements. [cases.json.gz](cases.json.gz) holds
per-foot statistics and threshold sweeps; [perturbations.json.gz](perturbations.json.gz)
holds perturbation results. The separate [expanded](expanded/) directory
contains the enriched panel. [Failure timelines](failure_timelines.png)
select the largest rate among feet with at least ten expected relevant
edges, using seed 3407 Stage II. [Geometry check](geometry_check.json)
records numerical parity. Window metrics use valid sequence boundaries;
endpoints and persistent-path statistics are explicitly separate.
Checkpoint hashes and training provenance are in the
[base manifest](../region_balanced_contact_training/training_manifest.json).

From the repository root in the MARDM environment, set
`PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`.
Run `python -m research.contact_posterior_acceptance.evaluate`, then
repeat with `POSTERIOR_EXPANDED=1` for the enriched panel. Run
`summarize` with and without that variable, then `timelines` and
`curves`. The code uses CUDA GPU 0 for inference and gradients.

The per-foot cases also contain signed height and pitch residuals relative
to the implemented targets, signed X/Z velocity components by transition
class, and heel/pad/tip heights and vertical motion. Their weighted
quantiles are stored per source. The enriched panel is intentionally
reported separately from the original panel to avoid changing the primary
panel's sampling distribution.
