# Direct-only contact conditioning

## Outcome

Removing MAR contact attention from the frozen dual-pathway checkpoint reduced native contact execution and swing movement. Direct diffusion conditioning still produced measurable responses. This establishes dependence on the trained dual-pathway configuration under zero-shot removal. It does not establish an inherent limitation of a separately trained direct-only architecture.

## Method and checks

The step-2,000 projection and original step-10,000 EMA generator were loaded unchanged. MAR geometry cross-attention remains active. The contact cross-attention residual is skipped, and ordered contact states enter only through the existing diffusion projection. No parameters were trained or updated.

At timestep 25 on four sources, changing the plan produced exactly zero maximum absolute MAR output difference for shifted, side-swapped and slide-swapped plans. The corresponding denoiser RMS differences were 0.00555, 0.01316 and 0.05436. The geometry regression test passed.

The comparison uses the saved dual-pathway results on the same 48 source motions, CFG=1, 18 MAR steps, native DDPM, identical seeds and posterior plans. The analysis verified exact equality of stored reference motions, lengths and plans. Confidence intervals use 2,000 paired source bootstrap draws. Missing values are excluded pairwise.

## Native generation

| Metric | Dual | Direct only | Direct minus dual, 95% CI | Paired n |
|---|---:|---:|---:|---:|
| Contact event F1, 100 ms | 0.232 | 0.165 | −0.067 [−0.115, −0.021] | 47 |
| Event error, s | 0.384 | 0.413 | +0.029 [0.010, 0.050] | 47 |
| Shift response | 0.185 | 0.070 | −0.116 [−0.161, −0.075] | 38 |
| Left/right response | 0.145 | 0.072 | −0.073 [−0.120, −0.029] | 37 |
| Slide response, cm/s | 33.29 | 14.03 | −19.26 [−24.79, −13.55] | 46 |
| Sticking speed, cm/s | 37.27 | 41.46 | +4.19 [−0.88, 9.03] | 46 |
| Episode drift, cm | 16.10 | 22.31 | +6.21 [2.15, 11.62] | 46 |
| Mean penetration, cm | 0.427 | 0.261 | −0.166 [−0.225, −0.112] | 48 |
| Root travel, m | 1.884 | 1.852 | −0.032 [−0.314, 0.224] | 48 |
| Swing speed, m/s | 1.212 | 0.819 | −0.392 [−0.535, −0.250] | 38 |
| Text cosine | 0.470 | 0.415 | −0.055 [−0.116, 0.001] | 48 |
| Airborne adherence | 0.352 | 0.211 | −0.141 [−0.216, −0.071] | 38 |

Grounding adherence fell by 0.063 [−0.105, −0.029]. Contact height and pitch differences were small and uncertain. Lower penetration coincided with poorer event execution and swing movement. Sticking-speed and text changes remain uncertain at this sample size.

Unrelated root-relative joint speed changed by −0.0045 [−0.0236, 0.0133] m/s. Velocity error against the recording increased by 0.0142 [0.0009, 0.0271] m/s. Upper-body velocity error increased by 0.0157 [0.0015, 0.0298] m/s. The paired unrelated-joint position RMS difference was 0.0476 m.

## Teacher forcing

At full masking and t=25, correct-plan MSE increased from 0.02225 to 0.02354, paired +0.00129 [0.00096, 0.00163]. The shifted-minus-correct MSE advantage fell from 0.00192 to 0.00087. The side-swapped advantage remained similar, 0.00080 to 0.00086, while the slide-swapped advantage fell from 0.00265 to 0.00127. All timestep and masking results are in the paired results.

## Interpretation

The frozen projection retains direct sensitivity. The trained generator nevertheless relies on MAR contact information for much of its native timing, laterality and swing behavior. Removing that pathway also changes the distribution of MAR representations seen by the trained diffusion head. These observations do not separate loss of complementary contact information from adaptation to the dual-pathway representation.

Event and grounding metrics use fixed geometric proxies and model-inferred plans. They do not provide independent contact labels. The comparison uses one generation stream per source and a single trained checkpoint. Text cosine is an imperfect semantic proxy.

## Artifacts

[Paired results](paired_results.json), [native per-source results](native_02000.json), [teacher results](teacher_02000.json), [joint metrics](joint_per_source.json), and [invariance checks](invariance.json) are included. The original checkpoint remains at `/disk1/jaehoon/direct_denoiser_contact_20261221/projection_02000.pt`. Direct-only generated world arrays are under `/disk1/jaehoon/direct_only_contact_20261222/generation`. See [README](README.md) for reproduction commands.
