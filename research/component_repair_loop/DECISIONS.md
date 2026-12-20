# Repair decision history

Decisions are listed in execution order. Rejected candidates never replace the integrated baseline.

| Repair | Decision | Evidence |
|---|---|---|
| geometry_mean_v1 | accepted_scoped | results/geometry_confirmation_A.json |
| bilateral_prior_v1 | rejected_development | results/contact_development.json |
| binary_temperature_v1 | rejected_development | results/sensor_development.json |
| aligned_reorder_v1 | accepted_scoped | diagnostics/test_contact_reorder.py |
| geometry_covariance_v2 | rejected_development | results/geometry_cov_development.json |
| geometry_mean_integration | rejected_development | results/geometry_downstream_development.json |
| cross_lag_prior_v1 | rejected_development | results/contact_lag_development.json |
| context_adapter_v1 | rejected_development | results/generator_development.json |
| context_adapter_native_regression | rejected | results/generator_regression_development.json |
| retimed_adapter_v2 | rejected_development | results/retimed_development.json |
| relative_phase_prior_v1 | rejected_development | results/contact_phase_development.json |
| paired_local_v3 | rejected_development | results/paired_local_development.json |
| contrast_adapter_v4 | rejected_development | results/contrast_diagnostic_development.json |
| shared_noise_adapter_v5 | rejected_development | results/shared_noise_development.json |

Development gates prevented further confirmation for rejected candidates. Scoped geometry consistency acceptance and optional reorder correctness are independent of full generation acceptance.

| native_commit_calibrated_v1 | rejected_native_development | results/physical_native_calibrated_development.json |
| native_feedback_diagnostic_v1 | mechanism_supported_scoped | results/native_feedback_v1_development.json |

| contact_action_phase_v1 | rejected_development | results/contact_action_phase_development.json |
| physical_output_stream_v1 | confirmation_pass_scoped_pending_integration | results/physical_native_output_stream_confirmation_D.json |

| physical_output_stream_v1 | accepted_scoped | results/physical_native_output_stream_confirmation_D.json, results/text_prior_native_F.json |
| physical_event_combination_v1 | rejected_development | results/integrated_native_development.json |

| decoded_event_v1 | confirmation_running | results/decoded_event_native_development.json |
| physical_event_fit | native_integration_running | results/event_physical_development.json |

| physical_event_fit | rejected_native_development | results/integrated_native_eventfit_development.json |
| contact_style_mixture | rejected_confirmation | results/contact_style_confirmation_I.json |
| contact_style_text_gate | rejected_development | results/contact_style_gate_development.json |
| event_physical_mean | rejected_development | results/event_physical_mean_development.json |

Accept decoded-event readout only for the confirmed incremental event response on G. Reject pose-conditioned physical fit at the fixed development threshold.

Use fixed SMPL anatomy as the anatomical reference. Retain prior posterior-agreement results as scoped historical evidence. Do not refit toward the learned posterior before evaluating functional effects.

Cross-crop pitch prediction supports effective motion fitting as an alternative explanation of posterior gains. Retain fixed SMPL as anatomical reference and await matched K/J3 generation before any inference change.

Retain learned deployment geometry for now. Fixed anatomy is the reference distribution, but replacing effective geometry degraded independent loading prediction. The factorial and text controls localize functional benefit to observation geometry and text-dependent information. No geometry architecture or tolerance was changed.

Accept native event response only in the scoped J comparison. Reject scalar and pitch-dependent height calibrations as complete replacements. Test the accepted physical stream with the new event readout before claiming integration.

J3 K confirms geometry effects are small on speed and worsen penetration. Retain effective geometry only as a scoped conditioning choice. Reject unrefitted event/physical combination at 6.22% versus 10% required. Test native-event-specific bounded physical readout after a cached screen; no promotion before native and fresh confirmation.

Shared physical-readout gradients show positive cross-source alignment. Do not assume gradient conflict explains native failure. Check the actual native physical and preservation gates before considering a repair.

Native combined development passed. Confirm on L, then evaluate actual caption-conditioned generation on disjoint M before promoting the combined readout.

Fresh L passed all native constructive-plan gates. Continue to caption-conditioned M before promoting the combined readout.

Do not promote the combined candidate after M. Decompose the text difference and run the preregistered training-only scale screen with matched native captions. Keep M as a failed confirmation. N tests absolute event timing separately.

N establishes improved but incomplete absolute event execution. Excess transitions motivate a bounded absolute-height readout. Its cached development screen failed physical speed and timing, so only the prespecified train-only scale calibration is eligible to continue. The earlier physical candidate remains rejected on M.

Reject the canonical geometry wrapper after synthetic and real score regressions. Preserve the P3 gradient-path discrepancy as a provenance question. Correct duplicated decoded-event cache correction and rerun affected offline stages under versioned outputs. Do not promote earlier offline candidates.

Reject corrected absolute-height readout after the speed regression and failed scale screen. Test whether feasible per-example latent edits transfer through a shared bounded readout using an expanded training panel. Require native validation before promotion.

Reject shared ridge and decoded task-fit readouts at calibration. Their local oracle feasibility does not establish transfer. Run a fixed nested source-held-out learning curve to assess whether additional training coverage is justified.

Run one fixed 128-source expansion after the nested source-held-out curve improved speed and root error with size. Preserve the failed calibration decisions and exclude calibration sources from fitting.

Resolve the P3 gradient-boundary question using the historical source and report. Detachment applies to generated-motion B, while recorded-motion C remains connected. Correct the diagnostic test and retain the original measured gradient evidence.

Accept the constant-odds binary loading sequence readout only. Reject the fine-state lift after a large frame-likelihood regression. Do not replace geometric contact states with sensor loading labels. Investigate the frame-versus-loading discrepancy before further integration.

Reject the scaled readout and decoded-root contracts at development. The single large root outlier was not high leverage, so do not adopt an unsupported out-of-domain guard. Reject ground calibration under its strict confirmation gate despite improvements versus the original. Test one physically weighted fit of the horizontal-root contract to address the measured bone regression.

Reject the horizontal-root task fit at the unchanged bone threshold. Test a direct final-step denoiser head residual on native hidden activations, with native feedback required before promotion.

### Physical factor implementation parity

A deterministic float64 test matched fixed-path posterior frame and edge log densities to the generated-motion height, pitch, and velocity NLL, including gradients with respect to joints and geometry. The fixture covers both feet, all seven states, and unequal lengths. This verifies the unscaled, constant-variance factor contract only. It does not validate the likelihood against real observations.

Reject native-head latent ridge at calibration. Its 1.112 speed ratio, 5.94 mm root displacement and 0.163 s event error miss fixed gates. Test one decoded physical fit of the same head features to distinguish latent-regression mismatch from the feature restriction.

Reject the decoded native-head fit at calibration. Training speed ratio 0.952 and event F1 0.886 contrast with calibration 1.110 and 0.761. One fixed expansion to 512 training sources tests the contribution of source coverage.

The scoped binary loading sequence gain occurs on each of the three exposed test subjects, ranging from 0.099 to 0.147 nats/frame versus independent marginals. Leave-one-subject-out means remain favorable. Three subjects cannot support a precise population-level uncertainty estimate.

A fixed 96/32 training-source diagnostic favored structured features over native hidden features. Cosine 0.689 vs 0.433 and speed ratio 1.034 vs 1.282 support redirecting the expanded cache to one structured physical fit. The expanded head fit was not run. This comparison is exploratory and does not establish native generation benefit.

The expanded structured fit passed cached calibration for timing and speed but failed displacement gates. On 24 development sources, copying horizontal root channels reduced root RMS from 9.87 to 3.77 mm and non-contact RMS from 9.57 to 3.12 mm. Bone RMS remained 3.64 mm. A deterministic bone-length contract passed the cached development screen; native validation is underway.

The decoded root and bone contract passed native constructive-plan confirmation P on 64 sources. F1 improved 0.282 [0.221,0.349] and event error fell 0.172 s. Speed ratio was 1.032 [1.011,1.057]; the point gate passed, with uncertainty extending above 1.05. This is an output contract, and caption and prior checks remain pending.

Reject the structured decoded contract on caption Q. Speed ratio 1.223 [1.157,1.298] and bone RMS 4.70 [4.25,5.17] mm failed despite stable text cosine. The reserved prior R was not run. Residual AE encoding preserved the cached correction, but applying it during MAR commits failed on eight development sources, with root RMS 63.2 mm and speed ratio 1.378. No candidate promoted.

### Native caption and posterior-plan transfer

Reject the posterior-plan readout at development for speed. Direct speed minimization reduced the point ratio to 0.989 but its upper bound was 1.073. An interior-airborne clearance target passed the speed screen at 0.959 [0.887,1.043], while timing error remained 252 ms. No candidate was promoted. The clearance floor is a proxy intervention and does not redefine airborne states. Test individual latent accessibility on the same cached training cases before another repair.

The direct event-margin readout passed speed but failed event timing at 243 ms. Reject it. A fixed nonlinear expansion is the next capacity test, with unchanged gates.

Reject the nonlinear expansion. Its timing error was 244 ms versus 243 ms for the linear margin, despite speed passing. On training sources, short reference runs were substantially harder to match than long runs. Compare the posterior plan directly with the recorded and reconstructed motions before attributing this to generator capacity.

Reference controls show that the sampled posterior path itself has 401 ms event error against recorded development motion. AE reconstruction is similar. Median filtering did not resolve the training discrepancy. Preserve the original gates and avoid interpreting their absolute value as independent physical contact truth.

MAP timing control changed paired error by only −3.1 ms on 20 development sources. Do not replace the posterior path with MAP on this evidence. Next isolate observation and transition factors with independent binary loading and feasible geometric controls.

Reject native capacity ladder as a generator repair. Single-source MSE improved, but contact execution failed. Trace native one-pass versus iterative MAR and timestep-specific predictions before choosing a repair.

Reject the native reverse-state fit for speed regression and incomplete event recovery. Test the same bounded source with direct prescribed sticking and event-margin terms.

Reject the direct sticking refinement for penetration and swing regression. Test explicit preservation constraints on the same source before adding complexity.

Reject the preservation fit on root travel. Test a root-travel floor using the original comparator, then increase source complexity only if the joint screen passes.

Accept the root-preserving fit only as a single-source native capacity demonstration. Test contact-input dependence with matched native noise before increasing source complexity.

The shifted-plan response establishes limited input dependence on the fitted source, but speed regressed under the shift. Reject transfer to two additional sources for poor event F1 and root suppression. Increase coherent training source count to two before testing broader generalization.

Reject the two-source fit. Test the failing source in isolation with the same per-source update budget and initialization.

Reject the isolated head fit on 009240. Test contact-facing adaptation with the same data and physical objective.

Reject isolated contact-facing adaptation for source 009240. Timing, sticking and swing fail the preregistered screen.

Retain the original geometry deployment configuration. Matched generation and binary-loading comparisons show functional trade-offs, while anatomical divergence is substantial. Next test source 009240 under full-mask exact-target fitting before native reverse fitting.

Reject the latent-only candidate for deployment. Six source-disjoint training motions showed substantial root suppression despite lower sticking. Preserve P0/P3 and all scoped prior repairs.

Accept the loading-prior tilt only as an opt-in binary-loading model on the inspected sensor domain. Reject native generation integration because fixed-plan sticking worsens. Check sampled-plan feasibility on recorded motions.

The shared diffusion-head adaptation improves native paired timing response on 24 development sources by 0.078 [0.037,0.125], but absolute response remains low and root noninferiority is uncertain. Penetration increases 3.1 [0.6,5.9] mm. Do not promote. Expand the identical evaluation to 128 development sources without changing the candidate or thresholds.

### Suspension decision

The 128-source shared-head native evaluation is complete. Timing and sticking improved, but root and text noninferiority failed and penetration increased. Reject the candidate for integration. Preserve the checkpoint and completed exploratory transfer check. The controller is suspended and requires explicit manual reactivation. See FINAL_REPORT.md.
