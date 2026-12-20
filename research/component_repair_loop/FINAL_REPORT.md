# PhysMARD component repair — suspension report

## Decision

The component-repair workflow is suspended at the user's request. The integrated baseline remains the frozen P0/P3 configuration. No experimental generator or geometry candidate was merged. Some narrowly scoped readouts and numerical fixes passed their own tests, without establishing complete native contact execution. Historical results remain in [REPORT.md](REPORT.md), [DECISIONS.md](DECISIONS.md) and [repair_ledger.json](repair_ledger.json).

The shared diffusion-head candidate is evaluated below. Its development result is not an independent confirmation. No further experiment is scheduled.

## Final shared-head evaluation

The frozen 300-update candidate adapted the diffusion head and contact-facing parameters on coherent paired training targets. The fixed native comparison used 128 development sources, CFG 1, 18 MAR passes and matched random streams. Intervals are paired source bootstrap 95% intervals. Differences are candidate minus P0.

| Metric | Paired change [95% CI] | Sources |
|---|---:|---:|
| timing_response | +0.049 [+0.020, +0.077] | 73 |
| stick_cm_s | -3.209 cm/s [-5.773, -0.749] | 126 |
| root_travel_m | -0.143 m [-0.305, +0.010] | 128 |
| swing_speed | +0.169 m/s [+0.047, +0.300] | 85 |
| penetration_max_m | +4.253 mm [+1.914, +6.900] | 128 |
| event_error_s | -21.171 ms [-34.184, -8.928] | 97 |
| text_cosine | -0.031 [-0.063, -0.001] | 128 |

The timing projection rose from 0.010 to 0.059, far below unit response. Root travel minus 90% of baseline was +0.024 m [−0.131, +0.173], so the movement noninferiority screen did not pass. The corresponding swing margin was +0.228 m/s [+0.110, +0.358]. Text cosine −0.0315 [−0.0630, −0.0010] failed the −0.02 lower-bound screen. Penetration rose 4.25 mm. **Reject for integration.** The lower sticking speed and improved timing are useful individual effects without a demonstrated overall motion-quality pass.

The already completed loading-plan transfer check is exploratory and was not used to change this decision. Relative to P0, directional height response changed +4.0 [−1.2,+9.2] mm on 17 sources. With native plans, sticking fell 46.4 [17.8,76.7] cm/s while root travel fell 0.674 [0.250,1.101] m on 19 sources. With tilted plans, text cosine fell 0.069 [0.009,0.148]. This does not establish useful control. See [transfer results](results/shared_head_loading_transfer.json).

The cached paired diagnostic improved t25/t49 target gain, which is evidence of proxy fitting only. See [final native results](results/shared_head_development_128.json), [paired diagnostic](results/shared_head_diagnostic_development.json), [evaluation code](shared_head_eval.py) and [fit code](shared_head_fit.py). The first 24 sources are included in the 128 and are not independent confirmation.

## Evidence and decisions

| Hypothesis and change | Evidence relative to control | Interpretation and disposition |
|---|---|---|
| Geometry prior mean mismatch could be reduced by a training-only anatomical-whitened mean adapter. A covariance refit was also screened. | On 128 confirmation sources, posterior-relative prior coverage rose from 40.9% to 60.1% against nominal 95%. Covariance fitting improved coverage further but increased invalid frequency and worsened physical score. Native mean integration increased maximum penetration by 6.69 [2.02,11.07] mm on 32 sources. | Mean consistency supported, integrated benefit rejected. Keep the mean adapter scoped to posterior consistency; covariance replacement rejected. Agreement with the learned posterior does not validate anatomy. |
| Compare learned geometry against the original SMPL cache and test identifiable synthetic quantities, ground offsets, crop stability and effective geometry. | P3 anatomical buffers match the cache with 1e-6 covariance regularization. Across 128 sources prior KL to anatomy was 674/1,140 nats by foot and posterior 826/1,282. The anatomical mean beat both learned estimates on identifiable synthetic fixtures. Learned effective geometry improved opposite-half pitch score by 0.184 [0.113,0.257] nats/observation. Fixed-anatomy native generation reduced penetration relative to learned geometry in J3 while small sticking differences favored learned geometry. | Learned parameters can be useful effective observation geometry. Anatomical recovery and the superiority of a deterministic deployment prior remain unresolved. No geometry replacement. See geometry_anatomical_audit.py, geometry_crosscrop.py and geometry_anatomical_generation.py. |
| Check contact posterior and likelihood math with enumeration, synthetic fixtures and independent loading. | Small-chain partition, marginal and gradient parity reached about 2e-15. Physical-factor gradient parity reached 2.9e-11. UnderPressure binary readout improved S8–S10 F1 by 0.035 [0.006,0.067] and Brier by −0.039 [−0.059,−0.021] on 66 sequences. A temporal binary odds correction improved NLL by 0.123 [0.081,0.177] nats/frame on those previously inspected subjects. Fine-state lifting worsened physical score. | Accept scoped numerical contracts and binary readouts only. Loading does not label sliding or rolling. Geometry and ground assumptions confound physical interpretation. Temperature-only fitting failed. No replacement of the seven-state posterior. |
| Add bilateral, lagged, phase, duration or style structure to the contact prior. | Same-time coupling changed held-out score −0.00035 [−0.00491,0.00351] nats/transition. Relative phase changed score +0.00080 [−0.00111,0.00271]. A centered joint model improved path score by 0.050 [0.042,0.058] on B but not sampled alternation. A style mixture improved switch coverage from 61.7% to 79.7% on I while reducing text advantage. | Some path scores improve without useful sample behavior. Reject integrated replacements. Sequence-derived references are model outputs. |
| Train a normalized bilateral loading-prior tilt on independent binary labels. | UnderPressure S1–S6 fit improved S7 NLL 0.112 and previously inspected S8–S10 NLL 0.106 [0.089,0.124] nats/frame; alternation discrepancy fell 0.369 [0.321,0.410]. Native integration on 19 sources increased fixed-plan sticking by 19.6 [6.1,36.9] cm/s. Loading-plan changes elicited 7.9 [4.3,12.3] mm directional height response on 17 sources. | Support scoped binary sequence improvement, reject native integration. Subject count is small and test subjects were previously inspected. Categorical actions and motion-derived geometry limit transfer. |
| Repair optional aligned contact reordering and test direct plan access. | The old optional reordering duplicated foot keys and used reordered positions for local attention. Corrected permutation passed synthetic and native query parity. Ordered-state readout improved native timing response 0.190 [0.102,0.273] but penetration increased 3.75 [1.69,6.02] mm and text noninferiority was inconclusive. | Accept the optional permutation fix. Reject broad readout promotion. Default generation does not use the optional reordering. |
| Test event-local and decoded-event output corrections with coherent plan interventions. | Event-local confirmation improved retiming response by 0.235 [0.200,0.271] and event error by −77 [−92,−62] ms on C, with penetration +4.40 [1.92,6.42] mm. Decoded event on G improved timing projection 0.148 [0.139,0.157] and laterality 0.132 [0.125,0.141]. | Retain scoped opt-in output contracts. Timing response is partial and geometric proxy labels are not independent contact truth. |
| Fit separate physical output streams while preserving sampling context. | On D, fixed-plan sticking fell 12.54% [10.92,14.09], episode drift −1.99 cm, root travel +1.42 mm, swing +0.047 m/s and penetration +0.06 mm. On F text-prior samples speed fell 10.90% [9.43,12.45]; jerk increased. Combining event and physical streams failed the development speed gate at 6.41%. | Accept the separate physical stream in its tested scope only. Output correction does not establish learned native execution; combination rejected. |
| Fit physical objectives in latent space or through shared feature readouts. | Constrained projection produced 24.3% [13.5,38.2] speed reduction on 16 training sources. Shared temporal regression recovered 1.91% on held-out sources. Offline physical-feature fitting achieved about 29.6% at t49, but native t49 application gave 0.010% [−0.002,0.028] on 24 sources. A calibrated native-commit readout passed offline and failed native speed by −7.76% [−26.78,7.45] reduction. | Local feasible directions exist under tested constraints; shared and native transfer remain unresolved. Reject the integrated candidates. Different offline and native metrics and changed context features prevent unique causal attribution. |
| Fit native event/physical combinations and structured output contracts. | Fresh L showed 25.35% [23.41,27.26] speed reduction against event-only on constructive plans. M retained speed benefit but failed bone and text bounds. N event F1 was 0.660 versus 0.031 for P0, yet penalized error was 218 [176,261] ms. Structured bone contract passed constructive P and failed caption Q with speed ratio 1.223 [1.157,1.298]. | Some proxy metrics improve substantially; general motion quality and timing do not follow. No full promotion. Cached output and output-side contracts are distinct from native diffusion learning. |
| Fit native reverse states and progressively simplify to coherent single/two-source teachers. | One source attained F1 1 and 7.9–8.4 cm/s sticking, with swing loss on one seed. A second source failed shared screens. Latent-only imitation on six other sources reduced sticking by 45.47 [9.45,99.88] cm/s while root travel fell 1.01 [0.72,1.39] m. Reversing initialization reversed which source failed. | Some native capacity is demonstrated locally. Reject transfer because of movement suppression. Optimization path dependence is observed; a fundamental capacity limit is unproven. |
| Fit paired coherent plan contrasts with shared noise, then adapt the diffusion head as well as contact-facing parameters. | Shared-noise fitting improved cached contrast but native timing change on 24 sources was only +0.018 [−0.006,0.047]. Shared-head adaptation improved held-out paired t25/t49 gain. The final native results below determine its decision. | Reject deployment unless all established native gates pass. No change to candidate or thresholds during evaluation. |

## Interpretation boundaries

Recorded sticking speed was approximately 3.54 cm/s, AE reconstruction 4.96 cm/s, P0 generation 40.86 cm/s and J3 23.26 cm/s in the historical matched protocol. J3 also suppressed movement. These values cannot be mixed freely with other panels, masks or contact definitions. Native generation includes DDPM and MAR commitments; teacher-forced estimates use reference information. A differentiable output stream or a local oracle is not a native generation result. Physical likelihood tolerances are virtual constraints and need not be the generated marginal distribution.

The exact-inference tests, optional reorder correction, cache double-application correction in the experimental harness and corrected initial-term accounting in the loading chain are verified implementation findings. These do not identify a single cause for the remaining generation failure. The historical P3 gradient-boundary concern was withdrawn after checking its actual scope. Geometry drift, ground reference, observation mismatch and optimization remain interacting explanations.

## Open modeling questions

- Should deterministic SMPL geometry replace learned geometry?
- Do height, pitch and velocity likelihoods identify meaningful physical contact states?
- Does the contact prior generate feasible motion plans beyond matching posterior statistics?
- Can genuine joint optimization transmit generator feedback to contact-plan probabilities through discrete FFBS sampling?
- Does the objective admit solutions that lower physical violations by suppressing meaningful movement?

These are open questions for reconsideration. This report does not authorize implementation or training.

## Provenance and preservation

The last pre-suspension evaluation baseline is commit `04a0fab62917150cbfeda941839898d3e0841a59`. The shared-head fit configuration, parameter names, displacement and SHA-256 are in [manifests/shared_head_fit.json](manifests/shared_head_fit.json); the checkpoint is `/disk3/jaehoon/component_repair_loop_20261220/shared_head_delta.pt`. The fixed P0/P3, AE, normalization, text encoder and sampling dependencies are defined by `common.py`, `baseline.py` and the individual fit scripts. The binary prior weights and sampler are `repairs/contact_loading_prior_v1.json` and `repairs/contact_loading_prior.py`.

[Checkpoint inventory](manifests/checkpoint_inventory.json) records preserved server checkpoint paths, sizes and hashes, including rejected candidates. Older fit metadata and evaluation artifacts are indexed in `manifests/*artifacts.json`, `manifests/fits.json` and the repair ledger. Large files remain on server storage. The development cases and per-batch cache for the final evaluation remain under the same server root. No baseline checkpoint was overwritten.

The controller entry point now refuses to run while `SUSPENDED` exists unless explicitly reactivated with `--reactivate`. Historical controllers and scripts are preserved for manual use. No scheduled restart is configured by this suspension.

## Chronological experiment ledger

The following preserves the recorded decisions in order. Earlier running or pending entries are historical; later decisions and the final evaluation supersede them. The original ledger contains exact configurations, rollback details and additional evidence links. The detailed hypotheses, baseline comparisons and uncertainty for each family are retained in [REPORT.md](REPORT.md) and [DECISIONS.md](DECISIONS.md). Commit history on `research/component-repair-loop` records each iteration.

| Repair or diagnostic | Recorded decision | Evidence and implementation |
|---|---|---|
| geometry_mean_v1 | accepted_scoped | [geometry_confirmation_A.json](results/geometry_confirmation_A.json); `geometry.py and repairs/geometry_mean.py` |
| bilateral_prior_v1 | rejected_development | [contact_development.json](results/contact_development.json); `contact_prior.py` |
| binary_temperature_v1 | rejected_development | [sensor_development.json](results/sensor_development.json); `sensor_calibration.py` |
| aligned_reorder_v1 | accepted_scoped | [test_contact_reorder.py](diagnostics/test_contact_reorder.py); `models/MARDM.py and models/contact_conditioning.py` |
| geometry_covariance_v2 | rejected_development | [geometry_cov_development.json](results/geometry_cov_development.json); `geometry_covariance.py` |
| geometry_mean_integration | rejected_development | [geometry_downstream_development.json](results/geometry_downstream_development.json); `geometry_downstream.py` |
| cross_lag_prior_v1 | rejected_development | [contact_lag_development.json](results/contact_lag_development.json); `contact_lag.py` |
| context_adapter_v1 | rejected_development | [generator_development.json](results/generator_development.json); `generator.py` |
| context_adapter_native_regression | rejected | [generator_regression_development.json](results/generator_regression_development.json); `generator_regression.py` |
| retimed_adapter_v2 | rejected_development | [retimed_development.json](results/retimed_development.json); `retimed.py` |
| relative_phase_prior_v1 | rejected_development | [contact_phase_development.json](results/contact_phase_development.json); `contact_phase.py` |
| paired_local_v3 | rejected_development | [paired_local_development.json](results/paired_local_development.json); `paired_local.py` |
| contrast_adapter_v4 | rejected_development | [contrast_diagnostic_development.json](results/contrast_diagnostic_development.json); `contrast_fit.py` |
| shared_noise_adapter_v5 | rejected_development | [shared_noise_development.json](results/shared_noise_development.json); `shared_noise_fit.py` |
| direct_plan | rejected_development | [direct_plan_development.json](results/direct_plan_development.json) |
| text_protected_plan | rejected_development | [text_protected_development.json](results/text_protected_development.json) |
| contact_context | rejected_development | [contact_context_development.json](results/contact_context_development.json) |
| contact_joint | rejected_confirmation | [contact_joint_confirmation_B.json](results/contact_joint_confirmation_B.json) |
| contact_moment | rejected_development | [contact_moment_development.json](results/contact_moment_development.json) |
| contact_duration | rejected_development | [contact_duration_development.json](results/contact_duration_development.json) |
| temporal_plan | rejected_development | [temporal_plan_development.json](results/temporal_plan_development.json) |
| contextual_plan | rejected_development | [contextual_plan_target.json](results/contextual_plan_target.json) |
| geometry_contact_update | rejected_development | [geometry_contact_update.json](results/geometry_contact_update.json) |
| contact_gait_phase | rejected_development | [contact_gait_phase_development.json](results/contact_gait_phase_development.json) |
| event_plan | accepted_scoped | [event_plan_development.json](results/event_plan_development.json); `repairs/event_plan_v1.py` |
| contact_loading_readout | accepted_scoped | [contact_loading_development.json](results/contact_loading_development.json) |
| contact_projection | rejected_development | [contact_projection.json](results/contact_projection.json) |
| contact_loading_chain | rejected_development | [contact_loading_chain_development.json](results/contact_loading_chain_development.json) |
| physical_target_unprojected | rejected_development | [physical_target_screen.json](results/physical_target_screen.json) |
| physical_target_projected | accepted_target_feasibility_only | [physical_target_projected.json](results/physical_target_projected.json) |
| physical_target_distill | rejected_development | [physical_target_distill.json](results/physical_target_distill.json) |
| physical_target_temporal | rejected_development | [physical_target_temporal.json](results/physical_target_temporal.json) |
| physical_direct | rejected_development | [physical_direct_fit_development.json](results/physical_direct_fit_development.json) |
| event_plan | accepted_scoped | [event_plan_confirmation_C.json](results/event_plan_confirmation_C.json); `repairs/event_plan_v1.py` |
| physical_velocity_features | rejected_development | [physical_velocity_features.json](results/physical_velocity_features.json) |
| physical_root_projection | rejected_development | [physical_velocity_features_root.json](results/physical_velocity_features_root.json) |
| physical_constrained_fit | rejected_native_t49 | [physical_velocity_features_constrained.json](results/physical_velocity_features_constrained.json) |
| geometry_stationary_differences | rejected_development | [geometry_stationary.json](results/geometry_stationary.json) |
| geometry_episode_stationarity | inconclusive_real | [geometry_episode.json](results/geometry_episode.json); [geometry_excitation.json](results/geometry_excitation.json) |
| contact_mirror_symmetry | rejected_development | [contact_mirror.json](results/contact_mirror.json) |
| physical_constrained_terminal | rejected_native_t0 | [physical_native_development_last.json](results/physical_native_development_last.json) |
| native_commit_fit | rejected_development_unscaled | [native_commit_fit_development.json](results/native_commit_fit_development.json); [native_commit_calibration.json](results/native_commit_calibration.json) |
| native_commit_calibrated_v1 | rejected_native_development | [native_commit_calibrated_development.json](results/native_commit_calibrated_development.json); [native_commit_calibration.json](results/native_commit_calibration.json); [physical_native_calibrated_development.json](results/physical_native_calibrated_development.json) |
| native_feedback_diagnostic_v1 | mechanism_supported_scoped | [native_feedback_v1_development.json](results/native_feedback_v1_development.json) |
| contact_action_phase_v1 | rejected_development | [contact_action_phase_development.json](results/contact_action_phase_development.json); [contact_text_signal.json](results/contact_text_signal.json) |
| physical_output_stream_v1 | accepted_scoped | [physical_native_output_stream_development.json](results/physical_native_output_stream_development.json); [physical_native_output_stream_confirmation_D.json](results/physical_native_output_stream_confirmation_D.json); [native_probability_output_stream_confirmation_D.json](results/native_probability_output_stream_confirmation_D.json) |
| physical_event_combination_v1 | rejected_development | [integrated_native_development.json](results/integrated_native_development.json) |
| decoded_event_v1 | confirmation_running | [decoded_event_fit_development.json](results/decoded_event_fit_development.json); [decoded_event_native_development.json](results/decoded_event_native_development.json) |
| physical_event_fit | rejected_native_development | [integrated_native_eventfit_development.json](results/integrated_native_eventfit_development.json); [event_physical_metric_audit.json](results/event_physical_metric_audit.json) |
| contact_style_mixture | rejected_confirmation | [contact_prior_dispersion.json](results/contact_prior_dispersion.json); [contact_style_development.json](results/contact_style_development.json); [contact_style_confirmation_I.json](results/contact_style_confirmation_I.json) |
| contact_style_text_gate | rejected_development | [contact_style_gate_development.json](results/contact_style_gate_development.json) |
| event_physical_mean | rejected_development | [event_physical_mean_development.json](results/event_physical_mean_development.json); [event_physical_mean_calibration.json](results/event_physical_mean_calibration.json) |
| event_physical_capacity | diagnostic_supported | [event_physical_capacity.json](results/event_physical_capacity.json) |
| pose_physical | running | [pose_physical_protocol.json](pose_physical_protocol.json) |
| decoded_event_v1 | accepted_scoped | [decoded_event_native_confirmation_G.json](results/decoded_event_native_confirmation_G.json) |
| pose_physical | rejected_development | [pose_physical_development.json](results/pose_physical_development.json); [pose_physical_calibration.json](results/pose_physical_calibration.json) |
| geometry_anatomical_reference_audit | diagnostic_supported | [geometry_anatomical_audit.json](results/geometry_anatomical_audit.json); [geometry_nuisance_audit.json](results/geometry_nuisance_audit.json); [geometry_anatomy_fixtures.json](results/geometry_anatomy_fixtures.json); [geometry_text_audit.json](results/geometry_text_audit.json) |
| native_event_readout | accepted_scoped | [native_event_rollout_confirmation_J.json](results/native_event_rollout_confirmation_J.json); [native_event_development.json](results/native_event_development.json) |
| geometry_effective_vs_anatomical | diagnostic_supported | [geometry_crosscrop.json](results/geometry_crosscrop.json); [geometry_effective_pitch.json](results/geometry_effective_pitch.json); [geometry_signal_nuisance.json](results/geometry_signal_nuisance.json); [geometry_anatomical_generation_development_24.json](results/geometry_anatomical_generation_development_24.json) |
| fixed_anatomy_as_deployment_prior | rejected_scoped | [geometry_anatomical_generation_confirmation_K_64.json](results/geometry_anatomical_generation_confirmation_K_64.json); [geometry_sensor_confirmation.json](results/geometry_sensor_confirmation.json); [geometry_contact_factorial_confirmation.json](results/geometry_contact_factorial_confirmation.json); [geometry_sensor_text_confirmation.json](results/geometry_sensor_text_confirmation.json) |
| geometry_ground_loading | rejected_full_replacement | [geometry_ground_loading_fit.json](results/geometry_ground_loading_fit.json); [geometry_ground_loading_confirmation.json](results/geometry_ground_loading_confirmation.json) |
| geometry_height_calibration | rejected_screen | [geometry_height_calibration_fit.json](results/geometry_height_calibration_fit.json); [geometry_height_calibration_confirmation.json](results/geometry_height_calibration_confirmation.json); [geometry_height_calibration_development.json](results/geometry_height_calibration_development.json) |
| geometry_physical_factorial | diagnostic_supported | [geometry_physical_factorial_confirmation.json](results/geometry_physical_factorial_confirmation.json); [geometry_plan_mediation.json](results/geometry_plan_mediation.json) |
| native_event_physical_combination_v1 | rejected_development | [native_event_physical_combined_development.json](results/native_event_physical_combined_development.json); [native_event_physical_integration_protocol.json](native_event_physical_integration_protocol.json) |
| native_physical_gradient_coherence | diagnostic_supported | [native_physical_gradient_coherence_checked.json](results/native_physical_gradient_coherence_checked.json); [native_gradient_precision_check.json](results/native_gradient_precision_check.json) |
| native_event_physical_v1 | confirmation_running | [native_event_physical_terminal_development.json](results/native_event_physical_terminal_development.json); [native_physical_text_protocol.json](native_physical_text_protocol.json) |
| native_event_physical_v1 | confirmation_L_pass | [native_event_physical_terminal_confirmation_L.json](results/native_event_physical_terminal_confirmation_L.json) |
| native_event_physical_v1 | rejected_caption_regression | [native_physical_text_M.json](results/native_physical_text_M.json); [native_physical_text_M_decomposition.json](results/native_physical_text_M_decomposition.json); [native_physical_scale_screen.json](results/native_physical_scale_screen.json) |
| native_contact_event_contract | diagnostic_supported | [native_contact_event_contract_N.json](results/native_contact_event_contract_N.json); [native_event_error_breakdown.json](results/native_event_error_breakdown.json) |
| native_absolute_event_v1 | screen_failed_pending_calibration | [native_absolute_event_fit.json](results/native_absolute_event_fit.json); [native_absolute_event_development.json](results/native_absolute_event_development.json) |
| geometry_canonical | rejected_development | [geometry_canonical.json](results/geometry_canonical.json) |
| native_absolute_event_v1 | invalid_native_equivalence | [native_absolute_event_development.json](results/native_absolute_event_development.json); [native_absolute_event_calibration.json](results/native_absolute_event_calibration.json); [native_joint_event_ladder.json](results/native_joint_event_ladder.json) |
| geometry_p3_gradient_paths | diagnostic_supported | [geometry_p3_gradient_paths.json](results/geometry_p3_gradient_paths.json) |
| native_absolute_event_v2 | rejected_development | [native_absolute_event_development_v2.json](results/native_absolute_event_development_v2.json); [native_absolute_event_calibration_v2.json](results/native_absolute_event_calibration_v2.json); [native_event_error_breakdown_v2.json](results/native_event_error_breakdown_v2.json); [native_joint_event_ladder_n4_v2.json](results/native_joint_event_ladder_n4_v2.json) |
| native_oracle_distill_v2 | rejected_calibration | [native_joint_event_ladder_n32_v2.json](results/native_joint_event_ladder_n32_v2.json); [native_oracle_distill_expanded_calibration_v2.json](results/native_oracle_distill_expanded_calibration_v2.json) |
| native_oracle_task_fit | rejected_calibration | [native_oracle_task_fit.json](results/native_oracle_task_fit.json); [native_oracle_task_train.json](results/native_oracle_task_train.json); [native_oracle_task_calibration.json](results/native_oracle_task_calibration.json) |
| contact_loading_projection | numerically_inconclusive | [contact_loading_projection_development.json](results/contact_loading_projection_development.json) |
| contact_loading_original_odds | rejected_development | [contact_loading_markov_development.json](results/contact_loading_markov_development.json) |
| contact_loading_temporal_scaled | rejected_development | [contact_loading_temporal_fit.json](results/contact_loading_temporal_fit.json); [contact_loading_temporal_calibrated_development.json](results/contact_loading_temporal_calibrated_development.json) |
| contact_loading_temporal_v1 | accepted_scoped | [contact_loading_temporal_v1.json](repairs/contact_loading_temporal_v1.json); [contact_loading_constant_calibrated_confirmation.json](results/contact_loading_constant_calibrated_confirmation.json) |
| contact_loading_fine_lift | rejected_development | [contact_loading_lift_development.json](results/contact_loading_lift_development.json) |
| native_oracle_scale | rejected_development | [native_oracle_scale_calibration.json](results/native_oracle_scale_calibration.json); [native_oracle_scale_development.json](results/native_oracle_scale_development.json); [native_oracle_support.json](results/native_oracle_support.json) |
| native_oracle_root_contract | rejected_development | [native_oracle_root_contract_development.json](results/native_oracle_root_contract_development.json); [native_oracle_horizontal_contract_development.json](results/native_oracle_horizontal_contract_development.json) |
| contact_ground_reference_v1 | rejected_confirmation | [contact_ground_calibration_development.json](results/contact_ground_calibration_development.json); [contact_ground_calibration_confirmation.json](results/contact_ground_calibration_confirmation.json) |
| native_oracle_horizontal_fit | rejected_development | [native_oracle_horizontal_fit.json](results/native_oracle_horizontal_fit.json); [native_oracle_horizontal_fit_development.json](results/native_oracle_horizontal_fit_development.json) |
| native_head_ridge | rejected_calibration | [native_head_fit.json](results/native_head_fit.json); [native_head_calibration.json](results/native_head_calibration.json) |
| native_head_physical_fit | rejected_calibration | [native_head_physical_fit.json](results/native_head_physical_fit.json); [native_head_physical_train.json](results/native_head_physical_train.json); [native_head_physical_calibration.json](results/native_head_physical_calibration.json) |
| native_head_expanded | not_fitted_evidence_redirect | [oracle_feature_transfer.json](results/oracle_feature_transfer.json) |
| native_structured_expanded | rejected_development | [native_structured_expanded_calibration.json](results/native_structured_expanded_calibration.json); [native_structured_root_contract_development.json](results/native_structured_root_contract_development.json) |
| native_structured_root_contract | rejected_development | [native_structured_root_contract_calibration.json](results/native_structured_root_contract_calibration.json); [native_structured_root_contract_development.json](results/native_structured_root_contract_development.json) |
| native_structured_bone_contract | native_confirmation_pass_scoped_pending_caption | [native_structured_bone_contract_development.json](results/native_structured_bone_contract_development.json); [native_structured_bone_native_development.json](results/native_structured_bone_native_development.json); [native_structured_bone_native_confirmation_P.json](results/native_structured_bone_native_confirmation_P.json) |
| native_structured_bone_contract | rejected_confirmation_Q | [native_structured_bone_caption_Q.json](results/native_structured_bone_caption_Q.json) |
| structured_latent_feedback | rejected_development | [structured_latent_transfer_development.json](results/structured_latent_transfer_development.json); [structured_latent_feedback.json](results/structured_latent_feedback.json) |
| structured_posterior_v1 | rejected_development | [structured_posterior_native_development.json](results/structured_posterior_native_development.json) |
| structured_speed_v1 | rejected_development | [structured_speed_native_development.json](results/structured_speed_native_development.json) |
| structured_clearance_v1 | rejected_development | [structured_clearance_native_development.json](results/structured_clearance_native_development.json) |
| structured_margin_v1 | rejected_development | [structured_margin_native_development.json](results/structured_margin_native_development.json) |
| structured_nonlinear_v1 | rejected_development | [structured_nonlinear_native_development.json](results/structured_nonlinear_native_development.json) |
| native_capacity_ladder | rejected_training_capacity | [native_capacity_ladder.json](results/native_capacity_ladder.json) |
| native_reverse_fit | rejected_noise_screen | [native_reverse_fit.json](results/native_reverse_fit.json) |
| native_reverse_contract | rejected_noise_screen | [native_reverse_contract.json](results/native_reverse_contract.json) |
| native_reverse_preserved | rejected_noise_screen | [native_reverse_preserved.json](results/native_reverse_preserved.json) |
| native_reverse_root | accepted_scoped_capacity | [native_reverse_root.json](results/native_reverse_root.json) |
| native_capacity_transfer | rejected_transfer | [native_capacity_transfer.json](results/native_capacity_transfer.json) |
| native_two_source_fit | rejected_noise_screen | [native_two_source_fit.json](results/native_two_source_fit.json) |
| native_second_source_fit | rejected_noise_screen | [native_second_source_fit.json](results/native_second_source_fit.json) |
| native_second_condition_fit | rejected_development | [native_second_condition_fit.json](results/native_second_condition_fit.json); `native_second_condition_fit.py` |
| geometry_sensor_cache_parity | accepted_scoped | [geometry_sensor_parity.json](results/geometry_sensor_parity.json); `geometry_sensor_parity.py` |
| native_second_exact_capacity | partial_capacity | [native_second_exact_capacity.json](results/native_second_exact_capacity.json); `native_second_exact_capacity.py` |
| native_second_reverse_root | rejected_development | [native_second_reverse_root.json](results/native_second_reverse_root.json); `native_second_reverse_root.py` |
| native_second_boundary | rejected_development | [native_second_boundary.json](results/native_second_boundary.json); `native_second_boundary.py` |
| native_second_preserve | partial_capacity | [native_second_preserve.json](results/native_second_preserve.json); `native_second_preserve.py` |
| native_second_counterfactual | partial_capacity | [native_second_counterfactual.json](results/native_second_counterfactual.json); `native_second_counterfactual.py` |
| native_two_source_boundary | rejected_development | [native_two_source_boundary.json](results/native_two_source_boundary.json); `native_two_source_boundary.py` |
| native_two_source_caption | rejected_development | [native_two_source_caption.json](results/native_two_source_caption.json); `native_two_source_caption.py` |
| native_teacher_distill | rejected_development | [native_teacher_distill.json](results/native_teacher_distill.json); `native_teacher_distill.py` |
| native_teacher_schedule_trace | accepted_scoped | [native_teacher_schedule_trace.json](results/native_teacher_schedule_trace.json); `native_teacher_schedule_trace.py` |
| native_teacher_paired | rejected_development | [native_teacher_paired.json](results/native_teacher_paired.json); `native_teacher_paired.py` |
| native_teacher_gradient | accepted_scoped | [native_teacher_gradient.json](results/native_teacher_gradient.json); `native_teacher_gradient.py` |
| native_teacher_reverse_init | rejected_development | [native_teacher_reverse_init.json](results/native_teacher_reverse_init.json); `native_teacher_reverse_init.py` |
| native_teacher_condition_only | rejected_development | [native_teacher_condition_only.json](results/native_teacher_condition_only.json); `native_teacher_condition_only.py` |
| native_teacher_accumulated | rejected_development | [native_teacher_accumulated.json](results/native_teacher_accumulated.json); `native_teacher_accumulated.py` |
| native_teacher_latent_only | partial_capacity | [native_teacher_latent_only.json](results/native_teacher_latent_only.json); `native_teacher_latent_only.py` |
| native_teacher_full_schedule | rejected_development | [native_teacher_full_schedule.json](results/native_teacher_full_schedule.json); `native_teacher_full_schedule.py` |
| native_teacher_source_transfer | rejected_development | [native_teacher_source_transfer.json](results/native_teacher_source_transfer.json); `native_teacher_source_transfer.py` |
| contact_loading_prior_v1 | accepted_scoped | [contact_loading_prior_confirmation_matched.json](results/contact_loading_prior_confirmation_matched.json); `repairs/contact_loading_prior.py` |
| contact_loading_prior_native | rejected_development | [contact_loading_prior_native.json](results/contact_loading_prior_native.json); `contact_loading_prior_native.py` |
| contact_loading_prior_response | accepted_scoped | [contact_loading_prior_response.json](results/contact_loading_prior_response.json); `contact_loading_prior_response.py` |
