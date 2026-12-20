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
