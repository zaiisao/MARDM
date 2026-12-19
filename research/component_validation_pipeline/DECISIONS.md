# Diagnostic decisions

- Geometry prior coverage was 39.4% on 64 sources at the nominal 95% ellipsoid. Compare mean and covariance KL components and run synthetic geometry controls. This does not establish anatomical error in real recordings.
- Initial planted-foot fixtures used an inconsistent pitch. A refined fixture uses the geometry-derived flat angle and separately grounds the toe for roll. The planted and airborne synthetic cases then each recover the intended state on all 80 frames. Sliding remains ambiguous under the full prior and likelihood.
- The contact prior scores posterior paths slightly better with correct text. Compare against a stationary empirical transition control on 40 non-diagnostic sources and examine duration and bilateral summaries. This score shares the model's posterior labels.
- Teacher-forced conditioning is tested with matched q-noise and masks. Native reverse traces capture clean predictions separately from noisy states. No inference-stage causal decomposition is assumed.
