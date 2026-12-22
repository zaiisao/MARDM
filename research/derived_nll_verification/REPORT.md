# Derived NLL verification

The supplied patch was applied unchanged to 64d1fc2. The requested commands ran sequentially with fail-fast execution in the MARDM environment. Offline math passed, the full suite passed 172 tests (16 dependency deprecation warnings), and the CUDA 2 run completed exactly 25 updates. Initial evaluation rows matched the archived baseline exactly. No recalibration or further training was performed.

The raw model did not cross the 30% severe movement threshold relative to initialization. On moving sources, root speed changed from 0.432 to 0.317 m/s (paired 95% CI for change [-0.167, -0.071], n=32), and swing from 1.112 to 0.853 m/s (CI [-0.365, -0.159], n=31). Sticking speed fell from 41.04 to 25.96 cm/s (CI [-18.63, -11.39], n=30), and drift from 16.91 to 11.53 cm. Event F1 rose from 0.237 to 0.281 with an interval spanning zero.

Against the matched native-only update-25 control, root and swing remained lower. Sticking speed was 26.29 versus 25.96 cm/s (paired CI [-4.72, 3.66]), while contact F1 improved from 0.149 to 0.290 (CI [0.069, 0.213], n=31). This short exposed-panel run does not establish motion-preserving success. The objective uses a point-estimate surrogate, not exact global MAR likelihood.

See results/outcome.json for all raw/EMA paired comparisons, results/train_log.jsonl for per-update loss and gradient evidence, and results/checkpoint_manifest.json for the server checkpoint. Full per-source evaluations and test logs are included. The checkpoint and larger visualization artifacts remain on server storage.
