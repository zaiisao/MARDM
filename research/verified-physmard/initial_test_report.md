# Frozen v1 initial production-behavior report

- Frozen archive SHA-256: `7d26b602392006af30f7aeb5037672668b64cb784ba483a391130e2eb74e30b0`
- Frozen internal manifest: all 13 entries verified before execution.
- Suite source: `frozen_suite_v1/tests_independent/test_unit.py` (unmodified).
- Environment: `/home/sogang/mnt/db_2/anaconda3/envs/MARDM/bin/python`
- Command: `PYTHONPATH="$PWD:/tmp/physmard_frozen_suite_v1/frozen_suite" python -m pytest -q .../tests_independent/test_unit.py --junitxml=/tmp/physmard_initial_junit.xml`
- Result: **17 passed, 7 failed** (24 cases total). No skips.

## Every initial failure

| Test / contract | Expected | Actual before corrective changes | Classification |
|---|---|---|---|
| `test_kin`, KIN | float64 recovered world joints equal the independent RIC construction at `1e-9/1e-7` | `RuntimeError: Index put requires the source and destination dtypes match, got Float ... Double` in `utils/motion_process.py:73` | Production dtype bug in recovery helper |
| `test_sem`, SEM | Scalar classifier returns the ABI's FREE=0, STICK=1, SLIDE=2 for all 49 pairs | Facade raised `TypeError` because the production classifier correctly returns a Python enum integer and `torch.where` was applied to it | Facade-only scalar ABI mapping defect |
| `test_chain[2-1]`, CHAIN | Forward and scan log partitions agree for `F=1`; value is `logsumexp(init + node[0])` | Scan implementation raised `IndexError: index -1 is out of bounds` on the empty transition axis | Production one-frame scan bug |
| `test_compose[J2]`, OBJ | With signed evidence `C=7`, `A-C+D=7`; gradient `[1,0,-1,1]` | `compose_joint_objective` received `+C` although its production ABI takes an already-negated measurement term; result was 21 | Facade sign-convention mismatch; production caller convention is explicit |
| `test_compose[J3]`, OBJ | With signed evidence `C=7`, `A+B-C+D=12`; gradient `[1,1,-1,1]` | Same sign mismatch; result was 26 | Facade sign-convention mismatch |
| `test_weak_counts`, WEAK | Add-one normalized categorical counts: initial logs `[-1.5041,-2.1972,...]`; transition rows normalized by counts | New production helper returned `[-1.3453,-2.3453,...]`, i.e. softmax of count values rather than normalized count frequencies | Defect in the newly exposed helper; historical training initialization itself sets `log(counts)` logits |
| `test_proxy`, PROXY | DDIM result preserves the mock input shape `[1]` and expected value/gradient | Numerical value and gradient matched, but PIDM utility returned shape `[1,1]` due its batch-feature coefficient broadcasting | Facade rank adapter mismatch for the test's rank-1 toy input |

The JUnit XML and full console log were emitted to `/tmp` during the baseline run. The table above preserves every failed case, its expected contract, actual result, and attribution. No frozen expected value was changed.
