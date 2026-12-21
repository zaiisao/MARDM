"""Copy compact audit outputs from server storage into the experiment."""
import shutil
from research.physical_likelihood_continuation.common import OUT,STORE
src=STORE/'jacobian';dst=OUT/'jacobian';dst.mkdir(exist_ok=True)
for name in ('run.json','summary.json','cases.jsonl','sensitivity_by_edit.csv'):
    shutil.copy2(src/name,dst/name)
