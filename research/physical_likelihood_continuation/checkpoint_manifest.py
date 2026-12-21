"""Hash source and saved continuation checkpoints."""
import json
from research.physical_likelihood_continuation.common import STORE,OUT,SOURCE,sha,ROOT
paths={'source_resume':SOURCE,'initial_ema':STORE/'step_00000.pt',
       'final_raw':STORE/'raw_00500.pt','final_ema':STORE/'step_00500.pt','final_resume':STORE/'resume.pt'}
old=json.loads((ROOT/'research/full_dataset_contact_diffusion_recovery/CHECKPOINT_MANIFEST.json').read_text())
result={k:dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for k,p in paths.items()}
result['frozen_dependencies']={k:old[k] for k in ('P0','base','AE','arm_c_posterior','arm_c_prior','semantic_evaluator')}
(OUT/'CHECKPOINT_MANIFEST.json').write_text(json.dumps(result,indent=2)+'\n')
