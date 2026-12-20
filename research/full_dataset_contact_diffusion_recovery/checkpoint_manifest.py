"""Hash immutable milestone checkpoints and record dependencies."""
import json
from research.full_dataset_contact_diffusion_recovery.common import *
paths={**{f'ema_{s}':STORE/f'step_{s:05d}.pt' for s in (0,1000,3000,5000,10000)},
       **{f'raw_{s}':STORE/f'raw_{s:05d}.pt' for s in (1000,3000,5000,10000)},
       'P0':P0,'base':BASE,'AE':AE,'arm_c_posterior':C1,'arm_c_prior':C2,
       'J3_reference':Path('/disk4/jaehoon/physmard_contact_likelihood_recovery_20261217/J3/checkpoint_001000.pt'),
       'semantic_evaluator':Path('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar')}
out={}
for key,p in paths.items():
    print('hashing',key,flush=True)
    out[key]=dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
(OUT/'CHECKPOINT_MANIFEST.json').write_text(json.dumps(out,indent=2)+'\n')
