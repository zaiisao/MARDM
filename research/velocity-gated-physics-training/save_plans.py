"""Archive the fixed evaluation plans used by native generation."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from evaluate import generation_panel,manual_plans
from eval_common import plans
from vg_common import *
@torch.no_grad()
def main():
 device=torch.device('cuda:0');torch.cuda.set_device(device)
 torch.cuda.set_per_process_memory_fraction(.38,device);torch.set_num_threads(2)
 model,post,ae,mean,std,names=init(device,False)
 rows,x,lens=generation_panel(device,mean,std);caps=[r['caption'] for r in rows]
 seed(SEED+500);p=plans(model,post,x,lens,mean,std,caps,SEED+500)
 manual,shift=manual_plans(p['recorded'][1],rows,lens)
 arrays=dict(recorded_geometry=p['recorded'][0],recorded_states=p['recorded'][1],
             text_geometry=p['text'][0],text_states=p['text'][1],manual_states=manual,
             manual_shifted_states=shift,lengths=lens)
 dest=Path(OUT)/'evaluation_plans.npz'
 np.savez_compressed(dest,**{k:v.cpu().numpy() for k,v in arrays.items()},
                     motion_ids=np.array([r['motion_id'] for r in rows]))
 hashes={k:hashlib.sha256(v.cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in arrays.items()}
 (Path(OUT)/'evaluation_plan_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
 print(dest)
if __name__=='__main__':main()
