"""Check regenerated old-J3 visual clips against archived paired metrics."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.motion_process import recover_from_ric
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,classify_contact_transitions,STICK
def main():
 p=argparse.ArgumentParser();p.add_argument('--evaluation',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 ev=Path(a.evaluation)
 rows=[json.loads(l) for l in (ROOT/'research/physical-likelihood-transfer/per_motion_results.jsonl').open()]
 old={r['panel_index']:r['sticking_speed_cm_s']['mean'] for r in rows if r['source']=='full_MAR_generation' and r['generator_checkpoint']=='J3' and r['generator_weights']=='ema' and r['condition_mode']=='teacher_conditioned' and r['CFG']==1 and r['seed_slot']==0 and r['calibration']=='J3_common'}
 em=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy')
 es=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy')
 checks=[]
 for file in sorted((ev/'visual_arrays').glob('group_*.npz')):
  with np.load(file) as z:
   for j,idx in enumerate(z['indices']):
    n=int(z['lengths'][j]);motion=torch.tensor(z['old'][j:j+1,:n]*es+em).float()
    joints=recover_from_ric(motion,22)[0];ankle=joints[:,[7,8]].transpose(0,1);toe=joints[:,[10,11]].transpose(0,1)
    pts=support_point_positions(ankle,toe,torch.tensor(z['geometry'][j]).reshape(2,6))
    states=torch.tensor(z['states'][j,:,:n]).long();dest=support_indices(states[:,1:])
    index=dest[...,None,None].expand(-1,-1,1,3)
    delta=pts[:,1:].gather(2,index).squeeze(2)-pts[:,:-1].gather(2,index).squeeze(2)
    stick=classify_contact_transitions(states[:,:-1],states[:,1:])==STICK
    value=float(torch.linalg.vector_norm(delta[...,(0,2)],dim=-1)[stick].mean()*2000) if stick.any() else None
    checks.append({'panel_index':int(idx),'archived':old.get(int(idx)),'regenerated':value,
                   'absolute_error':abs(value-old[int(idx)]) if value is not None and old.get(int(idx)) is not None else None})
 Path(a.out).write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':main()
