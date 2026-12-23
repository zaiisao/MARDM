"""Extended timestep-range gradient diagnostics from raw milestone checkpoints."""
import argparse,json,random
from pathlib import Path
import numpy as np,torch
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from run import AE,NORM,POST,DATA,STEPS,seed,dataset,grad_audit

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--arm',required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
 dev=torch.device(a.device);torch.cuda.set_device(dev);torch.set_num_threads(2);seed(3407)
 data=Path(DATA);mean_np=np.load(data/'Mean.npy').astype('float32');std_np=np.load(data/'Std.npy').astype('float32');mean=torch.tensor(mean_np,device=dev);std=torch.tensor(std_np,device=dev)
 val=dataset('val',mean_np,std_np)
 norm=np.load(NORM);ae=AE_models['AE_Model'](input_width=67).to(dev).eval();ae.load_state_dict(torch.load(AE,map_location=dev,weights_only=False)['model']);ae.requires_grad_(False)
 post=ContactModel().to(dev).eval();post.load_state_dict(torch.load(POST,map_location=dev,weights_only=True)['state_dict']);post.requires_grad_(False)
 for step in STEPS:
  ckpath=a.root/a.arm/f'step_{step:04d}.pt'
  if not ckpath.exists():continue
  seed(3407);model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',temporal_stride=ae.temporal_stride,contact_model=post).to(dev).eval()
  ck=torch.load(ckpath,map_location=dev,weights_only=False);missing,unexpected=model.load_state_dict(ck['mardm'],strict=False)
  if unexpected or any(not x.startswith('clip_model.') for x in missing):raise RuntimeError((missing,unexpected))
  model.clip_model.eval(); model.requires_grad_(True);model.clip_model.requires_grad_(False)
  rows=grad_audit(model,ae,post,val,mean,std,float(ck['config']['c_pidm']) if 'config' in ck else float(json.loads((a.root/a.arm/'config.json').read_text())['c_pidm']),step,dev,norm)
  (a.root/a.arm/f'grad_extended_{step:04d}.json').write_text(json.dumps(rows,indent=2)+'\n')
  del rows,ck,model;torch.cuda.empty_cache();print(a.arm,step,'extended gradient audit done',flush=True)
if __name__=='__main__':main()
