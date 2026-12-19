"""Native DDPM/MAR generation on a fixed validation panel. Resume by setting."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from eval_common import *
from utils.evaluators import MotionCLIP

@torch.no_grad()
def generation_panel(device,mean,std):
 rows,x,lens=panel_data(device,mean,std)
 rows=[dict(r) for r in rows]
 d=Path(DATA)/'HumanML3D'
 for name in ('005876','013244','011220'):
  if any(str(r.get('source_id','')).lstrip('M')==name or r['motion_id'].lstrip('M')==name for r in rows):
   raise ValueError('duplicate sliding source '+name)
  raw=np.load(d/'new_joint_vecs'/(name+'.npy')).astype('float32')
  n=min(196,len(raw)//4*4)
  caps=[q.split('#')[0] for q in (d/'texts'/(name+'.txt')).read_text().splitlines()
        if len(q.split('#'))>=4 and q.split('#')[2:4]==['0.0','0.0']]
  cap=next((q for q in caps if 'slid' in q.lower() or 'shuffl' in q.lower()),caps[0])
  xx=torch.zeros(1,x.shape[1],x.shape[2],device=device)
  xx[0,:n]=(torch.tensor(raw[:n,:67],device=device)-mean)/std
  x=torch.cat((x,xx));lens=torch.cat((lens,torch.tensor([n],device=device)))
  rows.append(dict(motion_id=name,caption=cap,category='sliding',frames=n))
 return rows,x,lens

def manual_plans(states,rows,lens):
 result=states.clone();shift=states.clone()
 for i,(r,n) in enumerate(zip(rows,lens.tolist())):
  cat=r['category']
  pattern={'stationary':[1], 'walking':[0,5,3,1,1,3,5],
    'running':[0,0,5,3,5,0], 'jumping':[0,0,0,5,3,1,3,5],
    'sliding':[2], 'dancing':[0,5,3,1,2,3,5]}.get(cat,[0,5,3,1,3,5])
  for side in range(2):
   phase=torch.arange(n,device=states.device)/n+(0 if cat=='jumping' else side*.5)
   p=torch.tensor(pattern,device=states.device)
   result[i,side,:n]=p[((phase%1)*len(p)).long()]
   shift[i,side,:n]=p[(((phase-.25)%1)*len(p)).long()]
 return result,shift

def load_arm(model,arm,variant):
 if arm=='P0':return
 cp=torch.load(Path(OUT)/arm/'step_1000.pt',map_location='cpu',weights_only=False)
 if cp['step']!=1000:raise ValueError('incomplete training')
 inc=model.load_state_dict(cp[variant],strict=False)
 if inc.unexpected_keys:raise ValueError(inc.unexpected_keys)

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['P0','A','B','C','D'],required=True)
 p.add_argument('--device',default='cuda:0');a=p.parse_args()
 device=torch.device(a.device);torch.cuda.set_device(device);torch.cuda.set_per_process_memory_fraction(.38,device)
 torch.set_num_threads(2)
 model,post,ae,mean,std,names=init(device,False)
 rows,x,lens=generation_panel(device,mean,std);caps=[r['caption'] for r in rows]
 seed(SEED+500);gs=plans(model,post,x,lens,mean,std,caps,SEED+500)
 manual,shift=manual_plans(gs['recorded'][1],rows,lens)
 geom=gs['recorded'][0]
 conditions={'recorded':gs['recorded'],'text':gs['text'],'manual':(geom,manual),
             'manual_shifted':(geom,shift)}
 # Same external plans for every arm and weight variant.
 clipmodel=MotionCLIP(67).to(device).eval().requires_grad_(False)
 ck=torch.load('/disk1/jaehoon/MARDM/checkpoints/t2m/text_mot_match_clip/model/finest.tar',
               map_location='cpu',weights_only=False)
 clipmodel.load_state_dict(ck['contrast_model']);del ck
 et=F.normalize(clipmodel.encode_text(caps),dim=-1)
 em=torch.tensor(np.load(Path(EM)/'eval_mean.npy'),device=device).float()
 es=torch.tensor(np.load(Path(EM)/'eval_std.npy'),device=device).float()
 root=Path(OUT)/'evaluation'/a.arm;root.mkdir(parents=True,exist_ok=True)
 (root/'panel.json').write_text(json.dumps(rows,indent=2)+'\n')
 variants=['ema'] if a.arm=='P0' else ['raw','ema']
 # Keep the initial state for variant reload; raw and EMA cover all trainable parameters.
 for variant in variants:
  load_arm(model,a.arm,variant);model.eval()
  for cfg in (1.,4.5):
   for condition,(g,s) in conditions.items():
    for draw in (0,1):
     tag=f'{variant}_cfg{cfg:g}_{condition}_seed{draw}'
     dest=root/(tag+'.jsonl')
     if dest.exists() and len(dest.read_text().splitlines())==len(rows):continue
     seed(SEED+10000+draw)
     priority=torch.rand(len(rows),int(lens.max())//4,device=device)
     seed(SEED+20000+draw)
     latent=model.generate(caps,lens//4,18,cfg,temperature=1.,geometry=g,
               contact_states=s[...,:int(lens.max())],initial_priorities=priority)
     decoded=ae.decode_for_valid_lengths(latent,lens//4)
     evalnorm=(decoded*std+mean-em)/es
     emov=F.normalize(clipmodel.encode_motion(evalnorm,lens),dim=-1)
     semantic=(emov*et).sum(-1).cpu().tolist()
     padded=F.pad(decoded,(0,0,0,x.shape[1]-decoded.shape[1]))
     ankle,toe=motion_feet(padded,lens,mean,std)
     seed(SEED+30000+draw)
     ig,ist,*_=joint_posterior_terms(post,ankle,toe,lens,model.encode_text(caps))
     y=decoded.cpu();gc=g.cpu();sc=s.cpu();ig=ig.cpu();ist=ist.cpu()
     mc,sd=mean.cpu(),std.cpu()
     records=[]
     for i,r in enumerate(rows):
      fixed=measure(y[i],gc[i],sc[i],lens[i],mc,sd)
      inferred=measure(y[i],ig[i],ist[i],lens[i],mc,sd)
      n=int(lens[i])
      alternate=None
      if condition in ('manual','manual_shifted'):
       other=shift if condition=='manual' else manual
       alt=measure(y[i],gc[i],other[i].cpu(),lens[i],mc,sd)
       alternate={k:alt[k] for k in ('contact_height_agreement','contact_timing_s','stick_cm_s')}
      records.append(dict(motion_id=r['motion_id'],category=r['category'],frames=n,arm=a.arm,
       weights=variant,cfg=cfg,condition=condition,draw=draw,metrics=fixed,alternate=alternate,
       inferred={k:inferred[k] for k in ('stick_cm_s','grounded_stick_cm_s','occupancy','contact_height_agreement')},
       clip_cosine=semantic[i],reference_mse=float((y[i,:n]-x[i,:n].cpu()).square().mean()) if condition=='recorded' else None))
     tmp=dest.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records));tmp.replace(dest)
     if variant=='ema' and cfg==1 and condition in ('recorded','manual') and draw==0:
      idx=[next(i for i,r in enumerate(rows) if r['category']==cat) for cat in ('stationary','walking','running','jumping','sliding')]
      np.savez_compressed(root/(tag+'_examples.npz'),motion=y[idx].numpy(),geometry=gc[idx].numpy(),
         states=sc[idx].numpy(),lengths=lens[idx].cpu().numpy(),
         ids=np.array([rows[i]['motion_id'] for i in idx]),mean=mc.numpy(),std=sd.numpy())
     print(a.arm,tag,flush=True)
if __name__=='__main__':main()
