"""Matched native generation, with optional non-invasive clean-prediction trace."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from physical import save_observations
from unittest.mock import patch

def setup(n):
 z=dict(np.load(STORE/f'plans_{n}.npz'))
 return {k:torch.from_numpy(v) for k,v in z.items()}

@torch.inference_mode()
def run(n,which,mode,cfg,draw,trace=False):
 device=seed_device();model,post,ae=models(device,which)
 z=setup(n);rows=panel(n);sc=json.loads((STORE/f'scales_{n}.json').read_text())
 label=f'gen_{n}_{which}_{mode}_cfg{cfg:g}_d{draw}'+('_trace' if trace else '')
 folder=STORE/label;folder.mkdir(exist_ok=True)
 selected=[0,3,6,9,12,15,18] if trace else list(range(n))
 count=len(selected)
 for start in range(0,count,4):
  dest=folder/f'batch_{start:03d}.npz'
  if dest.exists():continue
  end=min(start+4,count);ix=selected[start:end]
  l=z['lengths'][ix].to(device);m=z['mean'];sd=z['std']
  g=z['prior_geometry' if mode=='prior' else 'geometry'][ix].to(device)
  key={'correct':'states','manual':'manual','shifted':'shifted','shuffled':'shuffled','absent':'states','prior':'prior_states'}[mode]
  s=z[key][ix].to(device);caps=[rows[i]['caption'] for i in ix]
  seed(SEED+10000*draw+start)
  priorities=torch.rand(len(l),int((l//4).max()),device=device)
  # The absent intervention retains geometry and removes only state embeddings.
  hook=None
  if mode=='absent' and which=='released':raise ValueError('released model has no contact conditioning')
  if mode=='absent':
   hook=model.contact_adapter.register_forward_hook(lambda mod,inp,out:(out[0],torch.zeros_like(out[1]),out[2]))
  snapshots=[];stage=[-1];current={}
  kwargs={} if which=='released' else dict(geometry=g.reshape(-1,12),contact_states=s[:,:,:4*int((l//4).max())])
  if trace:
   original_forward=model.forward_with_CFG
   original_pm=model.DiffMLPs.gen_diffusion.p_mean_variance
   def forward(*args,**kw):
    stage[0]+=1
    current['base']=args[0].clone();current['mask']=kw['mask']
    ans=original_forward(*args,**kw)
    if stage[0] in (0,8,17):snapshots.append((f'mar{stage[0]}_sample',ans.clone()))
    return ans
   def pm(fn,x,t,*args,**kw):
    ans=original_pm(fn,x,t,*args,**kw)
    ti=int(t[0])
    if stage[0] in (0,8,17) and ti in (0,25,49):
     # Store token clean estimates separately from the noisy diffusion state.
     base=current['base'].clone();mask=current['mask']
     base[mask]=ans['pred_xstart'][:int(mask.sum())]
     snapshots.append((f'mar{stage[0]}_t{ti}_xstart',base))
    return ans
   with patch.object(model,'forward_with_CFG',forward),patch.object(model.DiffMLPs.gen_diffusion,'p_mean_variance',pm):
    lat=model.generate(caps,l//4,18,cfg,initial_priorities=priorities,**kwargs)
  else:
   lat=model.generate(caps,l//4,18,cfg,initial_priorities=priorities,**kwargs)
  if hook:hook.remove()
  y=ae.decode_for_valid_lengths(lat,l//4)
  y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1])).cpu()
  vals,movement=__import__('physical').observations(y,l.cpu(),m,sd,g.cpu(),s.cpu(),sc)
  vals[:,0]=np.asarray(ix)[vals[:,0].astype(int)]
  trace_values={}
  for k,(name,v) in enumerate(snapshots):
   yy=ae.decode_for_valid_lengths(v.permute(0,2,1),l//4)
   yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1])).cpu()
   tv,tm=__import__('physical').observations(yy,l.cpu(),m,sd,g.cpu(),s.cpu(),sc)
   tv[:,0]=np.asarray(ix)[tv[:,0].astype(int)]
   trace_values[f'trace_{k}']=tv.astype('float32')
   trace_values[f'trace_movement_{k}']=np.array(json.dumps(tm))
  tmp=dest.with_suffix('.tmp.npz')
  np.savez_compressed(tmp,motion=y.numpy(),observations=vals.astype('float32'),movement=json.dumps(movement),
   geometry=g.cpu().numpy(),states=s.cpu().numpy(),indices=np.asarray(ix),
   trace_names=np.array([v[0] for v in snapshots]),**trace_values)
  tmp.replace(dest)
  print(label,end,'/',count,flush=True)
 dump(folder/'complete.json',dict(label=label,source_count=count,mode=mode,model=which,cfg=cfg,draw=draw,
   device=str(device),trace=trace,seed=SEED,notes='Manual plans are heuristic templates. Trace xstart arrays contain masked token predictions, not noisy states.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=24);p.add_argument('--model',default='P0')
 p.add_argument('--mode',default='correct');p.add_argument('--cfg',type=float,default=1);p.add_argument('--draw',type=int,default=0)
 p.add_argument('--trace',action='store_true');a=p.parse_args();run(a.n,a.model,a.mode,a.cfg,a.draw,a.trace)
