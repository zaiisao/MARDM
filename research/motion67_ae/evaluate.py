import csv, json, sys
from pathlib import Path
import numpy as np, torch
from models.AE import AE_models
from utils.cawd import cawd_to_ric, cawd_to_world_joints
from utils.motion_process import recover_from_ric
import motion67, panel
ROOT=Path(__file__).resolve().parents[2]; DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
HIST=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/bwdr_phase_separated_ae/results/E_native_step10000_predictions.npz')
EXTRA=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/cawd_contact_posterior_audit/results/recorded_panel_64.npz')
def main():
 device='cuda:0' if torch.cuda.is_available() else 'cpu'
 prim=np.load(HIST); extra=np.load(EXTRA)
 keep=np.array([str(mid) in set(panel.EXTRA_IDS) for mid in extra['motion_ids']]); panels=[('primary',prim['motion_ids'],prim['reference'],prim['lengths']),('secondary',extra['motion_ids'][keep],extra['ric'][keep],extra['lengths'][keep])]
 trids=set(x.strip().lstrip('M') for x in (DATA/'train.txt').read_text().splitlines() if x.strip())
 rows=[]
 for arm in ['native','cawd','motion67']:
  d=ROOT/'research/motion67_ae/results'/arm; norm=np.load(d/'normalizer.npz'); mu=norm['mean'];sd=norm['std']
  model=AE_models['AE_Model'](input_width=67).to(device).eval()
  for step in [1000,2000,5000,10000]:
   f=d/f'ae_step{step:05d}.pt'
   if not f.exists(): continue
   model.load_state_dict(torch.load(f,map_location=device,weights_only=False)['model'])
   for panel_name,ids,refs,lens in panels:
    for i,(mid,ref0,ll) in enumerate(zip(ids,refs,lens)):
     n=(min(int(ll),196)//4)*4
     if n<64: continue
     raw=ref0[:n].astype(np.float64)
     with torch.no_grad():
      x=torch.as_tensor(raw[None],device=device,dtype=torch.float32)
      if arm=='motion67': y=np.stack([motion67.encode(raw)]); lev=panel.levels(mu,n); scale=panel.levels(sd,n); xn=torch.as_tensor((y-lev[None])/scale[None],device=device,dtype=torch.float32)
      elif arm=='cawd':
       from utils.cawd import ric_to_cawd, DEFAULT_LAMBDA
       yt=ric_to_cawd(x); m=torch.as_tensor(np.broadcast_to(mu[0],(1,n,67)).copy(),device=device,dtype=x.dtype);s=torch.as_tensor(np.broadcast_to(sd[0],(1,n,67)).copy(),device=device,dtype=x.dtype);m[:,-1]=torch.as_tensor(mu[1],device=device);s[:,-1]=torch.as_tensor(sd[1],device=device); xn=(yt-m)/s
      else: xn=(x-torch.as_tensor(mu[0],device=device,dtype=x.dtype))/torch.as_tensor(sd[0],device=device,dtype=x.dtype)
      z=model(xn)
      if arm=='motion67': pred=motion67.decode((z.cpu().numpy()[0]*scale)+lev,world=True)
      elif arm=='cawd':
       yp=z*s+m; pred=cawd_to_world_joints(yp)[0].cpu().numpy()
      else: pred= recover_from_ric(z*torch.as_tensor(sd[0],device=device,dtype=z.dtype)+torch.as_tensor(mu[0],device=device,dtype=z.dtype),22)[0].cpu().numpy()
     ref=panel.ric(raw)
     row=panel.score(pred,ref); row.update(upper_speed=float(np.linalg.norm(np.diff(pred[:,12:],axis=0),axis=-1).mean()*20),total_speed=float(np.linalg.norm(np.diff(pred,axis=0),axis=-1).mean()*20),root_travel=float(np.linalg.norm(np.diff(pred[:,0][:,[0,2]],axis=0),axis=-1).sum()),arm=arm,step=step,panel=panel_name,motion_id=str(mid),n=n,train_overlap=str(mid).lstrip('M') in trids)
     rows.append(row)
  print(arm,'evaluated',len(rows),flush=True)
 out=ROOT/'research/motion67_ae/results'; keys=sorted(set().union(*(r.keys() for r in rows)))
 with (out/'per_motion.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 summary={}
 for arm in ['native','cawd','motion67']:
  for pn in ['primary','secondary']:
   aa=[r for r in rows if r['arm']==arm and r['step']==10000 and r['panel']==pn]
   if aa: summary[arm+'/'+pn]={k:float(np.nanmean([r[k] for r in aa])) for k in ['drift','drift_err','jitter','jitter_err','rootvel','footvel','bone','shin','footbone','viswing','rootchange','speed','total_speed','upper_speed','root_travel'] if k in aa[0]};summary[arm+'/'+pn]['n']=len(aa);summary[arm+'/'+pn]['train_overlap']=sum(r['train_overlap']=='True' for r in aa)
 (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=True)+'\n'); print(json.dumps(summary,indent=2,allow_nan=True))
if __name__=='__main__':main()
