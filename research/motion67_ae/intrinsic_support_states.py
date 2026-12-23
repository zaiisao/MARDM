"""Fixed P3 reference-state pad and toe-tip checks for the four AE decoders."""
import csv
from pathlib import Path
import numpy as np,torch
from models.AE import AE_models
import panel,candidate,motion67
from utils.cawd import ric_to_cawd,cawd_to_world_joints,DEFAULT_LAMBDA
from utils.motion_process import recover_from_ric
ROOT=Path(__file__).resolve().parents[2];DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D');CTRL=Path('/home/sogang/.tmp/motion67-ae/research/motion67_ae/results');OUT=ROOT/'research/motion67_ae/results/intrinsic'
REC=Path('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/cawd_contact_posterior_audit/results')

def infer(arm,raw,model,mu,sd,dev):
 x=torch.as_tensor(raw[None],device=dev,dtype=torch.float32);n=len(raw)
 if arm=='native':
  z=model((x-torch.as_tensor(mu[0],device=dev))/torch.as_tensor(sd[0],device=dev));return recover_from_ric(z*torch.as_tensor(sd[0],device=dev)+torch.as_tensor(mu[0],device=dev),22)[0].cpu().numpy()
 if arm=='cawd':
  q=ric_to_cawd(x);m=torch.as_tensor(np.broadcast_to(mu[0],(1,n,67)).copy(),device=dev);s=torch.as_tensor(np.broadcast_to(sd[0],(1,n,67)).copy(),device=dev);m[:,-1]=torch.as_tensor(mu[1],device=dev);s[:,-1]=torch.as_tensor(sd[1],device=dev);z=model((q-m)/s);return cawd_to_world_joints(z*s+m)[0].cpu().numpy()
 enc=candidate.encode if arm=='intrinsic' else motion67.encode;lev=panel.levels(mu,n);sc=panel.levels(sd,n);q=torch.as_tensor(((enc(raw)-lev)/sc)[None],device=dev,dtype=torch.float32);z=model(q)
 if arm=='motion67':return motion67.decode(z.cpu().numpy()[0]*sc+lev,world=True)
 return candidate.world(z[0].double()*torch.as_tensor(sc,device=dev,dtype=torch.float64)+torch.as_tensor(lev,device=dev,dtype=torch.float64)).cpu().numpy()

def main():
 dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');src=np.load(REC/'recorded_panel_64.npz');obs=np.load(REC/'obs_recorded.npz');ids=set(panel.EXTRA_IDS);rows=[]
 for arm in ('native','cawd','motion67','intrinsic'):
  root=OUT if arm=='intrinsic' else CTRL;d=root/arm;st=np.load(d/'normalizer.npz');mu,sd=st['mean'],st['std'];model=AE_models['AE_Model'](input_width=67).to(dev).eval();model.load_state_dict(torch.load(d/'ae_step10000.pt',map_location=dev,weights_only=False)['model']);model.requires_grad_(False)
  for i,mid0 in enumerate(src['motion_ids']):
   mid=str(mid0)
   if mid not in ids:continue
   n=int(src['lengths'][i]);raw=src['ric'][i,:n].astype(np.float64);ref=panel.ric(raw)
   with torch.no_grad():pred=infer(arm,raw,model,mu,sd,dev)
   states=obs['states_ind'][i,:,:n];valid=obs['valid_edge_mask'][i,:n-1];# state 1/2 are the two flat support orientations
   flat=np.isin(states,[1,2]);edge=flat[:,:-1]&flat[:,1:]&valid[None,:]
   for geometry,coef in [('pad',panel.COEFF),('toe_tip',panel.TIP)]:
    q=panel.support(pred,coef);v=np.diff(q,axis=0)*20;sel=edge.T
    speeds=np.linalg.norm(v[sel],axis=-1)*100 if sel.any() else np.array([])
    rows.append(dict(arm=arm,motion_id=mid,geometry=geometry,contact_edges=int(sel.sum()),contact_edge_coverage=float(sel.sum()/max(valid.sum()*2,1)),mean_speed_cm_s=float(speeds.mean()) if len(speeds) else np.nan,rms_speed_cm_s=float(np.sqrt(np.mean(speeds**2))) if len(speeds) else np.nan,p90_speed_cm_s=float(np.quantile(speeds,.9)) if len(speeds) else np.nan,gt_mean_speed_cm_s=float(np.linalg.norm(np.diff(panel.support(ref,coef),axis=0)[sel],axis=-1).mean()*2000) if sel.any() else np.nan,state_source='archived obs_recorded.states_ind; P3 update 64 independent reference posterior; same fixed states for all AEs',intrinsic_posterior_recomputed=False))
  print('support states',arm,flush=True)
 with (OUT/'fixed_p3_support.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('wrote',len(rows))
if __name__=='__main__':main()
