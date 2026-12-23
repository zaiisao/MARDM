"""Real-clip intrinsic decoder derivative, root isolation and reach probes."""
import json
from pathlib import Path
import numpy as np,torch
from models.AE import AE_models
import candidate,panel,chain,fixed_lengths
ROOT=Path(__file__).resolve().parents[2];DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D');OUT=ROOT/'research/motion67_ae/results/intrinsic'
def main():
 dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu');s=np.load(OUT/'normalizer.npz');mu,sd=s['mean'],s['std'];m=AE_models['AE_Model'](input_width=67).to(dev).eval();m.load_state_dict(torch.load(OUT/'ae_step10000.pt',map_location=dev,weights_only=False)['model']);m.requires_grad_(False);result={'device':str(dev),'finite_difference':[],'root_only':[],'foot_edit':[]}
 for mid in ('013022','008859','005095','012044','005264','010288','010711'):
  path=DATA/'new_joint_vecs'/f'{mid}.npy'
  if not path.exists():continue
  raw=np.load(path)[:196,:67].astype(np.float64);n=(len(raw)//4)*4
  if n<64:continue
  raw=raw[:n];enc=candidate.encode(raw);lev=panel.levels(mu,n);scale=panel.levels(sd,n);x=torch.as_tensor(((enc-lev)/scale)[None],device=dev,dtype=torch.float32)
  with torch.no_grad():z0=m.encode(x).detach()
  z=z0.clone().requires_grad_(True)
  def decode(zz):
   q=m.decode(zz)[0].double()*torch.as_tensor(scale,device=dev,dtype=torch.float64)+torch.as_tensor(lev,device=dev,dtype=torch.float64);return q,candidate.world(q)
  _,w=decode(z);gen=torch.Generator(device=dev).manual_seed(9821+int(mid));weight=torch.randn(w.shape,device=dev,dtype=w.dtype,generator=gen);weight=weight/weight.norm();f=(w*weight).sum();g,=torch.autograd.grad(f,z);direction=torch.randn(z.shape,device=dev,generator=gen);direction=direction/direction.norm();ad=float((g*direction).sum())
  for eps in (3e-1,1e-1,3e-2,1e-2,3e-3,1e-3,3e-4):
   with torch.no_grad():wp=decode(z0+eps*direction)[1];wm=decode(z0-eps*direction)[1];fd=float(((wp-wm)*weight).sum()/(2*eps))
   result['finite_difference'].append(dict(motion_id=mid,epsilon=eps,analytic=ad,finite_difference=fd,absolute_error=abs(fd-ad),relative_error=abs(fd-ad)/max(abs(fd),abs(ad),1e-10),finite=bool(np.isfinite(fd) and np.isfinite(ad))))
  # Root-only perturbation in unnormalized Motion67 root channels [1:4].
  with torch.no_grad():
   q,_=decode(z0);rootcode=q.detach().cpu().numpy();edited=rootcode.copy();rng=np.random.default_rng(9821+int(mid));edited[:,1:4]+=rng.normal(0,1e-3,edited[:,1:4].shape);w0=candidate.world(torch.as_tensor(rootcode,device=dev,dtype=torch.float64)).cpu().numpy();wr=candidate.world(torch.as_tensor(edited,device=dev,dtype=torch.float64)).cpu().numpy();feet=[7,8,10,11]
   result['root_only'].append(dict(motion_id=mid,root_channel_perturbation_sd_m=1e-3,root_position_change_max_mm=float(np.linalg.norm(wr[:,0]-w0[:,0],axis=-1).max()*1000),foot_velocity_change_max_mm_s=float(np.linalg.norm(np.diff(wr[:,feet],axis=0)-np.diff(w0[:,feet],axis=0),axis=-1).max()*20000)))
   # Perturb an unnormalized ankle/toe code coordinate at the most reach-corrected frame.
   parts=chain.unpack(torch.as_tensor(rootcode,device=dev,dtype=torch.float64),candidate.CONFIG);r,p,v,u,_=parts;L=r.new_tensor([0.,*fixed_lengths.LENGTHS]);a,foot,R=chain.endpoints(p,v,L,candidate.CONFIG);pre=chain.preferred(r,u,L,candidate.CONFIG,n);pp=chain.pelvis(pre,a,R,candidate.CONFIG,n);shift=torch.linalg.vector_norm(pp-pre,dim=-1);t=int(shift.argmax());base=float(shift[t]);
   if base>0:
    changed=torch.as_tensor(rootcode,device=dev,dtype=torch.float64).clone();idx=4+3*(7-1);changed[t,idx]+=1e-3;we=candidate.world(changed).cpu().numpy();
    result['foot_edit'].append(dict(motion_id=mid,frame=t,baseline_reach_shift_mm=base*1000,edit='left ankle local-x +1 mm in unnormalized code',pelvis_change_mm=float(np.linalg.norm(we[t,0]-w0[t,0])*1000),foot_change_mm=float(np.linalg.norm(we[t,7]-w0[t,7])*1000)))
   else:result['foot_edit'].append(dict(motion_id=mid,frame=t,baseline_reach_shift_mm=0.,edit='left ankle local-x +1 mm in unnormalized code',pelvis_change_mm=0.,foot_change_mm=0.,note='no active reach correction at baseline'))
  print('checked',mid,flush=True)
 (OUT/'gradient_checks.json').write_text(json.dumps(result,indent=2)+'\n');print('wrote',len(result['finite_difference']))
if __name__=='__main__':main()
