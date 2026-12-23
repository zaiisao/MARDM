"""Small frozen-decoder latent intervention audit; no parameter updates."""
import json, sys
from pathlib import Path
import numpy as np, torch
from models.AE import AE_models
from utils.motion_process import recover_from_ric
from utils.cawd import cawd_to_world_joints, ric_to_cawd, DEFAULT_LAMBDA
import motion67, panel
import candidate
ROOT=Path(__file__).resolve().parents[2]; DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
class InvCentre(torch.autograd.Function):
 @staticmethod
 def forward(ctx,y):
  a=y.detach().cpu().numpy(); p=np.stack([motion67._inverse_centre(v) for v in a]); ctx.save_for_backward(torch.as_tensor(p,device=y.device,dtype=y.dtype)); return torch.as_tensor(p,device=y.device,dtype=y.dtype)
 @staticmethod
 def backward(ctx,g):
  (p,)=ctx.saved_tensors; a=np.stack([motion67.centre_vjp(v.detach().cpu().numpy(),q.detach().cpu().numpy()) for v,q in zip(p,g)]); return torch.as_tensor(a,device=g.device,dtype=g.dtype)
def matB(n,l,inv=False):
 eye=np.eye(n); w=np.hypot(l,2*np.sin(np.pi*np.arange(n)/(2*n))); return motion67._B(eye,l,inv).astype(np.float32)
def undo_t(z):
 out=[None]*len(z); cur=-z[-1]*10; out[-1]=cur
 for i in range(len(z)-2,-1,-1): cur=-z[i]+.9*cur;out[i]=cur
 return torch.stack(out)
def m67_world(y):
 # Input is an unpadded, unnormalized [B,T,67] tensor.
 outs=[]
 for yy in y:
  n=len(yy); B=torch.as_tensor(matB(n,1.,True),device=yy.device,dtype=yy.dtype); P=torch.as_tensor(motion67._pinned(np.eye(n),True).astype(np.float32),device=yy.device,dtype=yy.dtype)
  r1=P@(B@yy[:,1:3]); r=torch.cat([yy.new_zeros((1,2)),r1]); d=r[1:]-r[:-1]
  z=yy[:,4:].reshape(n,21,3); ank=z[:,motion67.ANKLE]; toe=z[:,motion67.TOE]; u=(ank+toe)/2
  Bv=torch.as_tensor(matB(n,.25,True),device=yy.device,dtype=yy.dtype); v=torch.einsum('ij,jkl->ikl',Bv,(toe-ank)/2)
  m=InvCentre.apply(u[None])[0]
  center=m.clone(); center[:,:,motion67.XZ]+=(r[:-1].mean(0)-r[:-1])[:,None]
  z=z.clone(); z[:-1,:,motion67.XZ]-=d[:-1,None]
  q=undo_t(z.reshape(n,63)).reshape(n,21,3)
  q=q.clone(); q[:,motion67.ANKLE]=center-motion67.ALPHA*v; q[:,motion67.TOE]=center+(1-motion67.ALPHA)*v; q[:,motion67.KNEE]=q[:,motion67.KNEE]+motion67.K*q[:,motion67.ANKLE]
  q[:,:,motion67.XZ]+=r[:-1,None]
  pelvis=torch.stack((r[:-1,0],undo_t(yy[:,3:4])[:,0],r[:-1,1]),-1)
  outs.append(torch.cat((pelvis[:,None],q),1))
 return torch.stack(outs)
def world(a,y,mu,sd):
 if a=='intrinsic':
  n=y.shape[1];lev=torch.as_tensor(panel.levels(mu,n),device=y.device,dtype=torch.float64);scale=torch.as_tensor(panel.levels(sd,n),device=y.device,dtype=torch.float64)
  return candidate.world(y[0].double()*scale+lev).unsqueeze(0)
 if a=='native': return recover_from_ric(y*torch.as_tensor(sd,device=y.device,dtype=y.dtype)+torch.as_tensor(mu,device=y.device,dtype=y.dtype),22)
 if a=='cawd':
  n=y.shape[1];m=torch.as_tensor(np.broadcast_to(mu[0],(1,n,67)).copy(),device=y.device,dtype=y.dtype);s=torch.as_tensor(np.broadcast_to(sd[0],(1,n,67)).copy(),device=y.device,dtype=y.dtype);m[:,-1]=torch.as_tensor(mu[1],device=y.device);s[:,-1]=torch.as_tensor(sd[1],device=y.device);return cawd_to_world_joints(y*s+m)
 n=y.shape[1];lev=torch.as_tensor(panel.levels(mu,n),device=y.device,dtype=y.dtype);scale=torch.as_tensor(panel.levels(sd,n),device=y.device,dtype=y.dtype);return m67_world(y*scale+lev)
def supports(w):
 ankle=w[:,:,[7,8],:]; bone=w[:,:,[10,11],:]-ankle; xz=[0,2]; r=(bone[...,xz].square().sum(-1)+1e-16).sqrt();up=bone.clone();up[...,xz]*=(-bone[...,1]/r)[...,None];up[...,1]=r;return ankle+torch.tensor(panel.COEFF[None,None,:,0:1],device=w.device,dtype=w.dtype)*bone+torch.tensor(panel.COEFF[None,None,:,1:2],device=w.device,dtype=w.dtype)*up
def main():
 dev='cuda:0' if torch.cuda.is_available() else 'cpu'; zhist=np.load('/home/sogang/jaehoon/MARDM/cawd_bottleneck_workspace/research/bwdr_phase_separated_ae/results/E_native_step10000_predictions.npz');out=[]
 # audit a fixed small subset with at least one planted 11-frame window
 candidates=[]
 for i,(mid,raw,n) in enumerate(zip(zhist['motion_ids'],zhist['reference'],zhist['lengths'])):
  n=int(n)//4*4;rr=raw[:n];p=panel.support(panel.ric(rr));m=panel.plant(p,10); _,_,_,_,swing_mask=panel.refdata(panel.ric(rr))
  if m.any() and swing_mask.any(): candidates.append((str(mid),rr,m))
  if len(candidates)==4:break
 for arm in __import__('os').environ.get('MOTION67_AUDIT_ARMS','native,cawd,motion67').split(','):
  d=ROOT/'research/motion67_ae/results'/arm;stats=np.load(d/'normalizer.npz');mu=stats['mean'];sd=stats['std']; model=AE_models['AE_Model'](input_width=67).to(dev).eval(); ck=torch.load(d/'ae_step10000.pt',map_location=dev,weights_only=False);model.load_state_dict(ck['model']);model.requires_grad_(False)
  for mid,raw,mask in candidates:
   n=len(raw);ref=panel.ric(raw); plant_windows=panel.clipwindow(panel.support(ref),10)[mask]; edge=np.zeros((n-1,2),bool)
   for j,ok in enumerate(mask):
    for foot in np.where(ok)[0]: edge[j:j+10,foot]=True
   with torch.no_grad():
    xt=torch.as_tensor(raw[None],device=dev,dtype=torch.float32)
    if arm=='native': x=(xt-torch.as_tensor(mu[0],device=dev))/torch.as_tensor(sd[0],device=dev)
    elif arm=='cawd':
     yy=ric_to_cawd(xt);m=torch.as_tensor(np.broadcast_to(mu[0],(1,n,67)).copy(),device=dev);s=torch.as_tensor(np.broadcast_to(sd[0],(1,n,67)).copy(),device=dev);m[:,-1]=torch.as_tensor(mu[1],device=dev);s[:,-1]=torch.as_tensor(sd[1],device=dev);x=(yy-m)/s
    else:
     encoder=candidate.encode if arm=='intrinsic' else motion67.encode
     lev=panel.levels(mu,n);scale=panel.levels(sd,n);x=torch.as_tensor((np.stack([encoder(raw)])-lev[None])/scale[None],device=dev,dtype=torch.float32)
    z0=model.encode(x).detach()
   # Reproduce the MAR token mask once per motion and reuse it across arms.
   latent_len=z0.shape[-1]; gen=torch.Generator(device='cpu').manual_seed(3407+int(mid.lstrip('M')))
   mask_prob=float(torch.cos(torch.rand(1,generator=gen)*np.pi/2).item()); nmask=max(1,min(latent_len,round(latent_len*mask_prob)))
   priority=torch.rand(latent_len,generator=gen); ranks=torch.argsort(torch.argsort(priority)); mar_mask=(ranks<nmask).to(device=dev).reshape(1,1,latent_len)
   for mask_mode in ['all_valid_tokens','mar_mask']:
    allowed=torch.ones_like(z0) if mask_mode=='all_valid_tokens' else mar_mask.expand_as(z0).to(z0.dtype)
    for objective in ['speed','endpoint']:
     zz=z0.detach().clone().requires_grad_(True); basew=world(arm,model.decode(zz),mu,sd); basep=supports(basew)
     def metric(p):
      if objective=='speed':
       v=(p[:,1:,...][:,:,:,[0,2]]-p[:,:-1,...][:,:,:,[0,2]])*20;sel=torch.as_tensor(edge,device=dev);return v[:,sel].square().sum(-1).mean().sqrt()
      wi,wf=np.where(mask); ep=torch.stack([p[0,int(j)+10,int(f),[0,2]]-p[0,int(j),int(f),[0,2]] for j,f in zip(wi,wf)]); return ep.square().sum(-1).mean().sqrt()
     base=metric(basep); g=torch.autograd.grad(base,zz)[0]*allowed
     if not torch.isfinite(g).all(): raise RuntimeError('nonfinite latent gradient')
     direction=-g/(g.norm()+1e-12); chosen=0.; achieved=float(base.detach()); target=float(base.detach())*.9; best=z0; lo=0.; hi=None
     for alpha in [0.001,.003,.01,.03,.1,.3,1.,3.,10.]:
      ztrial=z0+alpha*direction
      with torch.no_grad(): val=float(metric(supports(world(arm,model.decode(ztrial),mu,sd))).detach())
      if val<=target: hi=alpha;chosen=alpha;achieved=val;best=ztrial;break
      lo=alpha
      if val<achieved: chosen=alpha;achieved=val;best=ztrial
     if hi is not None:
      for _ in range(10):
       alpha=(lo+hi)/2;ztrial=z0+alpha*direction
       with torch.no_grad(): val=float(metric(supports(world(arm,model.decode(ztrial),mu,sd))).detach())
       if abs(val-target)<abs(achieved-target): chosen=alpha;achieved=val;best=ztrial
       if val<=target: hi=alpha
       else: lo=alpha
     with torch.no_grad(): beforew=basew[0].detach().cpu().numpy(); afterw=world(arm,model.decode(best),mu,sd)[0].detach().cpu().numpy()
     bs=panel.score(beforew,ref); af=panel.score(afterw,ref)
     ancillary=['rootvel','footvel','allvel','bone','shin','footbone','viswing','rootchange','speed','bchange','drift_err','jitter_err','phase0','phase1','phase2','phase3']
     extra={k+'_before':float(bs[k]) for k in ancillary if k in bs}; extra.update({k+'_after':float(af[k]) for k in ancillary if k in af})
     extra['upper_speed_before']=float(np.linalg.norm(np.diff(beforew[:,12:],axis=0),axis=-1).mean()*20);extra['upper_speed_after']=float(np.linalg.norm(np.diff(afterw[:,12:],axis=0),axis=-1).mean()*20);extra['root_travel_before']=float(np.linalg.norm(np.diff(beforew[:,0][:,[0,2]],axis=0),axis=-1).sum());extra['root_travel_after']=float(np.linalg.norm(np.diff(afterw[:,0][:,[0,2]],axis=0),axis=-1).sum())
     out.append(dict(arm=arm,motion_id=mid,objective=objective,baseline=float(base.detach()),after=achieved,relative_reduction=1-achieved/max(float(base.detach()),1e-12),target_reached=achieved<=target*1.001,near_zero=float(base.detach())<1e-5,step=chosen,gradient_norm=float(g.norm().detach()),decoder_frozen=True,mask_mode=mask_mode,mar_mask_seed=3407+int(mid.lstrip('M')),mar_mask_probability=mask_prob,mar_mask_token_indices=torch.where(mar_mask[0,0])[0].cpu().tolist(),**extra))
  print('gradient audited',arm,flush=True)
 target=ROOT/'research/motion67_ae/results'/('intrinsic/frozen_decoder_gradient.json' if 'intrinsic' in __import__('os').environ.get('MOTION67_AUDIT_ARMS','') else 'frozen_decoder_gradient.json')
 target.write_text(json.dumps(out,indent=2)+'\n'); print('wrote',len(out),target)
if __name__=='__main__':main()
