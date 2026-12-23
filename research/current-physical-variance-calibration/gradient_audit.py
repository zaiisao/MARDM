import json,sys,random
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader,Subset
ROOT=Path('/home/sogang/jaehoon/MARDM-fix/MARDM'); sys.path.insert(0,str(ROOT)); sys.path.insert(0,'/tmp')
from collect_residuals import residuals, DATA, AE_CKPT, POST_CKPT, SNAP, DEVICE, SEED
from models.AE import AE_models
from models.MARDM import MARDM_models
from models.foot_contact import ContactModel
from utils.datasets import Text2MotionDataset
from utils.motion_process import recover_from_ric
from models.physical_likelihood import physical_nll
OUT=Path(__file__).resolve().parent/'results'; N=8
fit=json.load(open(OUT/'fitted_parameters.json'))['fits']; meta=json.load(open(OUT/'metadata.json'))
components=('height','pitch','penetration','velocity'); candidates=('pidm','constant','additive','affine')

def flat_norm_cos(a,b):
    na=torch.linalg.vector_norm(a); nb=torch.linalg.vector_norm(b)
    return float(na),float(nb),float(torch.dot(a,b)/(na*nb+1e-30))
def vec(grads):
    return torch.cat([g.detach().reshape(-1) for g in grads if g is not None]) if any(g is not None for g in grads) else torch.empty(0,device=DEVICE)
def load_batch(ae,model,post):
    mn=np.load(DATA/'Mean.npy').astype('float32'); sd=np.load(DATA/'Std.npy').astype('float32')
    ids=(DATA/'val.txt').read_text().splitlines(); chosen=[]; seen=set()
    for i,mid in enumerate(ids):
        fam=mid[1:] if mid.startswith('M') else mid
        if fam not in seen: chosen.append(i);seen.add(fam)
        if len(chosen)==N:break
    ds=Text2MotionDataset(mn,sd,str(DATA/'val.txt'),'t2m',str(DATA/'new_joint_vecs'),str(DATA/'texts'),4,196,20,evaluation=False)
    caps,motion,lens=next(iter(DataLoader(Subset(ds,chosen),batch_size=N,shuffle=False,num_workers=0)))
    motion=motion.to(DEVICE).float(); lens=lens.to(DEVICE).long(); b,f=motion.shape[:2]
    mean=torch.tensor(mn,device=DEVICE); std=torch.tensor(sd,device=DEVICE)
    with torch.no_grad():
      lat=ae.encode(motion); text=model.encode_text(caps); joints=recover_from_ric(motion*std+mean,22)
      side=torch.arange(2,device=DEVICE).repeat(b); ankle=joints[:,:,[7,8]].transpose(1,2).reshape(b*2,f,3); toe=joints[:,:,[10,11]].transpose(1,2).reshape(b*2,f,3)
      geom,states=post.sample_posterior(ankle,toe,lens.repeat_interleave(2),side,text.repeat_interleave(2,0))
      geom=geom.reshape(b,2,6);states=states.reshape(b,2,f)
    return caps,motion,lens,lat,geom,states,mean,std
def covariance(c,model,t,params,base,sched,global_c):
    d=1 if c!='velocity' else 2
    if model=='pidm': return (sched[t]/global_c)*base*np.eye(d)
    if model=='constant': return params['var_const']*np.eye(d)
    by=params['by_t'][str(t)]
    if model=='additive': return base*np.eye(d)+np.asarray(by['vcent'])
    return base*np.eye(d)+np.asarray(by['vcond'])
def main():
  random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
  ae=AE_models['AE_Model'](input_width=67);ae.load_state_dict(torch.load(AE_CKPT,map_location='cpu',weights_only=False)['ae'],strict=True);ae.to(DEVICE).eval().requires_grad_(False)
  post=ContactModel();post.load_state_dict(torch.load(POST_CKPT,map_location='cpu',weights_only=True)['state_dict'],strict=True);post.to(DEVICE).eval().requires_grad_(False)
  model=MARDM_models['MARDM-DDPM-XL'](ae_dim=ae.output_emb_width,cond_mode='text',temporal_stride=ae.temporal_stride,contact_model=post).to(DEVICE).eval()
  batch=load_batch(ae,model,post);caps,motion,lens,lat,geom,states,mean,std=batch
  diffusion=model.DiffMLPs.train_diffusion; sched=np.exp(np.asarray(diffusion.posterior_log_variance_clipped,dtype=np.float64))
  comp_masks={'height':None,'pitch':None,'penetration':None,'velocity':None}
  diff_params=[p for p in model.DiffMLPs.parameters() if p.requires_grad]
  mar_params=[p for n,p in model.named_parameters() if n.startswith('MARTransformer.') and p.requires_grad]
  rows=[]
  captured=[]
  def capture_hook(module,inputs,output):
    output.retain_grad(); captured.append(output)
  hook=model.DiffMLPs.net.register_forward_hook(capture_hook)
  for ck in (0,20,100):
    state=torch.load(SNAP/f'update_{ck:04d}.pt',map_location='cpu',weights_only=True); missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all(k.startswith('clip_model.') for k in missing)
    for t in range(50):
      torch.manual_seed(SEED+300000+t);torch.cuda.manual_seed_all(SEED+300000+t)
      ts=torch.full((model.diffmlps_batch_mul,N),t,device=DEVICE,dtype=torch.long)
      model.zero_grad(set_to_none=True)
      captured.clear()
      recon,pred=model.forward_loss(lat,caps,lens//ae.temporal_stride,geom.reshape(N,-1),states,ts)
      assert len(captured)==1
      clean_pred=captured[0]
      decoded=ae.decode(pred.reshape(-1,pred.shape[2],pred.shape[3]).transpose(1,2))
      rr=residuals(decoded,lens.repeat(model.diffmlps_batch_mul),mean,std,geom.repeat(model.diffmlps_batch_mul,1,1).reshape(-1,12),states.repeat(model.diffmlps_batch_mul,1,1))
      h={c:rr[c] for c in components}
      # One gradient call per objective and all groups, preserving an identical graph/input.
      rgr= torch.autograd.grad(recon,[clean_pred]+diff_params+mar_params,retain_graph=True,allow_unused=True)
      rpred=vec([rgr[0]]); rd=vec(rgr[1:1+len(diff_params)]); rm=vec(rgr[1+len(diff_params):])
      for cand in candidates:
        pfit=fit[str(ck)]
        losses={}
        for c in components:
          d=1 if c!='velocity' else 2; base=float(meta['base_sd'][c])**2
          C=covariance(c,cand,t,pfit[c],base,sched,pfit['c_pidm_global']); C=(C+C.T)/2
          inv=torch.as_tensor(np.linalg.inv(C),device=DEVICE,dtype=h[c].dtype); logdet=float(np.linalg.slogdet(C)[1])
          value=h[c]
          if cand=='affine':
            by=pfit[c]['by_t'][str(t)]; a=torch.as_tensor(by['a'],device=DEVICE,dtype=value.dtype); W=torch.as_tensor(by['W'],device=DEVICE,dtype=value.dtype)
            value=a[None,:]+value@W.T
          losses[c]=0.5*(len(value)*(d*np.log(2*np.pi)+logdet)+torch.einsum('ni,ij,nj->',value,inv,value))/N
        if cand=='pidm':
          # The current PIDM candidate uses the production likelihood directly.
          cp=fit[str(ck)]['c_pidm_global']
          pv=torch.full((len(decoded),),float(sched[t]),device=DEVICE,dtype=decoded.dtype)
          objectives=physical_nll(decoded,lens.repeat(model.diffmlps_batch_mul),mean,std,
              geom.repeat(model.diffmlps_batch_mul,1,1).reshape(-1,12),states.repeat(model.diffmlps_batch_mul,1,1),
              post.observation_likelihood,pv,cp)
          objectives={'total':sum(objectives.values()),**objectives}
        else:
          objectives={'total':sum(losses.values()),**losses}
          # Match physical_nll's reduction: summed active scalar NLL divided by expanded batch size.
          objectives={k:v/model.diffmlps_batch_mul for k,v in objectives.items()}
        for name,ploss in objectives.items():
          grads=torch.autograd.grad(ploss,[clean_pred]+diff_params+mar_params,retain_graph=True,allow_unused=True)
          pvec=vec([grads[0]]); dvec=vec(grads[1:1+len(diff_params)]); mvec=vec(grads[1+len(diff_params):])
          for group,gA,gB in (('predicted_latents',rpred,pvec),('diffusion_mlp',rd,dvec),('mar_transformer',rm,mvec)):
            an,bn,cos=flat_norm_cos(gA,gB)
            rows.append({'checkpoint':ck,'timestep':t,'model':cand,'component':name,'parameter_group':group,'reconstruction_grad_norm':an,'physical_grad_norm':bn,'physical_to_reconstruction_ratio':bn/(an+1e-30),'cosine_similarity':cos})
      del recon,pred,decoded,h,losses,objectives,rgr,clean_pred
      if t%10==0:print(f'gradient ck={ck} t={t}',flush=True)
  import csv
  with (OUT/'matched_gradients.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
  print('wrote gradient rows',len(rows),flush=True)
  hook.remove()
if __name__=='__main__':main()
