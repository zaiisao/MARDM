"""Distill two independently fitted native teachers into a shared generator."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *
import types

def main():
 torch.set_num_threads(2);torch.manual_seed(2026126400)
 d,model,post,ae=setup();examples,m,sd=prepare(d,model,post,ae,count=8)
 ids=('013673','009240');examples=[next(e for e in examples if e['id']==s) for s in ids]
 caption='A person moves on a level floor.'
 with torch.no_grad():txt=model.encode_text([caption]).detach()
 model.encode_text=lambda caps:txt.expand(len(caps),-1)
 diff=model.DiffMLPs.gen_diffusion;orig_mean=diff.p_mean_variance;orig_cfg=model.forward_with_CFG
 current={};cache=[]
 def cfg(self,latents,*args,**kwargs):
  current.update(mask=kwargs['mask'].clone(),latents=latents.clone())
  return orig_cfg(latents,*args,**kwargs)
 def mean(*args,**kwargs):
  x,t=args[1:3];ti=int(t[0]);out=orig_mean(*args,**kwargs)
  if ti in (0,diff.num_timesteps//2,diff.num_timesteps-1):
   cache.append(dict(source=current['source'],x=x.detach().clone(),t=ti,
    mask=current['mask'].clone(),latents=current['latents'].clone(),
    target=out['pred_xstart'].detach().clone()))
  return out
 def load_teacher(i):
  a,b=[('native_physical_capacity.pt','native_reverse_root.pt'),
       ('native_second_exact_capacity.pt','native_second_preserve.pt')][i]
  model.load_state_dict(torch.load(STORE/a,map_location=d,weights_only=True),strict=False)
  model.DiffMLPs.net.load_state_dict(torch.load(STORE/b,map_location=d,weights_only=True))
  model.eval().requires_grad_(False)
 def evaluate():
  out=[]
  with torch.no_grad():
   for ex in examples:
    vals=[]
    for seed in (4001,4002,4003):
     torch.manual_seed(seed)
     lat=model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
     yy=torch.nn.functional.pad(ae.decode(lat),(0,0,0,132))
     lo,j,_,sp,tr,sw,pen=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
     e,f=event_error((ex['st'][0,:,:64]!=0).cpu().numpy(),(lo[0,:,:64].abs()<=.04).cpu().numpy())
     vals.append(dict(seed=seed,event_error_s=e,event_f1=f,stick_cm_s=float(sp[0]*100),
      root_travel_m=float(tr[0]),swing_m_s=float(sw[0]),penetration_m=float(pen[0]),
      motion_mse=float((yy[:,:64]-ex['x'][:,:64]).square().mean())))
    out.append(dict(id=ex['id'],values=vals))
  return out
 teacher=[]
 for i,ex in enumerate(examples):
  load_teacher(i);teacher.append(evaluate()[i])
  model.forward_with_CFG=types.MethodType(cfg,model);diff.p_mean_variance=mean
  current['source']=i
  with torch.no_grad():
   for seed in range(3910,3922):
    torch.manual_seed(seed)
    model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
  model.forward_with_CFG=orig_cfg;diff.p_mean_variance=orig_mean
 load_teacher(0);before=evaluate()
 model.DiffMLPs.net.requires_grad_(True)
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:p.requires_grad_(True)
 train=[p for p in model.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(train,lr=1e-5,weight_decay=0.)
 groups=[[c for c in cache if c['source']==i] for i in range(2)]
 assert all(groups)
 rng=np.random.default_rng(2026126400);history=[]
 def source_loss(i):
  ex=examples[i];item=groups[i][int(rng.integers(len(groups[i])))]
  mask=item['mask'];ti=torch.full((len(item['x']),),int(diff.timestep_map[item['t']]),device=d,dtype=torch.long)
  pad=torch.zeros((1,16),device=d,dtype=torch.bool)
  ct=model.contact_tokens(ex['g'].reshape(1,12),ex['st'][:,:,:64],pad)
  hidden=model.forward(item['latents'],txt,pad,contact=ct)[mask]
  pred=model.DiffMLPs.net(item['x'],ti,c=hidden)
  full=item['latents'].clone();full[mask]=pred
  tfull=item['latents'].clone();tfull[mask]=item['target']
  yy=torch.nn.functional.pad(ae.decode(full.transpose(1,2)),(0,0,0,132))
  with torch.no_grad():
   ty=torch.nn.functional.pad(ae.decode(tfull.transpose(1,2)),(0,0,0,132))
   _,tj,_,_,_,_,_=observe_y(ty,ex['l'],ex['st'],ex['g'],m,sd)
  _,j,_,_,_,_,_=observe_y(yy,ex['l'],ex['st'],ex['g'],m,sd)
  latent=(pred-item['target']).square().mean()
  joint=((j[:,:64]-tj[:,:64])/.02).square().mean()
  vel=((torch.diff(j[:,:64],dim=1)-torch.diff(tj[:,:64],dim=1))*20/.12).square().mean()
  return latent+joint+vel
 for step in range(200):
  opt.zero_grad();values=[[],[]]
  for i in range(2):
   for _ in range(2):
    loss=source_loss(i)
    (loss/4).backward();values[i].append(float(loss.detach()))
  gn=torch.nn.utils.clip_grad_norm_(train,1.)
  if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
  opt.step()
  if (step+1)%25==0:history.append(dict(step=step+1,source_losses=[float(np.mean(v)) for v in values],gradient=float(gn)))
 after=evaluate()
 path=STORE/'native_teacher_accumulated.pt'
 torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},path)
 out=dict(teacher=teacher,before=before,after=after,history=history,sha256=sha(path),checkpoint=str(path),
 scope='Two fitted training-source teachers, native reverse-state distillation. Fresh noise seeds, not held-out sources. No output correction.')
 dump(HERE/'results/native_teacher_accumulated.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
