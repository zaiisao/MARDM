"""Distill two independently fitted native teachers into a shared generator."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from diagnostics.motion_metrics import event_error
from common import *
import types

def main():
 torch.set_num_threads(2);torch.manual_seed(2026126000)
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
    for seed in (3301,3302,3303):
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
   for seed in range(3410,3422):
    torch.manual_seed(seed)
    model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
  model.forward_with_CFG=orig_cfg;diff.p_mean_variance=orig_mean
 load_teacher(1)
 model.load_state_dict(torch.load(STORE/'native_teacher_paired.pt',map_location=d,weights_only=True),strict=False)
 model.DiffMLPs.net.requires_grad_(True)
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:p.requires_grad_(True)
 named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
 train=[p for n,p in named]
 rng=np.random.default_rng(2026126100)
 groups=[[c for c in cache if c['source']==i] for i in range(2)]
 def loss_for(i,item):
  ex=examples[i];mask=item['mask'];ti=torch.full((len(item['x']),),int(diff.timestep_map[item['t']]),device=d,dtype=torch.long)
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
  return (pred-item['target']).square().mean()+((j[:,:64]-tj[:,:64])/.02).square().mean()+((torch.diff(j[:,:64],dim=1)-torch.diff(tj[:,:64],dim=1))*20/.12).square().mean()
 grads=[];ls=[]
 for i in range(2):
  acc=[torch.zeros_like(p,device='cpu') for p in train];vals=[]
  for t in (0,diff.num_timesteps//2,diff.num_timesteps-1):
   choices=[v for v in groups[i] if v['t']==t]
   for _ in range(3):
    loss=loss_for(i,choices[int(rng.integers(len(choices)))])
    g=torch.autograd.grad(loss,train,allow_unused=True)
    for a,b in zip(acc,g):
     if b is not None:a.add_(b.detach().cpu()/9)
    vals.append(float(loss.detach()))
  grads.append(acc);ls.append(float(np.mean(vals)))
 stats={}
 for group in ('all','diffusion','contact'):
  ix=[k for k,(n,p) in enumerate(named) if group=='all' or (group=='diffusion' and n.startswith('DiffMLPs.')) or (group=='contact' and not n.startswith('DiffMLPs.'))]
  a=torch.cat([grads[0][k].reshape(-1) for k in ix]);b=torch.cat([grads[1][k].reshape(-1) for k in ix])
  stats[group]=dict(norms=[float(a.norm()),float(b.norm())],cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
 out=dict(source_losses=ls,gradients=stats,scope='Local mean gradients at the rejected paired checkpoint, nine native teacher states per source. Cosine is optimizer-independent and local.')
 dump(HERE/'results/native_teacher_gradient.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
