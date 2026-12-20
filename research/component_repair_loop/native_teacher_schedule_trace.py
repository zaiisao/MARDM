"""Localize teacher/student error on identical native reverse states."""
from native_capacity_ladder import prepare
from generator import setup
from structured_posterior_fit import observe_y
from common import *
import types

@torch.inference_mode()
def main():
 d,model,post,ae=setup();examples,m,sd=prepare(d,model,post,ae,count=8)
 ids=('013673','009240');examples=[next(e for e in examples if e['id']==s) for s in ids]
 caption='A person moves on a level floor.'
 txt=model.encode_text([caption]);model.encode_text=lambda caps:txt.expand(len(caps),-1)
 diff=model.DiffMLPs.gen_diffusion;orig_mean=diff.p_mean_variance;orig_cfg=model.forward_with_CFG
 current={};cache=[]
 def cfg(self,latents,*args,**kw):
  current.update(mask=kw['mask'].clone(),latents=latents.clone())
  return orig_cfg(latents,*args,**kw)
 def mean(*args,**kw):
  x,t=args[1:3];out=orig_mean(*args,**kw);ti=int(t[0])
  if ti in (0,5,10,15,20,25,30,35,40,45,49):
   cache.append(dict(source=current['source'],t=ti,x=x.clone(),mask=current['mask'].clone(),
    latents=current['latents'].clone(),teacher=out['pred_xstart'].clone(),c=kw['model_kwargs']['c'].clone()))
  return out
 def load(i):
  a,b=[('native_physical_capacity.pt','native_reverse_root.pt'),('native_second_exact_capacity.pt','native_second_preserve.pt')][i]
  model.load_state_dict(torch.load(STORE/a,map_location=d,weights_only=True),strict=False)
  model.DiffMLPs.net.load_state_dict(torch.load(STORE/b,map_location=d,weights_only=True))
  model.eval()
 for i,ex in enumerate(examples):
  load(i);current['source']=i
  model.forward_with_CFG=types.MethodType(cfg,model);diff.p_mean_variance=mean
  for seed in (3201,3202):
   torch.manual_seed(seed)
   model.generate([caption],ex['l']//4,18,1,geometry=ex['g'].reshape(1,12),contact_states=ex['st'][:,:,:64])
  model.forward_with_CFG=orig_cfg;diff.p_mean_variance=orig_mean
 model.load_state_dict(torch.load(STORE/'native_teacher_distill.pt',map_location=d,weights_only=True),strict=False)
 out={}
 for item in cache:
  i=item['source'];ex=examples[i];mask=item['mask']
  ti=torch.full((len(item['x']),),int(diff.timestep_map[item['t']]),device=d,dtype=torch.long)
  pad=torch.zeros((1,16),device=d,dtype=torch.bool)
  ct=model.contact_tokens(ex['g'].reshape(1,12),ex['st'][:,:,:64],pad)
  hidden=model.forward(item['latents'],txt,pad,contact=ct)[mask]
  pred=model.DiffMLPs.net(item['x'],ti,c=hidden)
  head_only=model.DiffMLPs.net(item['x'],ti,c=item['c'])
  key=(ids[i],item['t']);out.setdefault(key,[]).append(dict(
   xstart_mse=float((pred-item['teacher']).square().mean()),
   head_only_mse=float((head_only-item['teacher']).square().mean()),
   context_rms=float((hidden-item['c']).square().mean().sqrt())))
 rows=[dict(source=k[0],t=k[1],**{m:float(np.mean([v[m] for v in vals])) for m in vals[0]},n=len(vals)) for k,vals in sorted(out.items())]
 result=dict(rows=rows,scope='Identical teacher-native reverse states at 11 timesteps, two noise seeds per source. Head-only uses teacher hidden conditioning; full uses student hidden. No training.')
 dump(HERE/'results/native_teacher_schedule_trace.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
