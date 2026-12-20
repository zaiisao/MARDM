"""Test whether native paired MSE allocates gradient to timing differences."""
from common import *
from generator import setup
from paired_local import CFG
def main():
 d,model,_,_=setup();model.eval().requires_grad_(False);params=[]
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:p.requires_grad_(True);params.append(p)
 z=dict(np.load(STORE/'paired_local_train.npz'));rows=read(HERE/'manifests/splits.json')['splits']['train']
 diff=model.DiffMLPs.train_diffusion;rng=np.random.default_rng(2026122120);records=[]
 for batch in range(8):
  ix=rng.choice(len(z['indices']),4,replace=False)
  l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  ctx=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  y=torch.tensor(z['targets'][ix],device=d)[:,:,:nt]
  g=torch.tensor(z['geometry'][ix],device=d).reshape(-1,12);st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt]
  valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(ctx),ctx).repeat_interleave(2,0)
  vm=valid.repeat_interleave(2,0);mm=mask.repeat_interleave(2,0)
  ct=model.contact_tokens(g.repeat_interleave(2,0),st.reshape(-1,2,4*nt),~vm)
  hidden=model.forward(inp,model.encode_text([c for c in caps for _ in range(2)]),~vm,contact=ct)
  hidden=hidden.reshape(len(ix),2,nt,-1).permute(0,2,1,3)[mask]
  target=y.reshape(-1,2,nt,512).permute(0,2,1,3)[mask]
  torch.manual_seed(2026122120+batch);noise=torch.randn_like(target[:,0])
  for t in (25,49):
   ts=torch.full((len(target),),t,device=d,dtype=torch.long)
   pred=torch.stack([model.DiffMLPs.net(diff.q_sample(target[:,s],ts,noise=noise),ts,c=hidden[:,s]) for s in (0,1)],1)
   common=(pred.mean(1)-target.mean(1)).square().mean()
   contrast=((pred[:,1]-pred[:,0])-(target[:,1]-target[:,0])).square().mean()/4
   def grad(loss):
    gs=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([g.reshape(-1) for g in gs if g is not None])
   a=grad(common);b=grad(contrast)
   records.append(dict(t=t,common=float(common.detach()),contrast=float(contrast.detach()),
    common_grad=float(a.norm()),contrast_grad=float(b.norm()),
    cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)),
    target_diff_energy=float((target[:,1]-target[:,0]).square().mean().detach()/4)))
 out={str(t):{k:ci([r[k] for r in records if r['t']==t]) for k in records[0] if k!='t'} for t in (25,49)}
 dump(HERE/'results/paired_gradient.json',dict(metrics=out,scope='Eight train-only batches, same timestep and noise in each pair. Native pair MSE decomposes exactly into common and quarter-scaled difference MSE.'))
 dump(STORE/'paired_gradient_cases.json',records);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
