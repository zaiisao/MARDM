"""Bounded positive control for the paired conditional-difference signal."""
from common import *
from generator import setup
from paired_local import CFG
def main():
 d,model,_,_=setup();model.eval().requires_grad_(False)
 train=[];names=[]
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:p.requires_grad_(True);train.append(p);names.append(n)
 z=dict(np.load(STORE/'paired_local_train.npz'));rows=read(HERE/'manifests/splits.json')['splits']['train']
 ix=np.arange(4);l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
 ctx=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
 target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt]
 g=torch.tensor(z['geometry'][ix],device=d);st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt]
 valid=torch.arange(nt,device=d)[None]<l[:,None]//4
 caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
 inp=torch.where(mask[...,None],model.mask_latent.expand_as(ctx),ctx).repeat_interleave(2,0)
 vm=valid.repeat_interleave(2,0)
 txt=model.encode_text([c for c in caps for _ in range(2)])
 y=target.permute(0,2,1,3)[mask];truth=y[:,1]-y[:,0]
 torch.manual_seed(2026122130);ts=torch.full((len(y),),49,device=d,dtype=torch.long)
 noisy=model.DiffMLPs.train_diffusion.q_sample(y.mean(1),ts,noise=torch.randn_like(y[:,0]))
 opt=torch.optim.AdamW(train,lr=1e-5,weight_decay=0.);log=[]
 for step in range(301):
  ct=model.contact_tokens(g.repeat_interleave(2,0).reshape(-1,12),st.reshape(-1,2,4*nt),~vm)
  h=model.forward(inp,txt,~vm,contact=ct).reshape(4,2,nt,-1).permute(0,2,1,3)[mask]
  pred=torch.stack([model.DiffMLPs.net(noisy,ts,c=h[:,s]) for s in (0,1)],1)
  delta=pred[:,1]-pred[:,0];loss=(delta-truth).square().mean()
  if step in (0,50,100,200,300):
   log.append(dict(step=step,mse=float(loss.detach()),gain=float(((delta*truth).sum()/truth.square().sum()).detach()),
    cosine=float(torch.nn.functional.cosine_similarity(delta.flatten(),truth.flatten(),dim=0).detach())))
  if step==300:break
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(train,1.);opt.step()
 dump(HERE/'results/contrast_positive_control.json',dict(metrics=log,source_ids=[rows[int(z['indices'][i])]['source_id'] for i in ix],
  config=dict(updates=300,lr=1e-5,timestep=49,seed=2026122130,trainable='contact adapter and cross attention'),
  scope='Four fixed training pairs, fixed midpoint noise, direct difference objective. A memorization control only. No checkpoint promoted.'))
 print(json.dumps(log),flush=True)
if __name__=='__main__':main()
