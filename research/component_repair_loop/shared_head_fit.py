"""One train-calibrated paired contrast repair on frozen local examples."""
from common import *
from generator import setup
from paired_local import CFG
def main():
 d,model,_,_=setup();model.eval().requires_grad_(False)
 names=[]
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n or n.startswith('DiffMLPs.net.'):
   p.requires_grad_(True);names.append(n)
 train=[p for p in model.parameters() if p.requires_grad]
 initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
 cal=read(STORE/'paired_gradient_cases.json')
 weight=(sum(r['common_grad']**2 for r in cal)/sum(r['contrast_grad']**2 for r in cal))**.5
 z=dict(np.load(STORE/'paired_local_train.npz'));rows=read(HERE/'manifests/splits.json')['splits']['train']
 opt=torch.optim.AdamW(train,lr=CFG['lr'],weight_decay=0.);rng=np.random.default_rng(CFG['seed']);torch.manual_seed(CFG['seed'])
 diff=model.DiffMLPs.train_diffusion;log=[]
 for step in range(CFG['updates']):
  ix=rng.integers(len(z['indices']),size=CFG['batch_pairs']);l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  context=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt];g=torch.tensor(z['geometry'][ix],device=d)
  st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(context),context).repeat_interleave(2,0)
  vm=valid.repeat_interleave(2,0)
  ct=model.contact_tokens(g.repeat_interleave(2,0).reshape(-1,12),st.reshape(-1,2,4*nt),~vm)
  hidden=model.forward(inp,model.encode_text([c for c in caps for _ in range(2)]),~vm,contact=ct)
  hidden=hidden.reshape(len(ix),2,nt,-1).permute(0,2,1,3)[mask]
  y=target.permute(0,2,1,3)[mask]
  ts=torch.randint(diff.num_timesteps,(len(y),),device=d);noise=torch.randn_like(y[:,0])
  pred=torch.stack([model.DiffMLPs.net(diff.q_sample(y[:,s],ts,noise=noise),ts,c=hidden[:,s]) for s in (0,1)],1)
  common=(pred.mean(1)-y.mean(1)).square().mean()
  midpoint=diff.q_sample(y.mean(1),ts,noise=noise)
  shared=torch.stack([model.DiffMLPs.net(midpoint,ts,c=hidden[:,s]) for s in (0,1)],1)
  contrast=((shared[:,1]-shared[:,0])-(y[:,1]-y[:,0])).square().mean()/4
  loss=common+weight*contrast
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(train,1.);opt.step()
  log.append([float(common.detach()),float(contrast.detach())])
 delta={n:p.detach().cpu() for n,p in model.named_parameters() if n in names}
 torch.save(delta,STORE/'shared_head_delta.pt')
 dump(STORE/'shared_head_fit.json',dict(weight=weight,calibration='Unchanged coefficient from prior train-only native-pair gradient calibration',
  updates=len(log),config=CFG,names=names,loss=log,displacement=sum(float((delta[n]-initial[n]).square().sum()) for n in names)**.5,
  sha256=sha(STORE/'shared_head_delta.pt')))
 print('completed',len(log),'weight',weight,flush=True)
if __name__=='__main__':main()
