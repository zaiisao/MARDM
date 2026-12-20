"""Protect text-sensitive native xstart directions in the direct plan repair."""
from common import *
from generator import setup
from paired_local import CFG
@torch.inference_mode()
def fit():
 d,model,_,_=setup();z=dict(np.load(STORE/'paired_local_train.npz'));rows=read(HERE/'manifests/splits.json')['splits']['train']
 diff=model.DiffMLPs.train_diffusion
 cov=torch.zeros(512,512,dtype=torch.float64);count=0
 for start in range(0,len(z['indices']),4):
  ix=np.arange(start,min(start+4,len(z['indices'])));l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  ctx=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt];g=torch.tensor(z['geometry'][ix],device=d)
  st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  # Fixed cyclic caption exchange across the entire training source list.
  alt=[rows[int(z['indices'][(int(i)+37)%len(z['indices'])])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(ctx),ctx)
  ct=model.contact_tokens(g.reshape(-1,12),st[:,0],~valid)
  h=model.forward(inp,model.encode_text(caps),~valid,contact=ct)[mask]
  hh=model.forward(inp,model.encode_text(alt),~valid,contact=ct)[mask]
  y=target[:,0][mask];torch.manual_seed(CFG['seed']+start);ts=torch.full((len(y),),49,device=d,dtype=torch.long)
  x=diff.q_sample(y,ts,noise=torch.randn_like(y))
  delta=(model.DiffMLPs.net(x,ts,c=h)-model.DiffMLPs.net(x,ts,c=hh)).double().cpu()
  cov+=delta.T@delta;count+=len(delta)
 eig,vec=torch.linalg.eigh(cov/count);basis=vec[:,-16:]
 v=torch.load(STORE/'direct_plan_residual.pt',map_location='cpu',weights_only=True)
 w=v['w'].double();protected=w-(w@basis)@basis.T
 torch.save(dict(w=protected.float(),center=v['center']),STORE/'text_protected_plan.pt')
 tr=dict(np.load(STORE/'hidden_plan_development.npz'));x=torch.tensor(tr['raw']).double();y=torch.tensor(tr['target']).double();base=torch.tensor(tr['pred']).double()
 records=[]
 for i in range(len(tr['ids'])):
  ix=tr['groups']==i
  def mse(w):return float((base[ix]+x[ix]@w-y[ix]).square().mean())
  records.append(dict(original=mse(w),protected=mse(protected),baseline=float((base[ix]-y[ix]).square().mean())))
 out=dict(rank=16,train_tokens=count,text_energy_fraction=float(eig[-16:].sum()/eig.sum()),
  correction_energy_removed=float((w-protected).square().sum()/w.square().sum()),
  development={k:ci([r[k] for r in records]) for k in records[0]},
  delta=ci([r['protected']-r['baseline'] for r in records]),sha256=sha(STORE/'text_protected_plan.pt'),
  scope='Train-only text-swap sensitivity subspace at t49; removes 16 leading uncentered directions from the plan residual. Does not guarantee semantic preservation.')
 dump(HERE/'results/text_protected_target.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':fit()
