"""Post-rejection diagnosis of the fitted adapter on its exact screened targets."""
from common import *
from generator import setup,CONFIG
import argparse
@torch.inference_mode()
def main(split):
 d,model,_,_=setup();z=dict(np.load(STORE/f'generator_{split}.npz'))
 rows=read(HERE/'manifests/splits.json')['splits'][split]
 candidate=torch.load(STORE/'generator_contact_delta.pt',map_location=d,weights_only=True)
 params=dict(model.named_parameters());original={k:params[k].detach().clone() for k in candidate}
 records=[];diff=model.DiffMLPs.train_diffusion
 for start in range(0,len(z['ids']),4):
  ix=np.arange(start,min(start+4,len(z['ids'])))
  h=torch.tensor(z['hybrid'][ix],device=d);mask=torch.tensor(z['mask'][ix],device=d)
  l=torch.tensor(z['lengths'][ix],device=d);g=torch.tensor(z['geometry'][ix],device=d).reshape(-1,12)
  st=torch.tensor(z['states'][ix],device=d);nt=int((l//4).max())
  h=h[:,:nt];mask=mask[:,:nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['ids'][i])]['caption'] for i in ix]
  txt=model.encode_text(caps);ct=model.contact_tokens(g,st[:,:,:4*nt],~valid)
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(h),h)
  torch.manual_seed(CONFIG['seed']+start)
  noise=torch.randn_like(h[mask]);target=h[mask];sizes=mask.sum(1).tolist();vals={}
  for name,w in [('baseline',original),('repair',candidate)]:
   for k,v in w.items():params[k].copy_(v)
   cond=model.forward(inp,txt,~valid,contact=ct)[mask]
   for t in (0,25,49):
    ts=torch.full((len(target),),t,device=d,dtype=torch.long)
    noisy=diff.q_sample(target,ts,noise=noise)
    pred=model.DiffMLPs.net(noisy,ts,c=cond)
    err=(pred-target).square().mean(-1)
    vals[name,t]=[float(q.mean()) for q in err.split(sizes)]
  for j,i in enumerate(ix):
   records.append(dict(id=rows[int(z['ids'][i])]['source_id'],**{name:{str(t):vals[name,t][j] for t in (0,25,49)} for name in ('baseline','repair')}))
 result=dict(split=split,n=len(records),paired={str(t):ci([r['repair'][str(t)]-r['baseline'][str(t)] for r in records]) for t in (0,25,49)},
  metrics={name:{str(t):ci([r[name][str(t)] for r in records]) for t in (0,25,49)} for name in ('baseline','repair')},
  scope='Masked direct-xstart MSE on physically screened hybrid targets, same noise. Post-rejection diagnostic; not a promotion criterion.')
 dump(STORE/f'generator_fit_diagnostic_{split}_cases.json',records)
 dump(HERE/f'results/generator_fit_diagnostic_{split}.json',result);print(json.dumps(result['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','development']);main(p.parse_args().split)
