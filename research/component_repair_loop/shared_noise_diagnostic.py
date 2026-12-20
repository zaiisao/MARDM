"""Measure learned conditional differences on identical noisy inputs."""
from common import *
from paired_local import CFG
from generator import setup
import argparse
@torch.inference_mode()
def main(split):
 d,model,_,_=setup();z=dict(np.load(STORE/f'paired_local_{split}.npz'))
 rows=read(HERE/'manifests/splits.json')['splits'][split]
 cand=torch.load(STORE/'shared_noise_delta.pt',map_location=d,weights_only=True)
 params=dict(model.named_parameters());orig={k:params[k].detach().clone() for k in cand}
 records=[];diff=model.DiffMLPs.train_diffusion
 for start in range(0,len(z['indices']),4):
  ix=np.arange(start,min(start+4,len(z['indices'])))
  l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  ctx=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt]
  g=torch.tensor(z['geometry'][ix],device=d).reshape(-1,12)
  st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt]
  valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(ctx),ctx)
  inp=inp.repeat_interleave(2,0);vm=valid.repeat_interleave(2,0);mm=mask.repeat_interleave(2,0)
  ct=model.contact_tokens(g.repeat_interleave(2,0),st.reshape(-1,2,4*nt),~vm)
  txt=model.encode_text([c for c in caps for _ in range(2)])
  torch.manual_seed(CFG['seed']+start);noise=torch.randn_like(ctx)
  mid=target.mean(1);target_diff=target[:,1]-target[:,0]
  vals={}
  for name,w in [('baseline',orig),('repair',cand)]:
   for k,v in w.items():params[k].copy_(v)
   hidden=model.forward(inp,txt,~vm,contact=ct).reshape(len(ix),2,nt,-1)
   for t in (25,49):
    ts=torch.full((int(mask.sum()),),t,device=d,dtype=torch.long)
    noisy=diff.q_sample(mid[mask],ts,noise=noise[mask])
    pred=[]
    for side in (0,1):pred.append(model.DiffMLPs.net(noisy,ts,c=hidden[:,side][mask]))
    sizes=mask.sum(1).tolist()
    for j,(a,b,truth) in enumerate(zip(pred[0].split(sizes),pred[1].split(sizes),target_diff[mask].split(sizes))):
     delta=b-a;den=truth.square().sum().clamp_min(1e-12)
     vals[name,t,j]=dict(gain=float((delta*truth).sum()/den),cosine=float(torch.nn.functional.cosine_similarity(delta.flatten(),truth.flatten(),dim=0)),
      target_rms=float(truth.square().mean().sqrt()),pred_rms=float(delta.square().mean().sqrt()),mse=float((delta-truth).square().mean()))
  for j,i in enumerate(ix):
   records.append(dict(id=rows[int(z['indices'][i])]['source_id'],**{name:{str(t):vals[name,t,j] for t in (25,49)} for name in ('baseline','repair')}))
 out=dict(split=split,n=len(records),metrics={name:{str(t):{k:ci([r[name][str(t)][k] for r in records]) for k in ('gain','cosine','target_rms','pred_rms','mse')} for t in (25,49)} for name in ('baseline','repair')},
  paired={str(t):{k:ci([r['repair'][str(t)][k]-r['baseline'][str(t)][k] for r in records]) for k in ('gain','cosine','mse')} for t in (25,49)},
  scope='Same visible context and exactly identical noisy midpoint latent for both plans. Gain projects predicted plan difference onto target difference. No sampling or training.')
 dump(STORE/f'shared_noise_diagnostic_{split}_cases.json',records);dump(HERE/f'results/shared_noise_diagnostic_{split}.json',out)
 print(json.dumps(out['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['train','development']);main(p.parse_args().split)
