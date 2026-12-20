"""Probe whether native MAR hidden differences retain learnable plan information."""
from common import *
from generator import setup
from paired_local import CFG
import argparse
@torch.inference_mode()
def extract(split):
 f=STORE/f'hidden_plan_{split}.npz'
 if f.exists():return
 d,model,_,_=setup();z=dict(np.load(STORE/f'paired_local_{split}.npz'));rows=read(HERE/'manifests/splits.json')['splits'][split]
 hs=[];ys=[];groups=[];raw=[];baseline_pred=[]
 diff=model.DiffMLPs.train_diffusion
 for start in range(0,len(z['indices']),4):
  ix=np.arange(start,min(start+4,len(z['indices'])));l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  ctx=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt];g=torch.tensor(z['geometry'][ix],device=d)
  st=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(ctx),ctx).repeat_interleave(2,0);vm=valid.repeat_interleave(2,0)
  ct=model.contact_tokens(g.repeat_interleave(2,0).reshape(-1,12),st.reshape(-1,2,4*nt),~vm)
  h=model.forward(inp,model.encode_text([c for c in caps for _ in range(2)]),~vm,contact=ct)
  h=h.reshape(len(ix),2,nt,-1).permute(0,2,1,3)[mask]
  y=target.permute(0,2,1,3)[mask]
  torch.manual_seed(CFG['seed']+start);t=torch.full((len(y),),49,device=d,dtype=torch.long)
  noisy=diff.q_sample(y.mean(1),t,noise=torch.randn_like(y[:,0]))
  pred=torch.stack([model.DiffMLPs.net(noisy,t,c=h[:,s]) for s in (0,1)],1)
  one=torch.nn.functional.one_hot(st.reshape(len(ix),2,2,nt,4),7).permute(0,3,1,2,4,5).reshape(len(ix),nt,2,56)
  raw.append((one[:,:,1]-one[:,:,0])[mask].float().cpu())
  hs.append((h[:,1]-h[:,0]).cpu());ys.append((y[:,1]-y[:,0]).cpu());baseline_pred.append((pred[:,1]-pred[:,0]).cpu())
  groups.extend(np.repeat(ix,mask.sum(1).cpu().numpy()).tolist())
 np.savez_compressed(f,hidden=torch.cat(hs).numpy(),target=torch.cat(ys).numpy(),raw=torch.cat(raw).numpy(),
  pred=torch.cat(baseline_pred).numpy(),groups=np.array(groups),ids=z['indices'])
 print(split,'tokens',len(groups),flush=True)
def fit():
 tr=dict(np.load(STORE/'hidden_plan_train.npz'));dv=dict(np.load(STORE/'hidden_plan_development.npz'))
 out={}
 for key in ('raw','hidden'):
  x=torch.tensor(tr[key]).double();y=torch.tensor(tr['target']).double()
  scale=x.square().mean(0).sqrt().clamp_min(1e-6);x=x/scale
  w=torch.linalg.solve(x.T@x+torch.eye(x.shape[-1],dtype=x.dtype),x.T@y)
  torch.save(dict(w=w.float(),scale=scale.float()),STORE/f'plan_probe_{key}.pt')
  for split,z in [('train',tr),('development',dv)]:
   p=(torch.tensor(z[key]).double()/scale)@w
   q=torch.tensor(z['target']).double();native=torch.tensor(z['pred']).double()
   records=[]
   for i in range(len(z['ids'])):
    ix=z['groups']==i;v=q[ix];a=p[ix];n=native[ix]
    def mse(t):return float((t-v).square().mean())
    records.append(dict(mse=mse(a),zero=mse(torch.zeros_like(a)),native=mse(n),
     gain=float((a*v).sum()/v.square().sum().clamp_min(1e-12)),
     cosine=float(torch.nn.functional.cosine_similarity(a.flatten(),v.flatten(),dim=0))))
   out.setdefault(key,{})[split]={k:ci([r[k] for r in records]) for k in records[0]}
   out[key][split]['mse_change']=ci([r['mse']-r['zero'] for r in records])
   out[key][split]['vs_native']=ci([r['mse']-r['native'] for r in records])
   dump(STORE/f'plan_probe_{key}_{split}_cases.json',records)
 dump(HERE/'results/hidden_plan_control.json',dict(metrics=out,
  method='Ridge 1 on RMS-scaled plan differences, separate raw ordered state and frozen native MAR hidden probes. Fixed same-input t49 native head comparator.',
  scope='Linear difference probes only; no generated motion or promotion. Source bootstrap.'))
 print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit']);p.add_argument('--split',default='train');a=p.parse_args()
 extract(a.split) if a.stage=='extract' else fit()
