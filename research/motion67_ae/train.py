import argparse, hashlib, json, random, time, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from models.AE import AE_models
from utils.cawd import ric_to_cawd, cawd_to_ric, DEFAULT_LAMBDA

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
OUT=ROOT/'research/motion67_ae/results'
SEED=3407; BATCH=256; T=64; STEPS=(1000,2000,5000,10000)

def H(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def load(split):
 ids=[x.strip() for x in (DATA/(split+'.txt')).read_text().splitlines() if x.strip()]; rows=[]
 for mid in ids:
  p=DATA/'new_joint_vecs'/(mid+'.npy')
  if p.exists():
   x=np.load(p)[:,:67].astype(np.float32)
   if len(x)>=T: rows.append((mid,x))
 return rows
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--arm',choices=['native','cawd','motion67','intrinsic'],required=True); ap.add_argument('--gpu',type=int,required=True); a=ap.parse_args(); arm=a.arm
 if arm=='intrinsic':
  from candidate import encode
 else:
  from motion67 import encode
 out=OUT/arm;out.mkdir(parents=True,exist_ok=True); device=torch.device(f'cuda:{a.gpu}'); torch.cuda.set_device(device); torch.set_num_threads(2)
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 tr=load('train'); va=load('val');
 rng=np.random.default_rng(SEED); mids=rng.integers(0,len(tr),size=(10000,BATCH)); starts=np.stack([rng.integers(0,len(tr[int(i)][1])-T+1) for i in mids.flat]).reshape(mids.shape)
 np.savez_compressed(out/'stream.npz',motion_index=mids,starts=starts,train_ids=np.array([i for i,_ in tr])); stream_hash=H(np.column_stack([mids.ravel(),starts.ravel()]))
 stats_ids=[]; stats_starts=[]
 if arm in ('motion67','intrinsic'):
  stat_rng=np.random.default_rng(SEED); samples=[]
  # Fixed sample of up to three valid training crops per split entry, order preserved.
  for mid,x in tr:
   ns=min(3,max(1,len(x)//T)); ss=stat_rng.integers(0,len(x)-T+1,size=ns); stats_ids.extend([mid]*len(ss)); stats_starts.extend(ss.tolist())
   samples.extend([encode(x[s:s+T]) for s in ss])
  mu,sd=__import__('panel').fit_motion67(samples)
 elif arm=='native':
  mu=np.load(DATA/'Mean.npy').astype(np.float64)[None,:];sd=np.load(DATA/'Std.npy').astype(np.float64)[None,:]
 else:
  # CAWD stats use the fixed crop stream, sampled uniformly from eligible training motions.
  from utils.cawd import CAWDNormalizer
  sm=[]; srng=np.random.default_rng(SEED)
  for mid,xx in tr:
   ns=min(3,max(1,len(xx)//T)); ss=srng.integers(0,len(xx)-T+1,size=ns); stats_ids.extend([mid]*len(ss)); stats_starts.extend(ss.tolist())
   for st in ss: sm.append(ric_to_cawd(torch.from_numpy(xx[int(st):int(st)+T]),lam=DEFAULT_LAMBDA).numpy())
  mu=np.stack([np.concatenate([y[:-1] for y in sm]).mean(0),np.stack([y[-1] for y in sm]).mean(0)]);sd=np.stack([np.concatenate([y[:-1] for y in sm]).std(0),np.stack([y[-1] for y in sm]).std(0)]).clip(1e-7)
 np.savez(out/'normalizer.npz',mean=mu,std=sd,representation=arm)
 if stats_ids: np.savez_compressed(out/'normalizer_sample.npz',motion_ids=np.asarray(stats_ids),starts=np.asarray(stats_starts,dtype=np.int64))
 def transform(raw):
  if arm=='native': y=raw; m=np.broadcast_to(mu[0],y.shape);s=np.broadcast_to(sd[0],y.shape)
  elif arm=='cawd':
   y=ric_to_cawd(raw,lam=DEFAULT_LAMBDA);m=torch.as_tensor(np.broadcast_to(mu[0],y.shape).copy(),device=y.device,dtype=y.dtype);s=torch.as_tensor(np.broadcast_to(sd[0],y.shape).copy(),device=y.device,dtype=y.dtype);m[:,-1]=torch.as_tensor(mu[1],device=y.device,dtype=y.dtype);s[:,-1]=torch.as_tensor(sd[1],device=y.device,dtype=y.dtype)
  else:
   y=torch.as_tensor(np.stack([encode(x) for x in raw.detach().cpu().numpy()]),device=device,dtype=torch.float32); m=torch.as_tensor(__import__('panel').levels(mu,T),device=device,dtype=y.dtype);s=torch.as_tensor(__import__('panel').levels(sd,T),device=device,dtype=y.dtype)
  return (y-torch.as_tensor(m,device=device,dtype=torch.float32))/(torch.as_tensor(s,device=device,dtype=torch.float32).clamp_min(1e-7))
 # One fresh common initialization is deterministically regenerated in every process.
 random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
 model=AE_models['AE_Model'](input_width=67).to(device); init={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; ih=H(torch.cat([v.flatten() for v in init.values()]).numpy())
 opt=torch.optim.AdamW(model.parameters(),lr=2e-4,betas=(.9,.99),weight_decay=0.)
 cfg=dict(base='3a925722dd2e4a8a249fcea9d15e35d0a075f692',arm=arm,seed=SEED,batch=BATCH,window=T,steps=10000,gpu=a.gpu,device=str(device),stream_sha256=stream_hash,init_sha256=ih,train=len(tr),val=len(va),data=str(DATA))
 if arm=='intrinsic':
  cfg['base']='3352e9b17cab891cdfc5e6aaa9b0b02e3c8f3036'
 (out/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
 # matched deterministic first 128 val clips, cropped to protocol length
 evalrows=va[:128]; model.train(); t0=time.time(); log=(out/'train.jsonl').open('w')
 for step in range(1,10001):
  raw=np.stack([tr[int(i)][1][int(s):int(s)+T] for i,s in zip(mids[step-1],starts[step-1])]); raw=torch.from_numpy(raw).to(device)
  x=transform(raw); lr=2e-4*min(step/2000.,1.)
  for pg in opt.param_groups: pg['lr']=lr
  pred=model(x); loss=F.smooth_l1_loss(pred,x)+F.smooth_l1_loss(pred[...,4:67],x[...,4:67]); opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if step%100==0: log.write(json.dumps(dict(step=step,loss=float(loss.detach()),lr=lr,sec=time.time()-t0))+'\n'); log.flush(); print(arm,step,float(loss.detach()),flush=True)
  if step in STEPS:
   torch.save(dict(model=model.state_dict(),normalizer=str(out/'normalizer.npz'),representation=arm,step=step,config=cfg),out/f'ae_step{step:05d}.pt')
 log.close()
if __name__=='__main__': main()
