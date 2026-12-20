"""Paired local retiming with exactly identical visible latent context.

The supplied contact path is the only varying conditioning input within a pair.
Native xstart MSE is evaluated on the same masked span for both examples.
"""
from common import *
from retimed import interp
from generator import setup,pad_lat
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from utils.motion_process import recover_root_rot_pos,recover_from_ric,qrot
import argparse
CFG=dict(seed=2026122100,train_sources=512,dev_sources=128,warp=.12,updates=300,batch_pairs=4,lr=1e-5)
def local_indices(n,device,sign):
 # Valid token-aligned central span and two-token context guard on either side.
 span=max(32,int(n*.55)//4*4)
 start=((n-span)//8)*4;end=start+span
 idx=torch.arange(n,device=device,dtype=torch.float32)
 u=((idx-start)/(span-1)).clamp(0,1)
 ix=idx+sign*CFG['warp']*(span-1)*torch.sin(torch.pi*u).square()
 return ix,max(0,start-8)//4,min(n//4,(end+8+3)//4)
def local_warp(raw,sign):
 n=len(raw);ix,lo,hi=local_indices(n,raw.device,sign)
 _,root=recover_root_rot_pos(raw)
 angle=torch.cumsum(torch.cat((raw.new_zeros(1),raw[:-1,0])),0)
 aa=interp(angle,ix);rr=interp(root,ix);out=interp(raw,ix)
 out[:-1,0]=torch.diff(aa)
 qq=raw.new_zeros(n-1,4);qq[:,0]=torch.cos(aa[1:]);qq[:,2]=torch.sin(aa[1:])
 out[:-1,1:3]=qrot(qq,torch.diff(rr,dim=0))[:,[0,2]]
 out[:,3]=rr[:,1]
 return out,ix,lo,hi
@torch.inference_mode()
def extract(split):
 f=STORE/f'paired_local_{split}.npz'
 if f.exists():return
 d,model,post,ae=setup();rows=read(HERE/'manifests/splits.json')['splits'][split]
 rows=rows[:CFG['train_sources'] if split=='train' else CFG['dev_sources']]
 rng=torch.Generator().manual_seed(CFG['seed']);sc=read(baseline.STORE/'scales_64.json')
 arr={k:[] for k in ('context','targets','mask','geometry','states','lengths','indices')};checks=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
  g,_=post.geometry_encoder(a,t,fl,side);frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,a.shape[1])
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  ref=pad_lat(ae.encode(x).permute(0,2,1).contiguous());gc=g.reshape(-1,2,6)
  _,orig=observations(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
  om=metrics(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
  targets=[];states=[];masks=[];errors=[]
  for sign in (-1,1):
   xx=torch.zeros_like(x);ss=torch.zeros_like(st);mask=torch.zeros(len(rr),49,dtype=torch.bool,device=d);err=[]
   for i,n in enumerate(l.tolist()):
    w,ix,lo,hi=local_warp(x[i,:n]*sd+m,sign)
    xx[i,:n]=(w-m)/sd;ss[i,:,:n]=st[i,:,ix.round().long().clamp(0,n-1)]
    mask[i,lo:hi]=True
    err.append(float((recover_from_ric(w,22)-interp(recover_from_ric(x[i,:n]*sd+m,22),ix)).abs().max()))
   z=pad_lat(ae.encode(xx).permute(0,2,1).contiguous())
   targets.append(torch.where(mask[...,None],z,ref));states.append(ss);masks.append(mask);errors.append(err)
  assert torch.equal(masks[0],masks[1])
  decoded=[]
  for h in targets:
   yy=ae.decode_for_valid_lengths(h.permute(0,2,1),l//4)
   decoded.append(torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1])))
  measures=[];extras=[]
  for yy,ss in zip(decoded,states):
   _,mv=observations(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),ss.cpu(),sc)
   measures.append(mv);extras.append(metrics(yy.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),ss.cpu()))
  for i,n in enumerate(l.tolist()):
   changed=int(((states[0][i,:,:n]!=0)!=(states[1][i,:,:n]!=0)).sum())
   ok=changed>=4 and max(v[i] for v in errors)<=.01 and orig[i]['stick_cm_s'] is not None
   for mv,ex in zip(measures,extras):
    v=mv[i];refm=orig[i]
    ok=ok and v['stick_cm_s'] is not None and v['stick_cm_s']<=refm['stick_cm_s']+max(5,.1*refm['stick_cm_s'])
    ok=ok and v['root_travel_m']>=.9*refm['root_travel_m'] and ex[i]['penetration_max_m']<=om[i]['penetration_max_m']+.01
   checks.append(dict(id=rr[i]['source_id'],accepted=bool(ok),changed_foot_frames=changed,world_error_m=max(v[i] for v in errors)))
   if ok:
    mask=masks[0][i];ctx=ref[i].clone();ctx[mask]=0
    for k,v in zip(arr,(ctx,torch.stack([z[i] for z in targets]),mask,gc[i],torch.stack([s[i] for s in states]),l[i],start+i)):
     arr[k].append(v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
  if start%64==0:print(split,start,'/',len(rows),flush=True)
 dump(STORE/f'paired_local_{split}_screen.json',checks)
 np.savez_compressed(f,**{k:np.stack(v) for k,v in arr.items()}) if arr['indices'] else np.savez_compressed(f,indices=np.array([],dtype=int))
def fit():
 d,model,_,_=setup();z=dict(np.load(STORE/'paired_local_train.npz'))
 if len(z['indices'])<64:raise RuntimeError('Fewer than 64 valid causal pairs')
 model.eval().requires_grad_(False);names=[]
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:p.requires_grad_(True);names.append(n)
 train=[p for p in model.parameters() if p.requires_grad];initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
 opt=torch.optim.AdamW(train,lr=CFG['lr'],weight_decay=0.);rng=np.random.default_rng(CFG['seed']);torch.manual_seed(CFG['seed'])
 rows=read(HERE/'manifests/splits.json')['splits']['train'];log=[];diff=model.DiffMLPs.train_diffusion
 for step in range(CFG['updates']):
  ix=rng.integers(len(z['indices']),size=CFG['batch_pairs']);l=torch.tensor(z['lengths'][ix],device=d);nt=int((l//4).max())
  context=torch.tensor(z['context'][ix],device=d)[:,:nt];mask=torch.tensor(z['mask'][ix],device=d)[:,:nt]
  target=torch.tensor(z['targets'][ix],device=d)[:,:,:nt];g=torch.tensor(z['geometry'][ix],device=d)
  states=torch.tensor(z['states'][ix],device=d)[:,:,:,:4*nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(context),context)
  inp=inp.repeat_interleave(2,0);valid=valid.repeat_interleave(2,0);mask=mask.repeat_interleave(2,0)
  ct=model.contact_tokens(g.repeat_interleave(2,0).reshape(-1,12),states.reshape(-1,2,4*nt),~valid)
  hidden=model.forward(inp,model.encode_text([c for c in caps for _ in range(2)]),~valid,contact=ct)[mask]
  y=target.reshape(-1,nt,512)[mask]
  # Identical timestep and noise for corresponding target tokens in each pair.
  count=int(torch.tensor(z['mask'][ix]).sum());t=torch.randint(diff.num_timesteps,(count,),device=d)
  noise=torch.randn(count,512,device=d)
  lengths=mask.sum(1).tolist();ts=[];ns=[];pos=0
  for k in range(0,len(lengths),2):
   n=lengths[k];ts.extend((t[pos:pos+n],t[pos:pos+n]));ns.extend((noise[pos:pos+n],noise[pos:pos+n]));pos+=n
  ts=torch.cat(ts);ns=torch.cat(ns);noisy=diff.q_sample(y,ts,noise=ns)
  loss=(model.DiffMLPs.net(noisy,ts,c=hidden)-y).square().mean()
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(train,1.);opt.step();log.append(float(loss.detach()))
 delta={n:p.detach().cpu() for n,p in model.named_parameters() if n in names}
 torch.save(delta,STORE/'paired_local_delta.pt')
 dump(STORE/'paired_local_fit.json',dict(config=CFG,updates=len(log),pairs=len(z['indices']),loss=log,names=names,
  displacement=sum(float((delta[n]-initial[n]).square().sum()) for n in names)**.5,sha256=sha(STORE/'paired_local_delta.pt')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit']);p.add_argument('--split',default='train');a=p.parse_args()
 extract(a.split) if a.stage=='extract' else fit()
