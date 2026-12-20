"""One bounded repair using time-warped recorded RIC and aligned contact paths.

Root increments are reconstructed in the native yaw convention. No generated
motion is used as a target. The two warps preserve the recorded path endpoints.
"""
from common import *
from cv_stats import sample_chain
from models.foot_contact.inference import recover_world_joints
from utils.motion_process import recover_root_rot_pos,qrot
from physical import observations
from diagnostics.motion_metrics import metrics
from generator import setup,pad_lat
import argparse
CFG=dict(train_sources=512,dev_sources=128,warp=.12,updates=300,batch=8,lr=1e-5,seed=2026122070)
def interp(x,u):
 lo=u.floor().long().clamp(0,len(x)-1);hi=(lo+1).clamp_max(len(x)-1)
 w=(u-lo).reshape((-1,)+(1,)*(x.ndim-1))
 return x[lo]*(1-w)+x[hi]*w
def warp(raw,amount):
 # raw contains exactly the 67 native unnormalized RIC features.
 n=len(raw);u=torch.linspace(0,1,n,device=raw.device)
 ix=(u+amount*torch.sin(torch.pi*u))*(n-1)
 q,root=recover_root_rot_pos(raw)
 angle=torch.atan2(q[:,2],q[:,0])
 # recover_root_rot_pos accumulates half-yaw without wrapping.
 angle=torch.cumsum(torch.cat((raw.new_zeros(1),raw[:-1,0])),0)
 aa=interp(angle,ix);rr=interp(root,ix);out=interp(raw,ix)
 out[:-1,0]=torch.diff(aa)
 qq=raw.new_zeros(n-1,4);qq[:,0]=torch.cos(aa[1:]);qq[:,2]=torch.sin(aa[1:])
 local=qrot(qq,torch.diff(rr,dim=0))
 out[:-1,1:3]=local[:,[0,2]]
 out[:,3]=rr[:,1]
 return out,ix
def validate_warp():
 from utils.motion_process import recover_from_ric
 d=torch.device('cpu');torch.manual_seed(1)
 raw=torch.randn(80,67)*.01;raw[:,3]=1
 same,_=warp(raw,0.)
 assert torch.allclose(raw,same,atol=3e-6),float((raw-same).abs().max())
 for v in (-CFG['warp'],CFG['warp']):
  w,ix=warp(raw,v)
  actual=recover_from_ric(w,22);expected=interp(recover_from_ric(raw,22),ix)
  assert float((actual-expected).abs().max())<.01
  assert bool((torch.diff(ix)>0).all())
 print('native RIC warp identity, monotonicity and world-joint contracts passed',flush=True)
@torch.inference_mode()
def extract(split):
 file=STORE/f'retimed_{split}.npz'
 if file.exists():return
 d,model,post,ae=setup();rows=read(HERE/'manifests/splits.json')['splits'][split]
 rows=rows[:CFG['train_sources'] if split=='train' else CFG['dev_sources']]
 rng=torch.Generator().manual_seed(CFG['seed'])
 arr={k:[] for k in ('latent','geometry','states','lengths','indices','sign')};checks=[]
 sc=read(baseline.STORE/'scales_64.json')
 for start in range(0,len(rows),8):
  rr=rows[start:start+8];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd);fl=l.repeat_interleave(2)
  txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
  g,_=post.geometry_encoder(a,t,fl,side);frame,vel=post.compatibility(a,t,g,fl)
  ini,edge=post.contact_prior(txt,g,side,a.shape[1])
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  for sign in (-1,1):
   xx=torch.zeros_like(x);ss=torch.zeros_like(st);errors=[]
   for i,n in enumerate(l.tolist()):
    w,ix=warp(x[i,:n]*sd+m,sign*CFG['warp']);xx[i,:n]=(w-m)/sd
    ss[i,:,:n]=st[i,:,ix.round().long()]
    from utils.motion_process import recover_from_ric
    expected=interp(recover_from_ric(x[i,:n]*sd+m,22),ix)
    actual=recover_from_ric(w,22)
    errors.append(float((actual-expected).abs().max()))
   gc=g.reshape(-1,2,6)
   _,orig=observations(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu(),sc)
   _,new=observations(xx.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),ss.cpu(),sc)
   ex=metrics(xx.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),ss.cpu())
   eo=metrics(x.cpu(),l.cpu(),m.cpu(),sd.cpu(),gc.cpu(),st.cpu())
   zz=pad_lat(ae.encode(xx).permute(0,2,1).contiguous())
   for i in range(len(rr)):
    a0,a1=orig[i],new[i]
    ok=(errors[i]<=.01 and a0['stick_cm_s'] is not None and a1['stick_cm_s'] is not None and
      a1['stick_cm_s']<=a0['stick_cm_s']+max(5,.1*a0['stick_cm_s']) and
      a1['root_travel_m']>=.9*a0['root_travel_m'] and
      ex[i]['penetration_max_m']<=eo[i]['penetration_max_m']+.01)
    checks.append(dict(id=rr[i]['source_id'],sign=sign,accepted=bool(ok),world_max_error_m=errors[i],
      stick_change_cm_s=None if a0['stick_cm_s'] is None or a1['stick_cm_s'] is None else a1['stick_cm_s']-a0['stick_cm_s']))
    if ok:
     for k,v in zip(arr,(zz[i],gc[i],ss[i],l[i],start+i,sign)):
      arr[k].append(v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
  if start%64==0:print(split,start,'/',len(rows),flush=True)
 dump(STORE/f'retimed_{split}_screen.json',checks)
 np.savez_compressed(file,**{k:np.stack(v) for k,v in arr.items()})
def fit():
 d,model,_,_=setup();z=dict(np.load(STORE/'retimed_train.npz'))
 if len(z['indices'])<128:raise RuntimeError('Insufficient physically screened retimed examples')
 model.eval().requires_grad_(False);names=[]
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:p.requires_grad_(True);names.append(n)
 train=[p for p in model.parameters() if p.requires_grad]
 init={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
 opt=torch.optim.AdamW(train,lr=CFG['lr'],weight_decay=0.);rng=np.random.default_rng(CFG['seed']);torch.manual_seed(CFG['seed'])
 rows=read(HERE/'manifests/splits.json')['splits']['train'];log=[]
 for step in range(CFG['updates']):
  ix=rng.integers(len(z['indices']),size=CFG['batch'])
  h=torch.tensor(z['latent'][ix],device=d);l=torch.tensor(z['lengths'][ix],device=d)
  g=torch.tensor(z['geometry'][ix],device=d).reshape(-1,12);st=torch.tensor(z['states'][ix],device=d)
  nt=int((l//4).max());h=h[:,:nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  mask=(torch.rand(valid.shape,device=d)<.5)&valid
  if not mask.any():continue
  caps=[rows[int(z['indices'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(h),h)
  txt=model.encode_text(caps);ct=model.contact_tokens(g,st[:,:,:4*nt],~valid)
  hidden=model.forward(inp,txt,~valid,contact=ct)
  loss=model.DiffMLPs(z=hidden[mask],target=h[mask])
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(train,1.);opt.step()
  log.append(float(loss.detach()))
 delta={n:p.detach().cpu() for n,p in model.named_parameters() if n in names}
 torch.save(delta,STORE/'retimed_contact_delta.pt')
 dump(STORE/'retimed_fit.json',dict(config=CFG,successful_updates=len(log),train_examples=len(z['indices']),
  train_sources=len(set(z['indices'].tolist())),loss=log,names=names,
  displacement=sum(float((delta[n]-init[n]).square().sum()) for n in names)**.5,sha256=sha(STORE/'retimed_contact_delta.pt')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['test','extract','fit']);p.add_argument('--split',default='train');a=p.parse_args()
 if a.stage=='test':
  validate_warp();dump(STORE/'retimed_contract.json',dict(passed=True,scope='native RIC warp identity, monotonicity and world-joint interpolation'))
 elif a.stage=='extract':extract(a.split)
 else:fit()
