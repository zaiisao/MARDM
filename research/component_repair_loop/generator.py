"""Context-consistent contact-adapter repair with a native-generation screen.

The target is the decoded hybrid itself. Only hybrids passing fixed physical
and movement checks are eligible. No arbitrary generated context is paired
with an incompatible original target.
"""
from common import *
from cv_stats import sample_chain
from physical import observations
from diagnostics.motion_metrics import metrics
from diagnostics.components import text_encoder,encode
from models.foot_contact.inference import recover_world_joints
import argparse
CONFIG=dict(train_sources=256,development_sources=64,alpha=.25,updates=300,batch=8,lr=1e-5,
 seed=2026122010,trainable='contact_adapter and contact_cross_attn only',
 screen='hybrid stick <= reference + max(5 cm/s, 10%); root and swing >= 90% reference; penetration <= reference + 0.01 m',
 objective='native direct-xstart MSE on masked tokens of physically screened coherent hybrid',
 mask='random half valid tokens',timestep='uniform native')
def setup():
 d=device();model,post,ae=baseline.models(d,'P0');return d,model,post,ae
def pad_lat(z,nt=49):
 return torch.nn.functional.pad(z,(0,0,0,nt-z.shape[1]))
@torch.inference_mode()
def extract(split):
 file=STORE/f'generator_{split}.npz'
 if file.exists():return
 d,model,post,ae=setup();rows=read(HERE/'manifests/splits.json')['splits'][split]
 rows=rows[:CONFIG['train_sources'] if split=='train' else CONFIG['development_sources']]
 rng=torch.Generator().manual_seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed'])
 sc=read(baseline.STORE/'scales_64.json');arrays={k:[] for k in ('hybrid','mask','geometry','states','lengths','ids')};reports=[]
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,sd)
  txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
  fl=l.repeat_interleave(2);g,_=post.geometry_encoder(a,t,fl,side)
  frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,a.shape[1])
  st=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,196).to(d)
  torch.manual_seed(CONFIG['seed']+start)
  ref=ae.encode(x).permute(0,2,1).contiguous()
  gen=model.generate([r['caption'] for r in rr],l//4,18,1,geometry=g.reshape(-1,12),
   contact_states=st[:,:,:4*int((l//4).max())]).permute(0,2,1)
  gen=pad_lat(gen);valid=torch.arange(49,device=d)[None]<l[:,None]//4
  mask=(torch.rand(valid.shape,device=d)<.5)&valid
  # Preserve the same full sequence as the supervision target and visible context.
  hybrid=torch.where((valid&~mask)[...,None],ref+CONFIG['alpha']*(gen-ref),ref)
  def decode(lat):
   y=ae.decode_for_valid_lengths(lat.permute(0,2,1),l//4)
   return torch.nn.functional.pad(y,(0,0,0,196-y.shape[1]))
  yr=decode(ref);yh=decode(hybrid)
  lc,mc,scd,gc,stc=l.cpu(),m.cpu(),sd.cpu(),g.reshape(-1,2,6).cpu(),st.cpu()
  _,mr=observations(yr.cpu(),lc,mc,scd,gc,stc,sc)
  _,mh=observations(yh.cpu(),lc,mc,scd,gc,stc,sc)
  for r,extra in zip(mr,metrics(yr.cpu(),lc,mc,scd,gc,stc)):r.update(extra)
  for r,extra in zip(mh,metrics(yh.cpu(),lc,mc,scd,gc,stc)):r.update(extra)
  for i,r in enumerate(rr):
   a0,a1=mr[i],mh[i]
   def preserve(k):
    return a0.get(k) is None or a0[k]<1e-8 or (a1.get(k) is not None and a1[k]>=.9*a0[k])
   speed=a0.get('stick_cm_s');hs=a1.get('stick_cm_s')
   pen0=a0['penetration_max_m'];pen1=a1['penetration_max_m']
   ok=(speed is not None and hs is not None and hs<=speed+max(5,.1*speed) and
       preserve('root_travel_m') and preserve('swing_speed') and pen1<=pen0+.01 and bool(mask[i].any()))
   rms=float((hybrid[i,valid[i]&~mask[i]]-ref[i,valid[i]&~mask[i]]).square().mean().sqrt())
   ok=ok and np.isfinite(rms) and rms>0
   reports.append(dict(id=r['source_id'],accepted=bool(ok),context_rms=rms,reference=a0,hybrid=a1))
   if ok:
    for k,v in zip(arrays,(hybrid[i],mask[i],g.reshape(-1,2,6)[i],st[i],l[i],start+i)):
     arrays[k].append(v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
  if start%64==0:print(split,start,'/',len(rows),flush=True)
 dump(STORE/f'generator_{split}_screen.json',reports)
 if not arrays['ids']:
  np.savez_compressed(file,ids=np.array([],dtype=int));return
 np.savez_compressed(file,**{k:np.stack(v) for k,v in arrays.items()})
def fit():
 d,model,post,ae=setup();z=dict(np.load(STORE/'generator_train.npz'))
 if len(z['ids'])<64:raise RuntimeError('Fewer than 64 physically screened training hybrids; no fit authorized by screen')
 model.eval();model.requires_grad_(False)
 names=[]
 for n,p in model.named_parameters():
  if n.startswith('contact_adapter.') or '.contact_cross_attn.' in n:
   p.requires_grad_(True);names.append(n)
 train=[p for p in model.parameters() if p.requires_grad]
 initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if n in names}
 opt=torch.optim.AdamW(train,lr=CONFIG['lr'],weight_decay=0.)
 rng=np.random.default_rng(CONFIG['seed']);rows=read(HERE/'manifests/splits.json')['splits']['train']
 for step in range(CONFIG['updates']):
  ix=rng.integers(len(z['ids']),size=CONFIG['batch'])
  h=torch.tensor(z['hybrid'][ix],device=d);mask=torch.tensor(z['mask'][ix],device=d)
  l=torch.tensor(z['lengths'][ix],device=d);g=torch.tensor(z['geometry'][ix],device=d).reshape(-1,12)
  st=torch.tensor(z['states'][ix],device=d);nt=int((l//4).max())
  h=h[:,:nt];mask=mask[:,:nt];valid=torch.arange(nt,device=d)[None]<l[:,None]//4
  caps=[rows[int(z['ids'][i])]['caption'] for i in ix]
  inp=torch.where(mask[...,None],model.mask_latent.expand_as(h),h)
  txt=model.encode_text(caps);ct=model.contact_tokens(g,st[:,:,:4*nt],~valid)
  hidden=model.forward(inp,txt,~valid,contact=ct)
  loss=model.DiffMLPs(z=hidden[mask],target=h[mask])
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(train,1.);opt.step()
  if (step+1)%50==0:print('update',step+1,'loss',float(loss.detach()),flush=True)
 delta={n:p.detach().cpu() for n,p in model.named_parameters() if n in names}
 torch.save(delta,STORE/'generator_contact_delta.pt')
 disp=sum(float((delta[n]-initial[n]).square().sum()) for n in names)**.5
 dump(STORE/'generator_fit.json',dict(config=CONFIG,train_sources=len(z['ids']),names=names,
  displacement=disp,sha256=sha(STORE/'generator_contact_delta.pt')))
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit']);p.add_argument('--split',default='train');a=p.parse_args()
 if a.stage=='extract':extract(a.split)
 else:fit()
if __name__=='__main__':main()
