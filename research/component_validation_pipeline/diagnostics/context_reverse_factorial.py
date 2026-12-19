"""Frozen native MAR interventions on visible context and reverse initialization.

All stochastic draws are paired. q-reference is a forward-noised reference proxy,
not the original training distribution. No optimizer or guidance is introduced.
"""
import sys,argparse
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from physical import observations
from diagnostics.motion_metrics import metrics
from cv_stats import ci

def reverse(diff,net,z,initial,t):
 x=initial
 for step in range(t,-1,-1):
  ts=torch.full((len(x),),step,device=x.device,dtype=torch.long)
  x=diff.p_sample(net,x,ts,clip_denoised=False,model_kwargs={'c':z},temperature=1.)['sample']
 return x

@torch.inference_mode()
def run(which,panel_name):
 device=seed_device();model,post,ae=models(device,which)
 n=24 if panel_name=='diagnostic' else 64
 z=dict(np.load(STORE/f'plans_{n}.npz'));allrows=panel(n)
 if panel_name=='new40':
  used={r['source_id'] for r in panel(24)}
  selected=[i for i,r in enumerate(allrows) if r['source_id'] not in used]
 else:selected=list(range(n))
 sc=json.loads((STORE/f'scales_{n}.json').read_text())
 output=STORE/f'factorial_{panel_name}_{which}';output.mkdir(exist_ok=True)
 settings=[('native49','generated'),('native49','reference'),
           ('gaussian25','generated'),('gaussian25','reference'),
           ('q25','generated'),('q25','reference')]
 if panel_name=='new40':
  settings=[('native49','generated'),('native49','reference'),
            ('gaussian25','reference'),('q25','reference')]
 results=[]
 for start in range(0,len(selected),4):
  ids=selected[start:start+4];l=torch.tensor(z['lengths'][ids],device=device)
  x=torch.tensor(z['x'][ids],device=device);g=torch.tensor(z['geometry'][ids],device=device)
  s=torch.tensor(z['states'][ids],device=device)
  target=ae.encode(x).permute(0,2,1)[:,:int((l//4).max())].contiguous()
  caps=[allrows[i]['caption'] for i in ids];b=len(ids);nt=target.shape[1]
  valid=torch.arange(nt,device=device)[None]<l[:,None]//4
  original_forward=model.forward_with_CFG;original_sample=model.DiffMLPs.sample
  def measure(lat,setting):
   y=ae.decode_for_valid_lengths(lat.permute(0,2,1),l//4)
   y=torch.nn.functional.pad(y,(0,0,0,196-y.shape[1])).cpu()
   vals,movement=observations(y,l.cpu(),torch.tensor(z['mean']),torch.tensor(z['std']),g.cpu(),s.cpu(),sc)
   extra=metrics(y,l.cpu(),torch.tensor(z['mean']),torch.tensor(z['std']),g.cpu(),s.cpu())
   for k,i in enumerate(ids):
    results.append(dict(source=i,setting=setting,**movement[k],**extra[k],
      latent_mse=float((lat[k,valid[k]]-target[k,valid[k]]).square().mean())))
  for init,context in settings:
   seed(SEED+start);priorities=torch.rand(b,nt,device=device);current={}
   def forward(*args,**kw):
    mask=kw['mask'];current['mask']=mask
    if context=='reference':
     args=list(args);args[0]=torch.where((valid&~mask)[...,None],target,args[0]);args=tuple(args)
    return original_forward(*args,**kw)
   def sample(h,temperature=1.,cfg=1.):
    if cfg!=1:raise ValueError('factorial is CFG=1 only')
    mask=current['mask'];noise=torch.randn(len(h),model.DiffMLPs.in_channels).to(device)
    d=model.DiffMLPs.gen_diffusion
    if init=='q25':
     times=torch.full((len(h),),25,device=device,dtype=torch.long)
     initial=d.q_sample(target[mask],times,noise=noise)
    else:initial=noise
    return reverse(d,model.DiffMLPs.net,h,initial,25)
   kw=dict(geometry=g.reshape(b,12),contact_states=s[:,:,:4*nt],initial_priorities=priorities)
   with patch.object(model,'forward_with_CFG',forward):
    if init=='native49':lat=model.generate(caps,l//4,18,1,**kw)
    else:
     with patch.object(model.DiffMLPs,'sample',sample):lat=model.generate(caps,l//4,18,1,**kw)
   lat=lat.permute(0,2,1)
   measure(lat,init+'_'+context)
   if init=='native49' and context=='generated':
    # Match the earlier native run exactly when the same source batch is used.
    if panel_name=='diagnostic':
     f=STORE/f'gen_24_{which}_correct_cfg1_d0'/f'batch_{start:03d}.npz'
     prior=np.load(f)['motion'];yy=ae.decode_for_valid_lengths(lat.permute(0,2,1),l//4)
     yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1])).cpu().numpy()
     if not np.allclose(yy,prior,atol=2e-5,rtol=2e-5):
      raise AssertionError('Native baseline does not reproduce saved generation')
  # Isolate one direct prediction and a native reverse chain from the same full-mask q25.
  seed(SEED+start)
  inp=model.mask_latent.expand(b,nt,-1);txt=model.encode_text(caps)
  ct=model.contact_tokens(g.reshape(b,12),s[:,:,:4*nt],~valid)
  hidden=model.forward(inp,txt,~valid,contact=ct)[valid]
  noise=torch.randn(int(valid.sum()),model.DiffMLPs.in_channels).to(device)
  d=model.DiffMLPs.gen_diffusion;ts=torch.full((len(noise),),25,device=device,dtype=torch.long)
  noisy=d.q_sample(target[valid],ts,noise=noise)
  direct=model.DiffMLPs.net(noisy,ts,c=hidden)
  full=target.clone();full[valid]=direct;measure(full,'fullmask_q25_direct')
  # Start with the identical q-sample, then perform the native reverse steps.
  rev=reverse(d,model.DiffMLPs.net,hidden,noisy,25)
  full=target.clone();full[valid]=rev;measure(full,'fullmask_q25_reverse')
  print(which,panel_name,start+len(ids),'/',len(selected),flush=True)
 dump(output/'cases.json',results)
 summary={}
 for setting in sorted({r['setting'] for r in results}):
  rs=[r for r in results if r['setting']==setting]
  summary[setting]={k:ci([r.get(k) for r in rs]) for k in rs[0] if k not in ('source','setting')}
 effects={}
 pairs=[('native49_reference','native49_generated'),('q25_reference','gaussian25_reference'),
        ('q25_generated','gaussian25_generated'),('q25_reference','q25_generated'),
        ('gaussian25_reference','gaussian25_generated'),('fullmask_q25_reverse','fullmask_q25_direct')]
 for a,b in pairs:
  aa={r['source']:r for r in results if r['setting']==a};bb={r['source']:r for r in results if r['setting']==b}
  if not aa or not bb:continue
  effects[a+' minus '+b]={k:ci([aa[i][k]-bb[i][k] for i in aa.keys()&bb.keys()
   if isinstance(aa[i].get(k),(int,float)) and isinstance(bb[i].get(k),(int,float))])
   for k in next(iter(aa.values())) if k not in ('source','setting')}
 dump(output/'summary.json',dict(summary=summary,effects=effects,
  caveat='Reference visible tokens are an oracle intervention. q25 uses forward-noised reference latents; gaussian25 has mismatched initial distribution. Neither establishes exposure bias. Full-mask and native MAR have different masks.'))
 dump(output/'complete.json',dict(model=which,panel=panel_name,sources=len(selected),device=str(device)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['P0','J3'],required=True)
 p.add_argument('--panel',choices=['diagnostic','new40'],default='diagnostic')
 a=p.parse_args();run(a.model,a.panel)
