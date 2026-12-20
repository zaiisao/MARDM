"""Distill physical targets with neighboring predicted latents available."""
from common import *
from physical_target_distill import examples,feature
from physical_target_projected import batch,decoder,measure
from temporal_plan import ordered
from event_plan import features as event_features
import argparse

def design(seq,one,valid,mu,basis):
 # Neighbor and prefix summaries expose velocity and integrated-root context.
 n=seq.shape[1];index=torch.arange(n)
 low=((seq-mu)@basis)*valid[...,None]
 prefix=low.cumsum(1)/valid.float().cumsum(1).clamp_min(1)[...,None]
 neighbors=[low[:,(index+o).clamp(0,n-1)] for o in (-2,-1,1,2)]
 return torch.cat((seq-mu,one,event_features(one),*neighbors,prefix),-1)
def data(split,mu=None,basis=None):
 z,p,_,ids=examples(split);n=len(z['indices'])
 st=torch.tensor(z['states']).reshape(-1,2,2,196)
 one=torch.stack([ordered(st[:,v],49) for v in (0,1)],1).reshape(2*n,49,56)
 mask=torch.tensor(z['mask']).bool().repeat_interleave(2,0)
 valid=torch.arange(49)[None]<torch.tensor(z['lengths']).repeat_interleave(2)[:,None]//4
 seq=torch.tensor(z['context']).repeat_interleave(2,0)
 seq[mask]=p
 if mu is None:return z,p,seq,one,valid,mask
 return z,design(seq,one,valid,mu,basis)[mask],seq,mask

def fit():
 torch.set_num_threads(2);torch.manual_seed(20261230)
 z,p,seq,one,valid,mask=data('train');mu=p.mean(0)
 _,_,v=torch.pca_lowrank(p-mu,q=32,center=False,niter=3);basis=v[:,:32]
 x=design(seq,one,valid,mu,basis)[mask].double()
 folder=STORE/'physical_target_chunks';files=sorted(folder.glob('*.pt'))
 assert len(files)==(len(z['indices'])+15)//16
 delta=torch.cat([torch.load(f,weights_only=True)['delta'] for f in files]).double()
 assert len(delta)==len(x)
 scale=x.square().mean(0).sqrt().clamp_min(1e-6);a=x/scale
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@delta)/scale[:,None]
 torch.save(dict(w=w.float(),mu=mu,basis=basis),STORE/'physical_target_temporal.pt')
 print('fit',len(x),sha(STORE/'physical_target_temporal.pt'),flush=True)

def evaluate():
 torch.set_num_threads(2)
 w=torch.load(STORE/'physical_target_temporal.pt',weights_only=True)
 z,x,seq,mask=data('development',w['mu'],w['basis']);delta=x@w['w']
 ae=decoder();m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float()
 non=[1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]
 from utils.motion_process import t2m_kinematic_chain
 bones=torch.tensor(sorted({tuple(sorted((a,b))) for ch in t2m_kinematic_chain for a,b in zip(ch[:-1],ch[1:])}))
 rows=[];pos=0
 with torch.no_grad():
  for i in range(len(z['indices'])):
   lens,mm,_,st,g=batch(z,{},np.array([i]));count=int(mm.sum())
   base=seq[2*i:2*i+2];cand=base.clone();cand[mm]+=delta[pos:pos+count];pos+=count
   a,j,tr,sw,has,_=measure(ae,base,lens,st,g,m,sd)
   b,jj,tt,ww,_,_=measure(ae,cand,lens,st,g,m,sd)
   valid=torch.arange(196)[None]<lens[:,None]
   def rms(v):return ((v.square().mean(tuple(range(2,v.ndim)))*valid).sum(-1)/lens).sqrt()
   bone0=(j[:,:,bones[:,0]]-j[:,:,bones[:,1]]).norm(dim=-1)
   bone1=(jj[:,:,bones[:,0]]-jj[:,:,bones[:,1]]).norm(dim=-1)
   bone=((bone1-bone0).abs()*valid[...,None]).amax((1,2))
   for v in range(2):
    if has[v]:rows.append(dict(source=i,ratio=float(b[v].sqrt()/a[v].sqrt().clamp_min(1e-9)),
     root_margin=float(tt[v]-.9*tr[v]),swing_margin=float(ww[v]-.9*sw[v]),bone_max=float(bone[v]),
     root_rmse=float(rms(jj[:,:,0:1]-j[:,:,0:1])[v]),noncontact_rmse=float(rms(jj[:,:,non]-j[:,:,non])[v])))
 by={i:[r for r in rows if r['source']==i] for i in sorted({r['source'] for r in rows})}
 def agg(k,fn=lambda x:x):return ci([np.mean([fn(r[k]) for r in rr]) for rr in by.values()])
 out=dict(speed_reduction=agg('ratio',lambda x:1-x),root_margin=agg('root_margin'),swing_margin=agg('swing_margin'),
  root_rmse=agg('root_rmse'),noncontact_rmse=agg('noncontact_rmse'),bone_max=agg('bone_max'),
  scope='Held-out t49 native shared-input predictions. Temporal access to xstart neighbors and prefix summaries; no native generation claim.')
 out['gate_pass']=bool(out['speed_reduction']['mean']>=.1 and out['speed_reduction']['ci95'][0]>0 and
  out['root_margin']['mean']>=0 and out['swing_margin']['mean']>=0 and out['root_rmse']['mean']<=.005 and out['noncontact_rmse']['mean']<=.005)
 dump(STORE/'physical_target_temporal_dev_cases.json',rows);dump(HERE/'results/physical_target_temporal.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);a=p.parse_args()
 fit() if a.stage=='fit' else evaluate()
