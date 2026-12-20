"""Distill constrained training targets into a frozen-head linear residual."""
from common import *
from physical_target_projected import targets,batch,decoder,measure
from temporal_plan import ordered
from event_plan import features as event_features
import argparse
def feature(p,one,mu):
 return torch.cat((p-mu,one),-1)
def chunks():
 torch.set_num_threads(2)
 z=dict(np.load(STORE/'paired_local_train.npz'));pr=dict(np.load(STORE/'contextual_native_train.npz'))
 folder=STORE/'physical_target_chunks';folder.mkdir(exist_ok=True)
 for start in range(0,len(z['indices']),16):
  dest=folder/f'{start:04d}.pt'
  if dest.exists():continue
  end=min(start+16,len(z['indices']))
  delta,rows=targets(z,pr,end,start_at=start)
  torch.save(dict(delta=delta,rows=rows),dest)
  print('targets',end,'/',len(z['indices']),flush=True)
def examples(split):
 z=dict(np.load(STORE/f'paired_local_{split}.npz'));p=torch.tensor(np.load(STORE/f'contextual_native_{split}.npz')['pred'])
 groups=np.load(STORE/f'hidden_plan_{split}.npz')['groups']
 st=torch.tensor(z['states']).reshape(-1,2,2,196)
 one=torch.stack([ordered(st[:,v],49) for v in (0,1)],1)
 mask=torch.tensor(z['mask']).bool();pp=torch.empty(len(p),512);oo=torch.empty(len(p),56)
 # Return the same source/variant/token order as the target optimizer.
 outp=[];outo=[];ids=[]
 for i in range(len(mask)):
  for v in (0,1):
   outp.append(p[groups==i,v]);outo.append(torch.cat((one[i,v],event_features(one[i,v])),-1)[mask[i]])
   ids.extend([i]*int(mask[i].sum()))
 return z,torch.cat(outp),torch.cat(outo),np.array(ids)
def fit():
 torch.set_num_threads(2);z,p,one,ids=examples('train')
 folder=STORE/'physical_target_chunks';files=sorted(folder.glob('*.pt'))
 assert len(files)==(len(z['indices'])+15)//16,'Incomplete target extraction'
 delta=torch.cat([torch.load(f,weights_only=True)['delta'] for f in files])
 assert len(delta)==len(p)
 mu=p.mean(0);x=feature(p,one,mu).double();scale=x.square().mean(0).sqrt().clamp_min(1e-6);a=x/scale
 w=torch.linalg.solve(a.T@a+torch.eye(a.shape[-1],dtype=a.dtype),a.T@delta.double())/scale[:,None]
 torch.save(dict(w=w.float(),mu=mu),STORE/'physical_target_residual.pt')
 print('fit tokens',len(p),'sha256',sha(STORE/'physical_target_residual.pt'),flush=True)
def evaluate():
 torch.set_num_threads(2);z,p,one,ids=examples('development');w=torch.load(STORE/'physical_target_residual.pt',weights_only=True)
 delta=feature(p,one,w['mu'])@w['w'];ae=decoder()
 m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float();rows=[]
 from utils.motion_process import t2m_kinematic_chain
 bones=torch.tensor(sorted({tuple(sorted((a,b))) for chain in t2m_kinematic_chain for a,b in zip(chain[:-1],chain[1:])}))
 with torch.no_grad():
  pos=0
  for i in range(len(z['indices'])):
   lens,mask,ctx,st,g=batch(z,{},np.array([i]));n=int(mask.sum())
   ctx[mask]=p[pos:pos+n];cand=ctx.clone();cand[mask]+=delta[pos:pos+n];pos+=n
   a,j,tr,sw,has,_=measure(ae,ctx,lens,st,g,m,sd)
   b,jj,tt,ww,_,_=measure(ae,cand,lens,st,g,m,sd)
   valid=torch.arange(196)[None]<lens[:,None]
   non=[1,2,3,6,9,12,13,14,15,16,17,18,19,20,21]
   def rms(v):return ((v.square().mean(tuple(range(2,v.ndim)))*valid).sum(-1)/lens).sqrt()
   bl0=(j[:,:,bones[:,0]]-j[:,:,bones[:,1]]).norm(dim=-1)
   bl1=(jj[:,:,bones[:,0]]-jj[:,:,bones[:,1]]).norm(dim=-1)
   bone=((bl1-bl0).abs()*valid[...,None]).amax((1,2))
   for v in range(2):
    if has[v]:rows.append(dict(source=i,ratio=float(b[v].sqrt()/a[v].sqrt().clamp_min(1e-9)),
     root_margin=float(tt[v]-.9*tr[v]),swing_margin=float(ww[v]-.9*sw[v]),
     bone_max=float(bone[v]),root_rmse=float(rms(jj[:,:,0:1]-j[:,:,0:1])[v]),noncontact_rmse=float(rms(jj[:,:,non]-j[:,:,non])[v])))
 by={i:[r for r in rows if r['source']==i] for i in sorted({r['source'] for r in rows})}
 def agg(k,fn=lambda x:x):return ci([np.mean([fn(r[k]) for r in rr]) for rr in by.values()])
 out=dict(speed_reduction=agg('ratio',lambda x:1-x),root_margin=agg('root_margin'),swing_margin=agg('swing_margin'),
  root_rmse=agg('root_rmse'),noncontact_rmse=agg('noncontact_rmse'),bone_max=agg('bone_max'),
  scope='Held-out development teacher t49 native predictions, fixed plan and geometry. No native generation claim.')
 out['gate_pass']=bool(out['speed_reduction']['mean']>=.1 and out['speed_reduction']['ci95'][0]>0 and
  out['root_margin']['mean']>=0 and out['swing_margin']['mean']>=0 and out['root_rmse']['mean']<=.005 and out['noncontact_rmse']['mean']<=.005)
 dump(STORE/'physical_target_dev_cases.json',rows);dump(HERE/'results/physical_target_distill.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['targets','fit','evaluate']);a=p.parse_args()
 {'targets':chunks,'fit':fit,'evaluate':evaluate}[a.stage]()
