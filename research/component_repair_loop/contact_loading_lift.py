"""Lift a calibrated binary loading chain through the frozen fine-state conditional."""
from common import *
from contact_loading_markov import pair_tables
from contact_loading_readout import features
from scipy.special import expit
import argparse

def binary_chain(p,weight):
 tab=pair_tables(p[:,:-1],p[:,1:],torch.full_like(p[:,:-1],weight))
 marginal=torch.stack((1-p[:,:-1],p[:,:-1]),-1)
 return torch.stack((1-p[:,0],p[:,0]),-1),tab/marginal[...,None]

def draw_binary(init,trans,gen):
 n,t=trans.shape[:2];cur=torch.multinomial(init,1,generator=gen).squeeze(-1);path=[cur]
 ix=torch.arange(n)
 for j in range(t):
  cur=torch.multinomial(trans[ix,j,cur],1,generator=gen).squeeze(-1);path.append(cur)
 return torch.stack(path,1)

def draw_fine(init,frame,edge,binary,gen):
 n,t,k=frame.shape
 if binary is not None:
  allowed=(torch.arange(k)[None,None,:]>0)==binary[...,None].bool()
  frame=frame.masked_fill(~allowed,-1e6)
 a=init+frame[:,0];alpha=[a]
 for j in range(1,t):
  a=torch.logsumexp(a[:,:,None]+edge[:,j-1],1)+frame[:,j];alpha.append(a)
 alpha=torch.stack(alpha,1);cur=torch.multinomial(alpha[:,-1].softmax(-1),1,generator=gen).squeeze(-1)
 path=[cur];ix=torch.arange(n)
 for j in range(t-2,-1,-1):
  logits=alpha[:,j]+edge[ix,j,:,cur]
  cur=torch.multinomial(logits.softmax(-1),1,generator=gen).squeeze(-1);path.append(cur)
 return torch.stack(path[::-1],1)

def physical_scores(path,frame,velocity):
 n,t=path.shape;ix=torch.arange(n)[:,None];ti=torch.arange(t)[None,:]
 fi=frame[ix,ti,path].mean(-1)
 vi=velocity[ix,ti[:,:-1],path[:,:-1],path[:,1:]].mean(-1)
 return fi,vi

def main(split):
 torch.set_num_threads(2);z=dict(np.load(STORE/f'sensor_{split}.npz'))
 w=read(HERE/'repairs/contact_loading_v1.json');f=features(z)
 p=torch.tensor(expit(((f-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+w['intercept'])
  .clip(1e-5,1-1e-5),dtype=torch.double).reshape(-1,40)
 a,b,c,v=[torch.tensor(z[k],dtype=torch.double).flatten(0,1) for k in ('init','frame','prior','velocity')]
 weight=read(STORE/'contact_loading_constant_weight.json')['weight']
 bi,bt=binary_chain(p,weight);gen=torch.Generator().manual_seed(2026123600)
 out=[]
 for start in range(0,len(a),30):
  sl=slice(start,start+30);aa,bb,cc,vv=a[sl],b[sl],c[sl],v[sl]
  rows=[]
  for _ in range(4):
   binary=draw_binary(bi[sl],bt[sl],gen)
   original=draw_fine(aa,bb,cc+vv,None,gen)
   lifted=draw_fine(aa,bb,cc+vv,binary,gen)
   assert torch.equal(lifted>0,binary.bool())
   f0,v0=physical_scores(original,bb,vv);f1,v1=physical_scores(lifted,bb,vv)
   rows.append(torch.stack((f1-f0,v1-v0,(lifted[:,1:]!=lifted[:,:-1]).double().mean(-1)-
      (original[:,1:]!=original[:,:-1]).double().mean(-1),
      (lifted==2).double().mean(-1)+(lifted==4).double().mean(-1)+(lifted==6).double().mean(-1)),1))
  out.extend(torch.stack(rows).mean(0).tolist())
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).extend((2*i,2*i+1))
 arr=np.asarray(out);rows=[dict(subject=s,sequence=q,values=arr[ix].mean(0).tolist()) for (s,q),ix in groups.items()]
 names=('frame_score_change','velocity_score_change','switch_rate_change','sliding_state_fraction')
 stats={k:ci([r['values'][j] for r in rows]) for j,k in enumerate(names)}
 result=dict(split=split,sequences=len(rows),stats=stats,
  gate_pass=bool(stats['frame_score_change']['ci95'][0]>=-1 and stats['velocity_score_change']['ci95'][0]>=-1),
  scope='Exact conditional lift of calibrated binary loading paths through frozen fine-state chain. Four paired draws. Physical log-score changes are model-relative, not independent seven-state accuracy.')
 dump(STORE/f'contact_loading_lift_{split}_cases.json',rows)
 dump(HERE/f'results/contact_loading_lift_{split}.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split',choices=['development','confirmation']);main(p.parse_args().split)
