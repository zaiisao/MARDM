"""Fit a normalized bilateral state interaction to frozen posterior paths."""
from common import *
from cv_stats import sample_chain
from diagnostics.components import text_encoder,encode
import argparse

def extract(split):
 f=STORE/f'contact_{split}.npz'
 if f.exists():return
 d=device();post=baseline.models(d,generator=False);clip=text_encoder(d)
 rows=read(HERE/'manifests/splits.json')['splits'][split]
 if split=='train':rows=rows[:512]
 rng=torch.Generator().manual_seed(2026122003)
 arrays={k:[] for k in ('lp','target','paths','lengths','init','edges','times')}
 with torch.inference_mode():
  for start in range(0,len(rows),4):
   rr=rows[start:start+4];x,l,m,s=baseline.tensors(rr,d);_,a,t,side=baseline.feet(x,l,m,s)
   txt=encode(clip,[r['caption'] for r in rr],d).repeat_interleave(2,0)
   fl=l.repeat_interleave(2);g,_=post.geometry_encoder(a,t,fl,side)
   frame,vel=post.compatibility(a,t,g,fl);ini,edge=post.contact_prior(txt,g,side,a.shape[1])
   paths=sample_chain(ini.cpu(),frame.cpu(),(edge+vel).cpu(),fl.cpu(),1,rng)[0].reshape(len(rr),2,-1)
   ie=ini.cpu().reshape(len(rr),2,7);ee=edge.cpu().reshape(len(rr),2,195,7,7)
   for i,n in enumerate(l.cpu().tolist()):
    times=torch.randint(1,n,(32,),generator=rng)
    prev=paths[i,:,times-1];cur=paths[i,:,times]
    # Advanced indexing puts the sampled time dimension first.
    if prev.shape[0]!=2:prev=prev.T;cur=cur.T
    lp=torch.stack([ee[i,sideid,times-1,prev[sideid]] for sideid in range(2)],1)
    arrays['lp'].append(lp.numpy());arrays['target'].append(cur.T.numpy())
    arrays['paths'].append(paths[i].numpy());arrays['lengths'].append(n)
    arrays['init'].append(ie[i].numpy());arrays['edges'].append(ee[i].numpy());arrays['times'].append(times.numpy())
   if start%128==0:print(split,start,'/',len(rows),flush=True)
 np.savez_compressed(f,**{k:np.asarray(v) for k,v in arrays.items()})
def potentials(raw):
 u=raw[:14].reshape(2,7);u=u-u.mean(-1,keepdim=True)
 b=raw[14:].reshape(7,7)
 b=b-b.mean(0,keepdim=True)-b.mean(1,keepdim=True)+b.mean()
 return u,b
def fit():
 f=STORE/'contact_train.npz'
 with np.load(f) as z:
  lp=torch.tensor(z['lp']).reshape(-1,2,7);y=torch.tensor(z['target']).reshape(-1,2).long()
 base=lp[:,0,:,None]+lp[:,1,None,:];target=y[:,0]*7+y[:,1]
 result={}
 for mode in ('independent','coupled'):
  raw=torch.zeros(63 if mode=='coupled' else 14,requires_grad=True)
  opt=torch.optim.LBFGS([raw],lr=1,max_iter=60,line_search_fn='strong_wolfe')
  def closure():
   opt.zero_grad();u,b=potentials(raw if mode=='coupled' else torch.cat((raw,raw.new_zeros(49))))
   logits=base+u[0,:,None]+u[1,None,:]+b
   loss=torch.nn.functional.cross_entropy(logits.reshape(-1,49),target)+.001*raw.square().mean()
   loss.backward();return loss
  opt.step(closure)
  u,b=potentials(raw.detach() if mode=='coupled' else torch.cat((raw.detach(),raw.new_zeros(49))))
  result[mode]=(u,b)
 torch.save(result,STORE/'contact_pair_potential.pt')
 dump(STORE/'contact_fit.json',dict(method='normalized joint next-state potential with matched independent-bias control',
   samples=len(target),ridge=.001,sha256=sha(STORE/'contact_pair_potential.pt')))
def stats(path,n):
 s=path[:,:n];g=s!=0
 return dict(alternation=float((g[0]^g[1]).mean()),both_ground=float((g[0]&g[1]).mean()),
  left=float(g[0].mean()),right=float(g[1].mean()),switches=float((np.diff(s,axis=-1)!=0).mean()))
def evaluate(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'));w=torch.load(STORE/'contact_pair_potential.pt',weights_only=True)
 lp=torch.tensor(z['lp']);y=torch.tensor(z['target']).long()
 target=y[...,0]*7+y[...,1];base=lp[:,:,0,:,None]+lp[:,:,1,None,:]
 scores={};generated={}
 rng=np.random.default_rng(2026122004)
 # Common uniforms across all variants, with full sequential generation.
 uniforms=rng.random((len(z['lengths']),8,196))
 for mode,(u,b) in dict(baseline=(torch.zeros(2,7),torch.zeros(7,7)),**w).items():
  logits=base+u[0,:,None]+u[1,None,:]+b
  ll=logits.reshape(*target.shape,49).log_softmax(-1).gather(-1,target[...,None]).squeeze(-1).mean(-1)
  scores[mode]=ll.numpy()
  arr=[]
  for i,n in enumerate(z['lengths']):
   init=z['init'][i];edges=z['edges'][i];cur=np.zeros((8,2),dtype=int);paths=np.zeros((8,2,n),dtype=int)
   for t in range(n):
    if t==0:logits=init[0,:,None]+init[1,None,:];p=np.exp(logits-logits.max());p=np.broadcast_to(p,(8,7,7)).copy()
    else:
     logits=edges[0,t-1,cur[:,0],:,None]+edges[1,t-1,cur[:,1],None,:]+u.numpy()[0,:,None]+u.numpy()[1,None,:]+b.numpy()
     p=np.exp(logits-logits.max(axis=(1,2),keepdims=True))
    p=p.reshape(8,49);p/=p.sum(-1,keepdims=True)
    choice=(uniforms[i,:,t,None]>p.cumsum(-1)).sum(-1).clip(0,48)
    cur[:,0]=choice//7;cur[:,1]=choice%7;paths[:,:,t]=cur
   ss=[stats(path,n) for path in paths]
   arr.append({k:float(np.mean([v[k] for v in ss])) for k in ss[0]})
  generated[mode]=arr
 target_stats=[stats(p,n) for p,n in zip(z['paths'],z['lengths'])]
 result=dict(split=split,n=len(target_stats),scores={k:ci(v) for k,v in scores.items()},
  paired={a+'_minus_'+b:ci(scores[a]-scores[b]) for a,b in [('coupled','baseline'),('coupled','independent')]},
  discrepancy={mode:{k:ci([abs(r[k]-t[k]) for r,t in zip(arr,target_stats)]) for k in target_stats[0]} for mode,arr in generated.items()},
  target={k:ci([r[k] for r in target_stats]) for k in target_stats[0]},
  paired_discrepancy={a+'_minus_'+b:{k:ci([abs(x[k]-t[k])-abs(y[k]-t[k]) for x,y,t in zip(generated[a],generated[b],target_stats)])
    for k in target_stats[0]} for a,b in [('coupled','baseline'),('coupled','independent')]},
  scope='Posterior-mean geometry and one FFBS path per source; scores per transition. Model-derived paths are not independent labels.')
 dump(STORE/f'contact_{split}_cases.json',dict(scores={k:v.tolist() for k,v in scores.items()},generated=generated,target=target_stats))
 dump(HERE/f'results/contact_{split}.json',result);print(json.dumps(result['paired']),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','fit','evaluate']);p.add_argument('--split',default='train');a=p.parse_args()
 if a.stage=='extract':extract(a.split)
 elif a.stage=='fit':fit()
 else:evaluate(a.split)
if __name__=='__main__':main()
