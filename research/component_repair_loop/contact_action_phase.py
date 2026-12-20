"""Test action-specific phase offsets in a normalized contact transition prior."""
from common import *
import re,argparse
RULES=[
 ('stairs',r'\b(stair\w*|step(?:s|ping)? (?:up|down)|stairs)\b'),
 ('slide',r'\b(slid\w*|shuffl\w*|skating)\b'),
 ('jump',r'\b(jump\w*|hop(?:s|ping)?|leap\w*)\b'),
 ('dance',r'\b(danc\w*|ballet|sway\w*)\b'),
 ('run',r'\b(run(?:s|ning)?|ran|jog\w*|sprint\w*)\b'),
 ('walk',r'\b(walk\w*|march\w*|stroll\w*)\b'),
 ('stand',r'\b(stand\w*|stood|stationary|idle|still)\b'),
 ('sit',r'\b(sit(?:s|ting)?|sat|seated)\b')]
NAMES=[x[0] for x in RULES]+['other']
def action(s):
 return next((i for i,(_,p) in enumerate(RULES) if re.search(p,s.lower())),len(RULES))
def data(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'))
 rows=read(HERE/'manifests/splits.json')['splits'][split][:len(z['lengths'])]
 z['action']=np.array([action(r['caption']) for r in rows])
 return z
def examples(z):
 lens=torch.tensor(z['lengths']).long();p=torch.tensor(z['paths']).long()
 ids,side,t=torch.where(((torch.arange(195)+1)[None,None,:]<lens[:,None,None]).expand(-1,2,-1))
 prev=p[ids,side,t];y=p[ids,side,t+1]
 base=torch.tensor(z['edges'])[ids,side,t,prev].float()
 phase=((t+1)*3//lens[ids]).clamp_max(2)
 act=torch.tensor(z['action'])[ids]
 return base,y,ids,side,phase,act
def centered(raw):
 v=raw-raw.mean(-1,keepdim=True)
 return v-v.mean(1,keepdim=True)
def fit():
 torch.set_num_threads(2)
 base,y,ids,side,phase,act=examples(data('train'));out={}
 for name,n in [('phase',1),('action',len(NAMES))]:
  raw=torch.zeros(n,2,3,7,requires_grad=True)
  opt=torch.optim.LBFGS([raw],max_iter=45,line_search_fn='strong_wolfe')
  def closure():
   opt.zero_grad();v=centered(raw)
   logits=base+v[act if n>1 else torch.zeros_like(act),side,phase]
   loss=torch.nn.functional.cross_entropy(logits,y)+.001*raw.square().mean()
   loss.backward();return loss
  opt.step(closure);out[name]=centered(raw.detach())
 path=STORE/'contact_action_phase.pt';torch.save(out,path)
 print('saved',sha(path),flush=True)
def expected(z,offset,actions):
 # Forward propagation gives exact one-foot marginals under the independent prior.
 result=[]
 for i,n in enumerate(z['lengths']):
  p=np.exp(z['init'][i]-z['init'][i].max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
  probs=[p.copy()];switch=[]
  for t in range(n-1):
   v=z['edges'][i,:,t].copy()+offset[actions[i],:,min(2,(t+1)*3//n),:,None].transpose(0,2,1)
   v-=v.max(-1,keepdims=True);v=np.exp(v);v/=v.sum(-1,keepdims=True)
   switch.append((p*(1-np.diagonal(v,axis1=-2,axis2=-1))).sum(-1))
   p=np.einsum('si,sij->sj',p,v);probs.append(p.copy())
  a=np.stack(probs,1);ground=1-a[:,:,0]
  result.append(np.array([*[ground[:,ix].mean() for ix in np.array_split(np.arange(n),3)],
   (ground[0]*(1-ground[1])+ground[1]*(1-ground[0])).mean(),
   np.stack(switch).mean(),ground[0].mean()-ground[1].mean()]))
 return np.stack(result)
def evaluate(split):
 torch.set_num_threads(2);z=data(split);base,y,ids,side,phase,act=examples(z)
 weights=torch.load(STORE/'contact_action_phase.pt',weights_only=True)
 scores={};offsets={'native':torch.zeros(1,2,3,7),**weights}
 for name,v in offsets.items():
  logits=base+v[act if len(v)>1 else torch.zeros_like(act),side,phase]
  ll=logits.log_softmax(-1).gather(1,y[:,None]).squeeze(1)
  sums=torch.zeros(len(z['lengths'])).scatter_add_(0,ids,ll)
  counts=torch.bincount(ids,minlength=len(sums))
  scores[name]=(sums/counts.clamp_min(1)).numpy()
 # Permuting only action labels tests whether action assignment matters.
 shuffled=np.random.default_rng(2026122042).permutation(z['action'])
 v=weights['action'];sa=torch.tensor(shuffled)[ids]
 ll=(base+v[sa,side,phase]).log_softmax(-1).gather(1,y[:,None]).squeeze(1)
 scores['shuffled_action']=(torch.zeros(len(z['lengths'])).scatter_add_(0,ids,ll)/torch.bincount(ids,minlength=len(z['lengths'])).clamp_min(1)).numpy()
 target=[]
 for p,n in zip(z['paths'],z['lengths']):
  g=p[:,:n]!=0
  target.append([*[g[:,ix].mean() for ix in np.array_split(np.arange(n),3)],
   (g[0]^g[1]).mean(),(np.diff(p[:,:n],axis=-1)!=0).mean(),g[0].mean()-g[1].mean()])
 target=np.array(target);err={}
 for name,v in offsets.items():
  off=v.numpy()
  acts=z['action'] if len(v)>1 else np.zeros(len(target),int)
  err[name]=np.abs(expected(z,off,acts)-target)
 names=['early','middle','late','alternation','switch','laterality']
 phase_error={k:v[:,:3].mean(1) for k,v in err.items()}
 out=dict(n=len(target),category_counts={k:int((z['action']==i).sum()) for i,k in enumerate(NAMES)},
  score_gain={a+'_vs_'+b:ci(scores[a]-scores[b]) for a,b in [('action','native'),('action','phase'),('action','shuffled_action')]},
  phase_error_change=ci(phase_error['action']-phase_error['native']),
  discrepancy_change={k:ci(err['action'][:,i]-err['native'][:,i]) for i,k in enumerate(names)},
  scope='Source bootstrap on posterior-derived paths. Exact expected independent-foot statistics; action labels are caption heuristics.')
 s=out['score_gain'];c=out['discrepancy_change']
 out['gate_pass']=bool(s['action_vs_native']['ci95'][0]>0 and s['action_vs_phase']['ci95'][0]>0 and
  out['phase_error_change']['ci95'][1]<0 and all(v['ci95'][1]<=.05 for v in c.values()))
 dump(STORE/f'contact_action_phase_{split}_cases.json',dict(scores={k:v.tolist() for k,v in scores.items()},
  errors={k:v.tolist() for k,v in err.items()}))
 dump(HERE/f'results/contact_action_phase_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
