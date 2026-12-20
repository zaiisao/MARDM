"""A normalized sequence-level gait phase latent for locomotion contact paths."""
from common import *
from contact_context_residual import stats
import re, argparse
PHASE=torch.arange(4)*torch.pi/2
def locomotion(c):
 return bool(re.search(r'\b(walk\w*|run\w*|jog\w*|strid\w*|march\w*)\b',c.lower()))
def arrays(z,rows):
 n=len(z['lengths']);keep=np.array([locomotion(rows[i]['caption']) for i in range(n)])
 p=torch.tensor(z['paths'])[keep];l=torch.tensor(z['lengths'])[keep];e=torch.tensor(z['edges'])[keep]
 return p,l,e,np.where(keep)[0]
def modulation(n,frequency,amplitude):
 t=torch.arange(1,196).float()/20
 wave=amplitude*torch.cos(2*torch.pi*frequency*t[None,:]+PHASE[:,None])
 return wave[:,None,:,None]*torch.tensor([1.,-1.])[None,:,None,None]*(torch.arange(7)>0)[None,None,None,:]
def unpack(p,l,e):
 b=len(p);t=torch.arange(195)[None,None,:].expand(b,2,-1);s=torch.arange(2)[None,:,None].expand_as(t);i=torch.arange(b)[:,None,None].expand_as(t)
 base=e[i,s,t,p[:,:,:-1]]
 return base,p[:,:,1:],(t+1<l[:,None,None])
def path_scores(p,l,e,amp,freq):
 base,y,valid=unpack(p,l,e)
 logits=base[:,None]+modulation(len(p),freq,amp)[None]
 lp=logits.log_softmax(-1).gather(-1,y[:,None,:,:,None].expand(-1,4,-1,-1,1)).squeeze(-1)
 return torch.logsumexp((lp*valid[:,None]).sum((-1,-2)),dim=1)-torch.log(torch.tensor(4.))
def fit_data(p,l,e):
 raw=torch.tensor([.25,0.],requires_grad=True)
 opt=torch.optim.LBFGS([raw],max_iter=50,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad();amp=raw[0];freq=.5+2.5*raw[1].sigmoid()
  loss=-path_scores(p,l,e,amp,freq).mean()/l.float().mean()+.001*amp.square()
  loss.backward();return loss
 opt.step(closure)
 return float(raw[0].detach()),float((.5+2.5*raw[1].sigmoid()).detach())
@torch.no_grad()
def sample(p,l,e,amp,freq):
 b=len(l);rng=np.random.default_rng(20261226);u=torch.tensor(rng.random((b,8,2,196))).float()
 phase=torch.arange(8)[None,:].expand(b,-1)%4
 mod=modulation(b,freq,amp)[phase] # [B,draw,side,time,state]
 init=torch.ones(b,8,2,dtype=torch.long) # replaced by caller's initial distribution
 return mod,u
def draw(z,ids,amp,freq):
 l=torch.tensor(z['lengths'][ids]);e=torch.tensor(z['edges'][ids]);ini=torch.tensor(z['init'][ids]);b=len(l)
 mod,u=sample(None,l,e,amp,freq)
 def pick(lp,v):return (v[...,None]>lp.exp().cumsum(-1)).sum(-1).clamp_max(6)
 cur=pick(ini[:,None].expand(-1,8,-1,-1),u[:,:,:,0]);out=[cur]
 bi=torch.arange(b)[:,None,None];s=torch.arange(2)[None,None,:]
 for t in range(195):
  lp=(e[bi,s,t,cur]+mod[:,:,:,t]).log_softmax(-1)
  cur=pick(lp,u[:,:,:,t+1]);out.append(cur)
 return torch.stack(out,-1).numpy()
def run():
 torch.set_num_threads(2);tr=dict(np.load(STORE/'contact_train.npz'));dev=dict(np.load(STORE/'contact_development.npz'))
 splits=read(HERE/'manifests/splits.json')['splits']
 p,l,e,ids=arrays(tr,splits['train']);amp,freq=fit_data(p,l,e)
 p,l,e,di=arrays(dev,splits['development'])
 gain=(path_scores(p,l,e,amp,freq)-path_scores(p,l,e,0.,freq))/(2*(l-1))
 a=draw(dev,di,0.,freq);b=draw(dev,di,amp,freq)
 target=np.stack([stats(dev['paths'][i],int(dev['lengths'][i])) for i in di])
 def measure(v):return np.stack([np.mean([stats(x,int(n)) for x in xx],0) for xx,n in zip(v,l)])
 delta=np.abs(measure(b)-target)-np.abs(measure(a)-target)
 names=['alternation','both_ground','left','right','switches','early_ground','middle_ground','late_ground']
 out=dict(train_sources=len(ids),development_sources=len(di),amplitude=amp,frequency_hz=freq,score_gain=ci(gain.numpy()),
  discrepancy_change={k:ci(delta[:,i]) for i,k in enumerate(names)},
  scope='Locomotion captions only. Uniform four-phase latent shared across feet and time, opposite phase by side. Conditional Markov paths are normalized. Model-derived paths.')
 out['gate_pass']=bool(out['score_gain']['ci95'][0]>0 and out['discrepancy_change']['alternation']['ci95'][1]<0 and all(v['ci95'][1]<=.05 for v in out['discrepancy_change'].values()))
 dump(STORE/'contact_gait_phase_fit.json',dict(amplitude=amp,frequency_hz=freq,train_indices=ids.tolist()))
 dump(STORE/'contact_gait_phase_cases.json',dict(indices=di.tolist(),score_gain=gain.tolist(),discrepancy_change=delta.tolist()))
 dump(HERE/'results/contact_gait_phase_development.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':run()
