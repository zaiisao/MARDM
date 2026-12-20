"""A normalized binary loading chain, fitted only to independent sensor labels."""
from common import *
from contact_loading_readout import features
from scipy.special import expit
from sensor_calibration import scores
import argparse
def emission(z):
 x=features(z);w=read(HERE/'repairs/contact_loading_v1.json')
 v=((x-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+w['intercept']
 return torch.tensor(v,dtype=torch.float64)
def potentials(logit,w):
 # Unary probabilities are represented by logits [0, logit].
 em=torch.stack((torch.zeros_like(logit),logit),-1)
 # Centered interaction preserves a normalized binary sequence model.
 edge=torch.stack((w[0],-w[0],-w[0],w[0])).reshape(2,2)
 return em,edge
def partition(em,edge):
 a=em[:,0]
 for t in range(1,em.shape[1]):a=torch.logsumexp(a[:,:,None]+edge[None],dim=1)+em[:,t]
 return torch.logsumexp(a,-1)
def marginals(em,edge):
 a=em[:,0];fw=[a]
 for t in range(1,em.shape[1]):
  a=torch.logsumexp(a[:,:,None]+edge[None],dim=1)+em[:,t];fw.append(a)
 b=torch.zeros_like(a);bw=[b]
 for t in range(em.shape[1]-2,-1,-1):
  b=torch.logsumexp(edge[None]+em[:,t+1,None,:]+b[:,None,:],dim=-1);bw.append(b)
 return (torch.stack(fw,1)+torch.stack(bw[::-1],1)).softmax(-1)[...,1]
def fit():
 torch.set_num_threads(2);z=dict(np.load(STORE/'sensor_train.npz'))
 v=emission(z).reshape(-1,40);y=torch.tensor(z['truth']).reshape(-1,40).long()
 w=torch.zeros(1,dtype=torch.float64,requires_grad=True)
 opt=torch.optim.LBFGS([w],max_iter=40,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad();em,e=potentials(v,w)
  obs=em.gather(-1,y[...,None]).squeeze(-1).sum(-1)+e[y[:,:-1],y[:,1:]].sum(-1)
  loss=(partition(em,e)-obs).mean()/40+.001*w.square().mean();loss.backward();return loss
 opt.step(closure);np.save(STORE/'contact_loading_chain.npy',w.detach().numpy())
def evaluate(split):
 torch.set_num_threads(2);z=dict(np.load(STORE/f'sensor_{split}.npz'));v=emission(z).reshape(-1,40)
 w=torch.tensor(np.load(STORE/'contact_loading_chain.npy'));em,e=potentials(v,w)
 pred=marginals(em,e).reshape(z['truth'].shape).numpy().clip(1e-6,1-1e-6)
 base=expit(v.numpy()).reshape(z['truth'].shape).clip(1e-6,1-1e-6)
 manifest=read(STORE/f'sensor_{split}_manifest.json');groups={}
 for i,r in enumerate(manifest):groups.setdefault((r['subject'],r['sequence']),[]).append(i)
 rows=[]
 for (sub,seq),ix in groups.items():
  a=[scores(base[i],z['truth'][i]) for i in ix];b=[scores(pred[i],z['truth'][i]) for i in ix]
  rows.append(dict(subject=sub,sequence=seq,**{k:float(np.mean([bb[k]-aa[k] for aa,bb in zip(a,b)])) for k in a[0]}))
 delta={k:ci([r[k] for r in rows]) for k in ('f1','brier','log_loss')}
 out=dict(split=split,paired_vs_binary_readout=delta,transition_weight=float(w[0]),
  gate_pass=bool(delta['f1']['ci95'][0]>=-.02 and delta['brier']['ci95'][1]<0 and delta['log_loss']['ci95'][1]<0),
  scope='Binary loading sequence model only, not seven-state contact. Readout features already include temporal evidence; compare to frozen independent readout.')
 dump(STORE/f'contact_loading_chain_{split}_cases.json',rows);dump(HERE/f'results/contact_loading_chain_{split}.json',out);print(json.dumps(out))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
