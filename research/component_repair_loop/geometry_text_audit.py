"""Separate text information from broadening of the learned geometry prior."""
from common import *
from models.foot_contact.geometry_distributions import full_covariance_kl

def main():
 torch.set_num_threads(2)
 train=dict(np.load(STORE/'geometry_train.npz'))
 dev=dict(np.load(STORE/'geometry_development.npz'))
 post=baseline.models(torch.device('cpu'),generator=False)
 enc=post.geometry_encoder
 def get(z,k):return torch.tensor(z[k]).float()
 ts=torch.tensor(train['side']).long();side=torch.tensor(dev['side']).long()
 tm,tc=get(train,'pm'),get(train,'pc')
 pooled=[]
 for s in range(2):
  a=tm[ts==s];c=tc[ts==s];m=a.mean(0)
  cov=(c@c.transpose(-1,-2)).mean(0)+(a-m).T@(a-m)/len(a)
  pooled.append((m,torch.linalg.cholesky(cov)))
 qm,qc,pm,pc=[get(dev,k) for k in ('qm','qc','pm','pc')]
 am=enc.anatomical_mean[side];ac=enc.anatomical_chol[side]
 gm=torch.stack([v[0] for v in pooled])[side];gc=torch.stack([v[1] for v in pooled])[side]
 text=get(dev,'text').reshape(-1,2,512).roll(1,0).reshape(-1,512)
 sm,sc=post.geometry_population(text,side)
 models={'anatomy':(am,ac),'text':(pm,pc),'shuffled':(sm,sc),'pooled':(gm,gc)}
 def source(v):return v.reshape(-1,2).mean(1).detach().numpy()
 qscore={k:-full_covariance_kl(qm,qc,m,c) for k,(m,c) in models.items()}
 ascore={k:-full_covariance_kl(am,ac,m,c) for k,(m,c) in models.items()}
 out=dict(n=len(side)//2,posterior_score={k:ci(source(v)) for k,v in qscore.items()},
  anatomy_score={k:ci(source(v)) for k,v in ascore.items()},
  text_advantage_posterior={k:ci(source(qscore['text']-qscore[k])) for k in ('anatomy','shuffled','pooled')},
  text_advantage_anatomy={k:ci(source(ascore['text']-ascore[k])) for k in ('anatomy','shuffled','pooled')},
  scope='Scores are negative KL to each conditional distribution, in nats per foot. Anatomy is the SMPL population reference. Posterior agreement is model-relative. Pooled prior moments use training captions only; shuffled text preserves side.')
 dump(HERE/'results/geometry_text_audit.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
