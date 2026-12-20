"""Fit a conditional mixing weight for the frozen contact-style components."""
from common import *
from contact_style import unpack,scores
from contact_action_phase import expected
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle,argparse

def features(z,caps,tf=None):
 native=expected(z,np.zeros((1,2,3,7),dtype='float32'),np.zeros(len(caps),int))
 native=np.column_stack((native,np.asarray(z['lengths'])/196))
 if tf is None:tf=TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True).fit(caps)
 return native,tf.transform(caps).toarray(),tf
def load(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'))
 caps=[r['caption'] for r in read(HERE/'manifests/splits.json')['splits'][split][:len(z['lengths'])]]
 return z,caps
def likelihood(z):
 w=torch.load(STORE/'contact_style.pt',weights_only=True)['mixture']
 off,mix=w
 return scores(unpack(z),off).numpy(),float(mix[1]-mix[0])
def solve(x,lp,prior):
 x=np.column_stack((np.ones(len(x)),x))
 def loss(w):
  z=prior+x@w
  ll=np.logaddexp(lp[:,0]-np.logaddexp(0,z),lp[:,1]-np.logaddexp(0,-z))
  r=expit(z+lp[:,1]-lp[:,0])
  penalty=.5*np.dot(w[1:],w[1:])
  grad=x.T@(expit(z)-r);grad[1:]+=w[1:]
  return -ll.sum()+penalty,grad
 opt=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100})
 if not opt.success:raise RuntimeError(opt.message)
 return opt.x
def predict(x,lp,prior,w):
 z=prior+np.column_stack((np.ones(len(x)),x))@w
 return np.logaddexp(lp[:,0]-np.logaddexp(0,z),lp[:,1]-np.logaddexp(0,-z))
def fit():
 torch.set_num_threads(2);z,caps=load('train');lp,prior=likelihood(z)
 n,t,tf=features(z,caps);mu=n.mean(0);sd=n.std(0).clip(.01);n=(n-mu)/sd
 w=dict(mu=mu,sd=sd,tf=tf,prior=prior,stats=solve(n,lp,prior),text=solve(np.column_stack((n,t)),lp,prior))
 path=STORE/'contact_style_gate.pkl'
 with path.open('wb') as f:pickle.dump(w,f)
 dump(HERE/'results/contact_style_gate_fit.json',dict(sha256=sha(path),features=t.shape[1],scope='Training sources only'))
def evaluate(split):
 torch.set_num_threads(2)
 with (STORE/'contact_style_gate.pkl').open('rb') as f:w=pickle.load(f)
 z,caps=load(split);lp,prior=likelihood(z)
 n,t,_=features(z,caps,w['tf']);n=(n-w['mu'])/w['sd']
 weights=torch.load(STORE/'contact_style.pt',weights_only=True)['mixture'][1].numpy()
 global_score=logsumexp(lp+weights,axis=1)
 pred={'global':global_score,'stats':predict(n,lp,prior,w['stats']),
  'text':predict(np.column_stack((n,t)),lp,prior,w['text']),
  'shuffled_text':predict(np.column_stack((n,np.roll(t,1,axis=0))),lp,prior,w['text'])}
 denom=2*(z['lengths']-1)
 gain={b:ci((pred['text']-pred[b])/denom) for b in ('global','stats','shuffled_text')}
 out=dict(n=len(caps),score_gain=gain,scope='Source-level conditional path score. Shuffling changes only the extra text gate, preserving native logits.')
 out['gate_pass']=all(gain[b]['ci95'][0]>0 for b in ('global','stats','shuffled_text'))
 dump(HERE/f'results/contact_style_gate_{split}.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);p.add_argument('--split',default='development');a=p.parse_args()
 fit() if a.stage=='fit' else evaluate(a.split)
