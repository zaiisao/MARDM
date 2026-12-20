"""Measure caption signal in native-prior sequence residuals before another refit."""
from common import *
from contact_action_phase import expected,NAMES
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.linalg import solve

def target(z):
 rows=[]
 for p,n in zip(z['paths'],z['lengths']):
  s=p[:,:n];g=s!=0
  rows.append([*[g[:,ix].mean() for ix in np.array_split(np.arange(n),3)],
   (g[0]^g[1]).mean(),(np.diff(s,axis=-1)!=0).mean(),g[0].mean()-g[1].mean()])
 return np.array(rows)
def load(split):
 z=dict(np.load(STORE/f'contact_{split}.npz'))
 rr=read(HERE/'manifests/splits.json')['splits'][split][:len(z['lengths'])]
 native=expected(z,np.zeros((1,2,3,7),dtype='float32'),np.zeros(len(rr),int))
 return [r['caption'] for r in rr],target(z)-native,[r['source_id'] for r in rr]
def main():
 a,y,ids=load('train');b,v,vid=load('development')
 tf=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
 x=tf.fit_transform(a);q=tf.transform(b)
 k=(x@x.T).toarray();test=(q@x.T).toarray()
 mu=y.mean(0);coef=solve(k+np.eye(len(k)),y-mu,assume_a='pos')
 pred=mu+test@coef
 perm=np.random.default_rng(2026122042).permutation(len(v))
 errors={name:np.abs(p-v) for name,p in [('mean',np.broadcast_to(mu,v.shape)),('text',pred),('shuffled',pred[perm])]}
 out=dict(n=len(v),dimensions=['early','middle','late','alternation','switch','laterality'],
  mean_absolute_error={k:ci(x.mean(1)) for k,x in errors.items()},
  paired_change={b:ci((errors['text']-errors[b]).mean(1)) for b in ('mean','shuffled')},
  per_dimension={b:[ci((errors['text']-errors[b])[:,j]) for j in range(6)] for b in ('mean','shuffled')},
  scope='Source-level native-prior residual prediction. Negative changes favor caption signal.')
 dump(STORE/'contact_text_signal_cases.json',dict(ids=vid,errors={k:v.tolist() for k,v in errors.items()}))
 dump(HERE/'results/contact_text_signal.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
