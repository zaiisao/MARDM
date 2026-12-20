"""Check binary readout subject-level uncertainty and exported implementation parity."""
from common import *
from repairs.contact_loading import LoadingReadout
def main():
 rows=read(STORE/'contact_loading_confirmation_cases.json')
 subjects=sorted({r['subject'] for r in rows})
 effects={k:[float(np.mean([r['repair'][k]-r['baseline'][k] for r in rows if r['subject']==s]))
  for s in subjects] for k in ('f1','brier','log_loss')}
 w=dict(np.load(STORE/'contact_loading_readout.npz'))
 model=LoadingReadout(**w)
 rng=np.random.default_rng(41);x=rng.normal(size=(100,3))*12
 from scipy.special import expit
 expected=expit(((x.clip(-20,20)-w['mean'])/w['scale'])@w['coef']+w['intercept'])
 xx=torch.tensor(x);actual=model(*xx.unbind(-1)).numpy()
 err=float(np.max(abs(expected-actual)));assert err<1e-12
 out=dict(subjects=subjects,subject_mean_effects={k:dict(zip(subjects,v)) for k,v in effects.items()},
  equal_subject_bootstrap={k:ci(v) for k,v in effects.items()},implementation_max_error=err,
  sha256=sha(STORE/'contact_loading_readout.npz'),
  scope='Only three test subjects; bootstrap across these subjects is descriptive. Test subjects were historically inspected for a different temperature model. Binary readout only.')
 dump(HERE/'results/contact_loading_subjects.json',out);print(json.dumps(out))
if __name__=='__main__':main()
