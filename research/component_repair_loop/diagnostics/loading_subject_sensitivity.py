"""Describe binary loading sequence gains by independent sensor subject."""
from common import *

def main():
 rows=read(STORE/'contact_loading_constant_calibrated_confirmation_cases.json')
 subjects=sorted({r['subject'] for r in rows})
 per={s:dict(sequences=sum(r['subject']==s for r in rows),
  **{k:float(np.mean([r[k] for r in rows if r['subject']==s])) for k in ('vs_base','vs_independent','nll')})
  for s in subjects}
 loo={s:{k:float(np.mean([r[k] for r in rows if r['subject']!=s])) for k in ('vs_base','vs_independent','nll')}
  for s in subjects}
 out=dict(subjects=per,leave_one_subject_out=loo,subject_equal_vs_independent=ci([per[s]['vs_independent'] for s in subjects]),
  scope='Descriptive sensitivity on three historically exposed official test subjects. Sequence bootstrap does not establish population-level subject generalization.')
 dump(HERE/'results/loading_subject_sensitivity.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
