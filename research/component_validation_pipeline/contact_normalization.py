"""Normalize composite contact evidence by scalar observations and transitions."""
from common import *
from cv_stats import ci

def main():
 rows=json.loads((STORE/'contact_evidence_cases.json').read_text())
 lengths=np.load(STORE/'plans_64.npz')['lengths'];out=[]
 for r in rows:
  n=int(lengths[r['source']]);count=2*n+2*(n-1)
  out.append(dict(source=r['source'],category=r['category'],variant=r['variant'],
   scalar_observations_per_foot=count,logz_per_scalar_observation=r['logz']*n/count,
   frame_logp_per_scalar=r['frame_expected']/2,
   velocity_logp_per_scalar=r['velocity_expected']/2,
   prior_logp_per_transition=r['transition_expected']))
 summary={v:{k:ci([r[k] for r in out if r['variant']==v])
  for k in ('logz_per_scalar_observation','frame_logp_per_scalar','velocity_logp_per_scalar',
            'prior_logp_per_transition','scalar_observations_per_foot')}
  for v in sorted({r['variant'] for r in out})}
 dump(STORE/'contact_normalization_cases.json',out)
 dump(HERE/'results'/'contact_normalization.json',dict(summary=summary,
  scope='Each foot has two frame scalars and two horizontal velocity scalars per transition. The composite log partition is divided by their count. Prior transitions are not physical observations. Expectations are under the inferred chain.'))
 dump(STORE/'contact_normalization_complete.json',dict(status='complete'))
if __name__=='__main__':main()
