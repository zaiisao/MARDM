"""Summarize fixed-plan residual distributions from native candidate evaluation."""
from common import *
from physical import NAMES
from physical_calibration import summarize
import argparse
def main(split,candidate):
 tag='' if candidate=='legacy' else candidate+'_'
 data={}
 for label in ('baseline','repair'):
  path=STORE/f'physical_native_{tag}{split}_{label}_observations.npz'
  data[label]=np.load(path)['observations'].astype('float64')
 out={};group={}
 for label,x in data.items():
  out[label]={};group[label]={}
  for i,name in enumerate(NAMES):
   a=x[x[:,1]==i]
   if len(a):out[label][name],group[label][name]=summarize(a,i)
 paired={}
 for name in NAMES:
  a=group['baseline'].get(name,{});b=group['repair'].get(name,{})
  ids=sorted(set(a)&set(b))
  if ids:paired[name]={k:ci([b[i][k]-a[i][k] for i in ids]) for k in ('zmean','zsd','coverage','nll')}
 result=dict(levels=out,paired=paired,scope='Fixed supplied P3 geometry and states. Source-clustered descriptive comparisons to virtual factors. Generated marginal equality is not implied by these factors.')
 dump(HERE/f'results/native_probability_{tag}{split}.json',result)
 print(json.dumps({k:v['nll'] for k,v in paired.items()}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('split');p.add_argument('--candidate',default='calibrated');a=p.parse_args();main(a.split,a.candidate)
