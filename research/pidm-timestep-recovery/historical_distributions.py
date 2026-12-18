"""Reaggregate archived transfer-panel observations without rerunning baselines."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[2]
def dist(x):
 x=np.asarray(x,dtype=float).reshape(-1)
 if not len(x):return {'n':0}
 return {'n':len(x),'mean':float(x.mean()),'sd':float(x.std()),'variance':float(x.var()),
  'rms':float(np.sqrt(np.mean(x*x))),'quantiles':dict(zip(('p01','p05','p50','p95','p99'),map(float,np.quantile(x,[.01,.05,.5,.95,.99]))))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
 src=ROOT/'research/physical-likelihood-transfer'
 rows=[json.loads(s) for s in (src/'per_motion_results.jsonl').open()]
 z=np.load(src/'frame_level_physical_residuals.npz')
 idx=z['record_index'];groups={}
 for j,i in enumerate(idx):
  r=rows[int(i)]
  if r['calibration']!='J3_common' or r['generator_weights'] not in ('ema','shared'):continue
  k='|'.join(map(str,(r['source'],r['generator_checkpoint'],r['condition_mode'],r['timestep'],r['CFG'])))
  groups.setdefault(k,[]).append(j)
 arrays={k:z[k] for k in ('height_m','height_z','pitch_residual_rad','pitch_z','velocity_xz_m_s','velocity_speed_cm_s','transition_class','valid_velocity','valid_frame')}
 sd=json.loads((src/'calibration_parameters.json').read_text())['J3_common_and_native']['stick_speed_sd']
 from models.foot_contact.semantics import STICK
 result={}
 for key,js in groups.items():
  valid=arrays['valid_frame'][js];stick=(arrays['transition_class'][js]==STICK)&arrays['valid_velocity'][js]
  vel=arrays['velocity_xz_m_s'][js][stick];speed=arrays['velocity_speed_cm_s'][js][stick]/100
  vals={k:dist(arrays[k][js][valid]) for k in ('height_m','height_z','pitch_residual_rad','pitch_z')}
  for k,x in [('stick_vx_m_s',vel[:,0]),('stick_vz_m_s',vel[:,1]),('stick_speed_m_s',speed)]:
   vals[k]=dist(x)
   if len(x):vals[k]['reference_KS']=float(stats.kstest(x,'rayleigh' if k=='stick_speed_m_s' else 'norm',
                                    args=(0,sd)).statistic)
  vals['stick_speed_exceedance']={str(k):float(np.mean(speed*100>k)) if len(speed) else None for k in (2,5,10,20)}
  result[key]=vals
 Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
