"""Apply the established per-foot physical evaluator to common-plan quality arrays."""
import csv,importlib.util,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
PRES=ROOT/'research/prescribed-contact-execution';sys.path.insert(0,str(PRES));sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('prescribed_summary',PRES/'summarize_prescribed_contact.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
SERVER=Path('/disk2/janine/mardm_five_objective_continuation/quality_deterministic')
OUT=ROOT/'research/five-objective-gradient-correction/results/deterministic_validation'
ARMS={'BASE':Path('/disk2/janine/mardm_five_objective_continuation/quality/step_2000_init_raw_motion.npz'),
      **{a:SERVER/f'step_2100_{a}_raw_motion.npz' for a in 'ACD'}}

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    rows=[];states0=None;geometry0=None;lengths0=None
    for arm,path in ARMS.items():
        with np.load(path,allow_pickle=True) as f:z0={k:f[k] for k in f.files}
        if states0 is None:
            states0=z0['states'].copy();geometry0=z0['geometry'].copy();lengths0=z0['lengths'].copy()
        elif not np.array_equal(states0,z0['states']) or not np.array_equal(geometry0,z0['geometry']) or not np.array_equal(lengths0,z0['lengths']):
            raise RuntimeError(f'common contact states/geometry/lengths differ for {arm}')
        if z0['world'].shape[0]!=256:raise RuntimeError('expected 256 motions')
        for i in range(256):
            length=int(z0['lengths'][i]);world=z0['world'][i,:length];state=z0['states'][i,:,:length];n=world.shape[0]
            prob=np.eye(7,dtype=np.float64)[state]
            edge=np.zeros((2,n-1,7,7),dtype=np.float64)
            for ft in (0,1):edge[ft,np.arange(n-1),state[ft,:-1],state[ft,1:]]=1.
            z={'world':world,'states':state,'geometry':z0['geometry'][i].reshape(2,6),'lengths':z0['lengths'][i:i+1],
               'posterior_learned':prob,'posterior_uniform':prob,'posterior_learned_edge':edge,'posterior_uniform_edge':edge}
            got=ev.evaluate_motion(arm,2100 if arm!='BASE' else 2000,f'quality_{i:03d}',58021,z)[0]
            for row in got:
                if row.get('readout')!='physical':continue
                row['source_index']=i;row['panel']='quality256';rows.append(row)
    write(OUT/'quality_panel_physical_per_motion.csv',rows)
    metric_fields=sorted({k for r in rows for k,v in r.items() if k not in ('arm','step','plan','family','seed','foot','readout','level','scope','source_index','panel') and isinstance(v,(int,float,np.number))})
    summary=[];pairs=[];rng=np.random.default_rng(20261231)
    keys=sorted({(r.get('level'),r.get('foot'),metric) for r in rows for metric in metric_fields})
    for level,foot,metric in keys:
        per={}
        for arm in ARMS:
            vals={int(r['source_index']):float(r[metric]) for r in rows if r['arm']==arm and r.get('level')==level and r.get('foot')==foot and isinstance(r.get(metric),(int,float,np.number)) and np.isfinite(r[metric])}
            per[arm]=vals
            if vals:summary.append({'arm':arm,'level':level,'foot':foot,'metric':metric,'motions':len(vals),'mean':float(np.mean(list(vals.values()))),'median':float(np.median(list(vals.values())))})
        for arm,ref in [('A','BASE'),('C','BASE'),('D','BASE'),('C','A'),('D','A'),('D','C')]:
            ids=sorted(set(per[arm])&set(per[ref]))
            if not ids:continue
            d=np.array([per[arm][i]-per[ref][i] for i in ids],dtype=float)
            ix=rng.integers(0,len(d),size=(5000,len(d)))
            lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
            pairs.append({'comparison':f'{arm}-{ref}','level':level,'foot':foot,'metric':metric,'paired_motions':len(ids),'reference_mean':float(np.mean([per[ref][i] for i in ids])),'arm_mean':float(np.mean([per[arm][i] for i in ids])),'difference':float(d.mean()),'ci_low':float(lo),'ci_high':float(hi)})
    write(OUT/'quality_panel_physical_summary.csv',summary);write(OUT/'quality_panel_physical_paired.csv',pairs)
    print(f'common states verified; {len(rows)} per-foot/state/root rows; {len(pairs)} paired source-bootstrap contrasts')
if __name__=='__main__':main()
