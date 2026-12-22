"""Matched source and episode analysis from saved native generation residuals."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
import torch
from models.empirical_sticking import load_covariance
from models.foot_contact.semantics import classify_contact_transitions,STICK
from research.canonical_physics_continuation.evaluate import PANEL,ARCHIVE
from research.canonical_corrected_training.evaluate import read
from research.correlated_sticking.summarize import paired,KEYS
from research.correlated_sticking.physical_nll import compute
import re

EXTRA=('stick_excursion_cm','stick_rms_displacement_cm','stick_pairwise_max_cm',
       'stick_net_cm','stick_excursion_duration_s','stick_jitter_rms_cm',
       'stick_lowpass_excursion_cm','stick_episode_duration_s','empirical_stick_nll',
       'empirical_physical_nll')
KEYS=tuple(dict.fromkeys(KEYS+EXTRA))

def episodes(directory,cov,sc):
    panel=json.loads(PANEL.read_text())['rows'];out=[]
    with np.load(directory/'residuals.npz') as f:
        for start in range(0,len(panel),4):
            with np.load(ARCHIVE/f'step_02000_{start:03d}.npz') as a:
                lens=a['lengths'];states=a['states']
            for j,L in enumerate(lens):
                i=start+j;st=torch.as_tensor(states[j,:,:L])
                mask=(classify_contact_transitions(st[:,:-1],st[:,1:])==STICK).numpy()
                key=f'{i:03d}_stick_velocity'
                v=f[key] if key in f else np.empty((0,2))
                assert len(v)==mask.sum()
                allv=np.zeros((*mask.shape,2));allv[mask]=v
                ep=[]
                for foot in range(2):
                    edges=np.diff(np.pad(mask[foot].astype(np.int8),(1,1)))
                    for lo,hi in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
                        x=np.r_[np.zeros((1,2)),np.cumsum(allv[foot,lo:hi]*.05,axis=0)]*100
                        smooth=np.stack([np.convolve(np.pad(x[:,k],(2,2),mode='edge'),np.ones(5)/5,'valid') for k in range(2)],-1)
                        dist=np.linalg.norm(x,axis=-1);low=np.linalg.norm(smooth-smooth[0],axis=-1)
                        above=np.flatnonzero(low>=low.max()*.5) if low.max()>1e-12 else []
                        pair=np.linalg.norm(x[:,None]-x[None,:],axis=-1).max()
                        ep.append(dict(foot=foot,start_frame=int(lo),duration_s=float((hi-lo)*.05),
                          peak_cm=float(dist.max()),rms_cm=float(np.sqrt((dist**2).mean())),
                          pairwise_max_cm=float(pair),net_cm=float(dist[-1]),
                          lowpass_peak_cm=float(low.max()),jitter_rms_cm=float(np.sqrt(((x-smooth)**2).sum(-1).mean())),
                          excursion_duration_s=float((above[-1]-above[0])*.05) if len(above) else 0.,
                          time_to_peak_s=float(np.argmax(dist)*.05)))
                vv=torch.zeros(1,2,int(L)-1,2,dtype=torch.double)
                vv[0][torch.from_numpy(mask)]=torch.as_tensor(v,dtype=torch.double)
                nll=float(cov(vv,torch.from_numpy(mask)[None],sc['stick_speed_sd'],full_normalizer=True))
                # All other physical factors retain their historical constant conventions.
                def arr(s):
                    k=f'{i:03d}_'+s
                    return np.asarray(f[k],dtype=np.float64) if k in f else np.empty(0)
                h=.5*((arr('contact_height')/sc['contact_height_sd'])**2).sum()
                p=.5*((arr('flat_pitch')/sc['flat_pitch_sd'])**2).sum()
                pen=.5*((np.maximum(-arr('penetration'),0)/sc['contact_height_sd'])**2).sum()
                out.append(dict(source=panel[i]['source'],episodes=ep,empirical_stick_nll=nll,
                                empirical_physical_nll=float(h+p+pen+nll)))
    return out

def enrich(rows,ep):
    lookup={r['source']:r for r in ep};out=[]
    for r in rows:
        if r['mode']!='correct':continue
        e=lookup[r['source']];v=e['episodes']
        extra={k:float(np.mean([x[f] for x in v])) if v else None for k,f in
          [('stick_excursion_cm','peak_cm'),('stick_rms_displacement_cm','rms_cm'),
           ('stick_pairwise_max_cm','pairwise_max_cm'),('stick_net_cm','net_cm'),
           ('stick_excursion_duration_s','excursion_duration_s'),('stick_jitter_rms_cm','jitter_rms_cm'),
           ('stick_lowpass_excursion_cm','lowpass_peak_cm'),('stick_episode_duration_s','duration_s')]}
        extra.update(empirical_stick_nll=e['empirical_stick_nll'],empirical_physical_nll=e['empirical_physical_nll'])
        out.append(dict(r,**extra))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--covariance',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cov=load_covariance(a.covariance)
    with gzip.open(a.run/'00000_raw.json.gz','rt') as f:sc=json.load(f)['scales']
    moving={r['source'] for r in json.loads(PANEL.read_text())['rows'] if re.search(r'walk|run|jog|jump|hop|slide|shuffle|dance|stroll|turn',r['caption'],re.I)}
    controls={}
    root=Path('research/derived_nll_verification')
    for name,folder,server in [('original','results','derived_nll_25_20261222'),
      ('reconstruction','reconstruction_control_results','derived_reconstruction_control_20261222'),
      ('previous','', 'correlated_sticking_20261222')]:
        for kind in ('raw','ema'):
            file=(root/folder/f'00025_{kind}.json.gz' if folder else
                  Path('research/correlated_sticking/results/generation')/f'00025_{kind}.json.gz')
            ep=episodes(Path('/disk1/jaehoon')/server/f'00025_{kind}_vis',cov,sc)
            controls[name+'_'+kind]=enrich(read(file),ep)
            with gzip.open(a.out/f'{name}_{kind}_episodes.json.gz','wt') as f:json.dump(ep,f,separators=(',',':'))
    runs={}
    for path in sorted(a.run.glob('*.json.gz')):
        tag=path.name.removesuffix('.json.gz');ep=episodes(a.run/f'{tag}_vis',cov,sc)
        runs[tag]=enrich(read(path),ep)
        with gzip.open(a.out/f'{tag}_episodes.json.gz','wt') as f:json.dump(ep,f,separators=(',',':'))
    out={}
    for tag,rows in runs.items():
        ref={'initial':runs['00000_raw']}
        if tag.startswith('00025'):
            kind=tag.split('_')[1]
            ref.update({name:controls[name+'_'+kind] for name in ('original','reconstruction','previous')})
        out[tag]={name:dict(all=paired(base,rows,KEYS),moving=paired(base,rows,KEYS,moving)) for name,base in ref.items()}
    (a.out/'paired_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with gzip.open(a.out/'source_metrics.json.gz','wt') as f:json.dump(dict(runs=runs,controls=controls),f,separators=(',',':'))
if __name__=='__main__':main()
