"""Physical movement reference distributions from the held-out HumanML3D test split."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.motion_process import recover_from_ric

TAGS={
 'walking':r'\b(walk|walks|walking|stroll|strolls|strolling)\b',
 'running':r'\b(run|runs|running|jog|jogs|jogging|sprint|sprints)\b',
 'jumping':r'\b(jump|jumps|jumping|hop|hops|hopping|leap|leaps)\b',
 'dancing':r'\b(dance|dances|dancing|salsa|waltz|tango)\b',
 'stationary':r'\b(stand|stands|standing|wait|waits|waiting|remain|remains|still)\b'}
def get_metrics(raw):
    raw=np.asarray(raw,dtype=np.float32)
    if raw.shape[0]<4:return None
    raw=raw[:(len(raw)//4)*4]
    with torch.no_grad():w=recover_from_ric(torch.from_numpy(raw[None]),22)[0].numpy()
    dt=1/20
    rootv=np.diff(w[:,0][:,[0,2]],axis=0)/dt
    # Five-frame temporal boxcar over velocity; the residual is the high-frequency part.
    smooth=np.stack([np.convolve(np.pad(rootv[:,j],(2,2),mode='edge'),np.ones(5)/5,mode='valid')
                     for j in range(2)],-1)
    rel=w-w[:,0:1]
    relv=np.diff(rel,axis=0)/dt
    return {'root_speed_m_s':float(np.linalg.norm(rootv,axis=-1).mean()),
            'sustained_root_speed_m_s':float(np.linalg.norm(smooth,axis=-1).mean()),
            'high_frequency_root_velocity_rms_m_s':float(np.mean(np.sum((rootv-smooth)**2,-1))**.5),
            'root_travel_m':float(np.linalg.norm(rootv,axis=-1).sum()*dt),
            'root_displacement_m':float(np.linalg.norm(w[-1,0,[0,2]]-w[0,0,[0,2]])),
            'root_relative_joint_speed_m_s':float(np.linalg.norm(relv[:,1:],axis=-1).mean()),
            'root_relative_joint_rom_m':float(np.linalg.norm(np.quantile(rel[:,1:],.95,axis=0)-np.quantile(rel[:,1:],.05,axis=0),axis=-1).mean()),
            'joint_speed_m_s':float(np.linalg.norm(np.diff(w,axis=0)/dt,axis=-1).mean())}
def summarize(rows):
    out={}
    for key in rows[0]:
        if key == 'motion':continue
        x=np.array([r[key] for r in rows])
        out[key]={'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)),
                  'p05':float(np.quantile(x,.05)),'p95':float(np.quantile(x,.95))}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('/tmp/physmard-gradient-audit/data/HumanML3D'))
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    names=[x.strip() for x in (a.data/'test.txt').read_text().splitlines() if x.strip()]
    all_rows=[];groups={k:[] for k in TAGS};per_motion=[]
    for name in names:
        raw=np.load(a.data/'new_joint_vecs'/f'{name}.npy')
        row=get_metrics(raw)
        if row is None:continue
        row['motion']=name;per_motion.append(row);all_rows.append(row)
        text=' '.join(line.split('#')[0] for line in (a.data/'texts'/f'{name}.txt').read_text(errors='ignore').splitlines()).lower()
        for tag,pattern in TAGS.items():
            if re.search(pattern,text):groups[tag].append(row)
    result={'source':'HumanML3D test split; native unnormalized RIC reconstructed to world joints',
            'fps':20,'smoothing':'5-frame boxcar on root velocity','all':summarize(all_rows),
            'caption_keyword_groups':{k:summarize(v) for k,v in groups.items() if len(v)>=5},
            'per_motion':per_motion}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'n':len(all_rows),'groups':{k:len(v) for k,v in groups.items()}},indent=2))
if __name__=='__main__':main()
