"""Offline audit of preserved diffusion world-motion arrays; no model execution."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
import torch

ROOT=Path('/disk2/janine/sogang_intrinsic_physics_overnight_20261224/runs_v4')
NATIVE=Path('/disk2/janine/sogang_human_rewrite_gradient_conflict_20261224')
DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
OUT=Path(__file__).resolve().parent/'results/generated_motion_audit'
PROMPTS=['walk forward','run forward','walk in a circle','stand and wave arms','jump in place','dance and step side to side','walk backwards','slide sideways']
PAIRS=[('intrinsic_c001','Intrinsic Motion67 MARDM',ROOT/'control/generated_historical8_1000.npz',ROOT/'c_0.001/generated_historical8_1000.npz'),
       ('native_c01','Native MARDM',NATIVE/'control/generated_1000.npz',NATIVE/'c_0.01/generated_1000.npz')]
BONES=[(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21)]


def highpass(x):
    if len(x)<5:return np.zeros_like(x)
    sm=np.stack([x[i:i+5].mean(0) for i in range(len(x)-4)])
    return x[2:-2]-sm

def rms(x):return float(np.sqrt(np.mean(np.square(x)))) if x.size else float('nan')
def motion_metrics(w):
    # world coordinates are metres, 20 Hz; root-relative articulation excludes global translation.
    w=np.asarray(w,dtype=np.float64);dt=.05;v=np.diff(w,axis=0)/dt
    rootv=v[:,0]; rel=w-w[:,0:1];rv=np.diff(rel,axis=0)[:,1:]/dt
    rootv_xz=rootv[:,[0,2]]
    root_hp=highpass(rootv_xz);art_hp=highpass(rv)
    root_lp=rootv_xz[2:-2]-root_hp if len(root_hp) else rootv_xz[:0]
    art_lp=rv[2:-2]-art_hp if len(art_hp) else rv[:0,1:]
    root_xy=np.linalg.norm(rootv_xz,axis=1)
    root_low=np.linalg.norm(root_lp,axis=1) if len(root_lp) else np.array([])
    arspeed=np.linalg.norm(rv,axis=2)
    alow=np.linalg.norm(art_lp,axis=2)
    # 5th-95th percentile root-relative range per joint and axis, averaged over non-root joints.
    rom_axis=np.percentile(rel[:,1:],95,axis=0)-np.percentile(rel[:,1:],5,axis=0)
    bone=np.stack([np.linalg.norm(w[:,a]-w[:,b],axis=-1) for a,b in BONES],axis=1)
    return dict(root_speed_mean_m_s=float(root_xy.mean()),root_speed_sustained_rms_m_s=rms(root_low),root_velocity_highfreq_rms_m_s=rms(root_hp),root_highfreq_energy_fraction=float(np.sum(root_hp**2)/max(np.sum(rootv_xz**2),1e-12)),root_travel_m=float(root_xy.sum()*dt),root_displacement_m=float(np.linalg.norm((w[-1,0]-w[0,0])[[0,2]])),
      articulation_speed_mean_m_s=float(arspeed.mean()),articulation_speed_sustained_rms_m_s=rms(alow),articulation_velocity_highfreq_rms_m_s=rms(art_hp),articulation_highfreq_energy_fraction=float(np.sum(art_hp**2)/max(np.sum(rv**2),1e-12)),root_relative_joint_rom_mean_m=float(np.linalg.norm(rom_axis,axis=1).mean()),root_relative_joint_rom_median_m=float(np.median(np.linalg.norm(rom_axis,axis=1))),root_relative_joint_rom_by_joint_m=np.linalg.norm(rom_axis,axis=1).tolist(),bone_length_temporal_sd_mean_m=float(bone.std(axis=0).mean()))

def get_caps(p):
    caps=[]
    for line in p.read_text(errors='ignore').splitlines():
        s=line.split('#')[0].strip()
        if s:caps.append(s.lower())
    return caps

def cohort_for_prompt(i,cap):
    # Prefer semantically specific cohorts; report cohort rule and sample count.
    if i==1:return 'run'
    if i==2:return 'circle_turn'
    if i==3:return 'stand_upper_body'
    if i==4:return 'jump'
    if i==5:return 'dance'
    if i==6:return 'backward_walk'
    if i==7:return 'lateral_slide'
    return 'walk'

def matches(c,cohort):
    if cohort=='run':return any(x in c for x in ['run','jog','sprint'])
    if cohort=='circle_turn':return any(x in c for x in ['circle','turn around','turning','spin']) and any(x in c for x in ['walk','run','move','circle','turn'])
    if cohort=='stand_upper_body':return any(x in c for x in ['stand','standing','stay in place','stationary']) and any(x in c for x in ['wave','arm','hand','raise'])
    if cohort=='jump':return any(x in c for x in ['jump','hop','leap'])
    if cohort=='dance':return any(x in c for x in ['dance','dancing'])
    if cohort=='backward_walk':return any(x in c for x in ['backward','backwards','walk back'])
    if cohort=='lateral_slide':return any(x in c for x in ['sideways','side step','side-step','slide laterally','slides sideways'])
    return 'walk' in c and not any(x in c for x in ['backward','backwards','run','jog'])

def load_gt():
    from utils.motion_process import recover_from_ric
    out={k:[] for k in ('walk','run','circle_turn','stand_upper_body','jump','dance','backward_walk','lateral_slide')}
    for name in (DATA/'val.txt').read_text().splitlines():
        mid=name.strip();p=DATA/'texts'/f'{mid}.txt';f=DATA/'new_joint_vecs'/f'{mid}.npy'
        if not p.exists() or not f.exists():continue
        caps=get_caps(p);cap=caps[0] if caps else ''
        # This project intentionally trains/evaluates the native 67-channel
        # HumanML3D slice. The source files contain 263 channels; crop to the
        # same unnormalized native RIC contract used by these generators.
        arr=np.load(f)[:,:67];w=recover_from_ric(torch.as_tensor(arr[None],dtype=torch.float32),22)[0].cpu().numpy()
        n=len(w);v=np.diff(w[:,0],axis=0)/.05; rel=w-w[:,0:1];rv=np.diff(rel,axis=0)/.05
        root_xz=v[:,[0,2]];root_hp=highpass(root_xz);art_hp=highpass(rv[:,1:]);root_low=root_xz[2:-2]-root_hp if len(root_hp) else root_xz[:0];art_low=rv[2:-2,1:]-art_hp if len(art_hp) else rv[:0,1:]
        rom=np.percentile(rel[:,1:],95,axis=0)-np.percentile(rel[:,1:],5,axis=0)
        row=dict(motion_id=mid,caption=cap,root_speed_mean_m_s=float(np.linalg.norm(root_xz,axis=-1).mean()),root_speed_sustained_rms_m_s=rms(np.linalg.norm(root_low,axis=1)),root_velocity_highfreq_rms_m_s=rms(root_hp),root_highfreq_energy_fraction=float(np.sum(root_hp**2)/max(np.sum(root_xz**2),1e-12)),articulation_speed_mean_m_s=float(np.linalg.norm(rv[:,1:],axis=-1).mean()),articulation_speed_sustained_rms_m_s=rms(np.linalg.norm(art_low,axis=2)),articulation_velocity_highfreq_rms_m_s=rms(art_hp),articulation_highfreq_energy_fraction=float(np.sum(art_hp**2)/max(np.sum(rv[:,1:]**2),1e-12)),root_relative_joint_rom_mean_m=float(np.linalg.norm(rom,axis=1).mean()),root_relative_joint_rom_median_m=float(np.median(np.linalg.norm(rom,axis=1))))
        for k in out:
            if matches(cap,k):out[k].append(row)
    return out

def summarize(rows):
    keys=[k for k in rows[0] if k not in ('motion_id','caption','root_relative_joint_rom_by_joint_m')]
    o={}
    for k in keys:
        a=np.asarray([r[k] for r in rows],float);a=a[np.isfinite(a)]
        o[k]=dict(n=int(len(a)),mean=float(a.mean()),median=float(np.median(a)),p10=float(np.percentile(a,10)),p90=float(np.percentile(a,90))) if len(a) else dict(n=0)
    return o

def write_csv(path,rows):
    if not rows:return
    keys=list(rows[0])
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def plot_distributions(per,gtr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cohorts=[cohort_for_prompt(i,PROMPTS[i]) for i in range(8)]
    titles=[('root_speed_mean_m_s','root_speed_mean_m_s','Mean horizontal root speed (m/s)'),('root_speed_sustained_rms_m_s','root_speed_sustained_rms_m_s','Sustained root speed RMS (m/s)'),('root_relative_joint_rom_mean_m','root_relative_joint_rom_mean_m','Mean root-relative joint ROM (m)')]
    fig,axs=plt.subplots(1,3,figsize=(18,5.5))
    for ax,(gk,pk,title) in zip(axs,titles):
        for i,c in enumerate(cohorts):
            vals=[r[gk] for r in gtr if r['cohort']==c and np.isfinite(r[gk])]
            if vals:ax.boxplot([vals],positions=[i],widths=.48,showfliers=False,patch_artist=True,boxprops=dict(facecolor='#dddddd',alpha=.65),medianprops=dict(color='#333333'))
            defs=[('intrinsic_c001','control',i-.24,'o','#2b6da8'),('intrinsic_c001','physics',i-.14,'o','#2b6da8'),('native_c01','control',i+.14,'s','#d06b37'),('native_c01','physics',i+.24,'s','#d06b37')]
            for pair,arm,x,mk,col in defs:
                r=next(r for r in per if r['comparison']==pair and r['arm']==arm and r['prompt_index']==i)
                ax.scatter(x,r[pk],marker=mk,color=col,s=42,zorder=4,edgecolor='white',linewidth=.5)
            for pair,off,col in [('intrinsic_c001',-.19,'#2b6da8'),('native_c01',.19,'#d06b37')]:
                a=next(r[pk] for r in per if r['comparison']==pair and r['arm']=='control' and r['prompt_index']==i)
                b=next(r[pk] for r in per if r['comparison']==pair and r['arm']=='physics' and r['prompt_index']==i)
                ax.plot([i+off-.05,i+off+.05],[a,b],color=col,lw=1.2,alpha=.75)
        ax.set_title(title);ax.set_xticks(range(8),['walk','run','circle','stand/wave','jump','dance','backward','lateral'],rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0],[0],marker='s',color='none',markerfacecolor='#ddd',label='GT validation distribution'),Line2D([0],[0],marker='o',color='#2b6da8',label='Intrinsic control → c=0.001'),Line2D([0],[0],marker='s',color='#d06b37',label='Native control → c=0.01')],loc='upper center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,.99,.88));fig.savefig(OUT/'generated_vs_ground_truth_distributions.png',dpi=170);plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True);per=[];rom_rows=[];cohorts=[];index=[]
    gt=load_gt();gtr=[]
    gt_keys=['root_speed_mean_m_s','root_speed_sustained_rms_m_s','root_velocity_highfreq_rms_m_s','root_highfreq_energy_fraction','articulation_speed_mean_m_s','articulation_speed_sustained_rms_m_s','articulation_velocity_highfreq_rms_m_s','articulation_highfreq_energy_fraction','root_relative_joint_rom_mean_m','root_relative_joint_rom_median_m']
    for c,rows in gt.items():
        for r in rows:gtr.append(dict(cohort=c,**r))
        for key in gt_keys:
            a=np.asarray([r[key] for r in rows],float)
            cohorts.append(dict(cohort=c,metric=key,n=len(a),mean=float(a.mean()),median=float(np.median(a)),p10=float(np.percentile(a,10)),p90=float(np.percentile(a,90))))
    for tag,label,pa,pb in PAIRS:
        aa=np.load(pa);bb=np.load(pb)
        assert aa['world'].shape==bb['world'].shape and np.array_equal(aa['lengths'],bb['lengths'])
        for k in ('states','geometry','lengths'):
            if not np.array_equal(aa[k],bb[k]):raise ValueError(f'{tag} not matched on {k}')
        for p in (pa,pb):index.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
        for j in range(len(aa['lengths'])):
            n=int(aa['lengths'][j]);cohort=cohort_for_prompt(j,PROMPTS[j]);
            for arm,a in [('control',aa),('physics',bb)]:
                mm=motion_metrics(a['world'][j,:n])
                per.append(dict(comparison=tag,label=label,arm=arm,prompt_index=j,prompt=PROMPTS[j],cohort=cohort,length=n,**mm))
                for ji,val in enumerate(mm['root_relative_joint_rom_by_joint_m']):rom_rows.append(dict(comparison=tag,arm=arm,prompt_index=j,prompt=PROMPTS[j],joint_index=ji+1,rom_5_95_m=val))
    # Prompt-matched A/B paired differences, with percentile bootstrap over prompts.
    metric_example=motion_metrics(np.zeros((10,22,3)))
    metrics=[k for k in per[0] if k in metric_example and isinstance(metric_example[k],(int,float))]
    rng=np.random.default_rng(3407);paired=[]
    for tag,_,_,_ in PAIRS:
        for k in metrics:
            vals=[]
            for j in range(8):
                a=next(r[k] for r in per if r['comparison']==tag and r['arm']=='physics' and r['prompt_index']==j)
                b=next(r[k] for r in per if r['comparison']==tag and r['arm']=='control' and r['prompt_index']==j)
                vals.append(a-b)
            x=np.asarray(vals);boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
            paired.append(dict(comparison=tag,metric=k,n_prompts=len(x),control_mean=float(np.mean([next(r[k] for r in per if r['comparison']==tag and r['arm']=='control' and r['prompt_index']==j) for j in range(8)])),physics_mean=float(np.mean([next(r[k] for r in per if r['comparison']==tag and r['arm']=='physics' and r['prompt_index']==j) for j in range(8)])),paired_mean_difference=float(x.mean()),ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975))))
    for r in per:
        cohort=r['cohort'];r.update(gt_cohort_n=len(gt[cohort]));
        for k,v in summarize(gt[cohort]).items():
            if v['n']:r[f'gt_{k}_median']=v['median'];r[f'gt_{k}_p10']=v['p10'];r[f'gt_{k}_p90']=v['p90']
    write_csv(OUT/'per_prompt.csv',per);write_csv(OUT/'per_joint_rom.csv',rom_rows);write_csv(OUT/'paired_differences.csv',paired);write_csv(OUT/'ground_truth_validation.csv',gtr);write_csv(OUT/'ground_truth_cohort_summary.csv',cohorts)
    plot_distributions(per,gtr)
    (OUT/'config.json').write_text(json.dumps(dict(source='preserved generated world-coordinate arrays; no model inference or training',fps=20,prompts=PROMPTS,comparisons=[dict(name=x[0],control=str(x[2]),physics=str(x[3])) for x in PAIRS],ground_truth='HumanML3D validation clips grouped by caption keyword cohort; these are distribution comparisons, not prompt-instance paired references',high_frequency='five-frame moving-average residual on velocity at 20 Hz; sustained is RMS of corresponding low-pass component',bootstrap='10,000 resamples over eight matched prompts, seed 3407',inputs=index),indent=2)+'\n')
    print(f'wrote {len(per)} generated rows; {len(paired)} paired comparisons; GT clips {sum(map(len,gt.values()))}')
if __name__=='__main__':main()
