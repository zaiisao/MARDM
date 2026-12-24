"""Retrospective audit of saved mature MARDM diffusion panels (no inference)."""
import csv, json
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from utils.motion_process import recover_from_ric

BASE=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets')
ROOT=Path(__file__).resolve().parent/'results/mature_pretrained_audit'
DATA=Path('/tmp/physmard-gradient-audit/data/HumanML3D')
ARMS={'48k EMA':'xstart_48k_ema','A control':'z0u_A_control','B r=0.1':'z0u_B_r0.1','C r=0.3':'z0u_C_r0.3','D r=1.0':'z0u_D_r1.0'}
FEET=((7,10),(8,11))
BONES=((0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),(0,3),(3,6),(6,9),(9,12),(12,15),(9,13),(13,16),(16,18),(18,20),(9,14),(14,17),(17,19),(19,21))

def decode(z,lens,mean,std):
    x=z.astype(np.float32)*std[None,None,:]+mean[None,None,:]
    return [recover_from_ric(torch.from_numpy(x[i:i+1,:int(n)]),22)[0].numpy() for i,n in enumerate(lens)]
def hp(x):
    if len(x)<5:return np.zeros_like(x)
    return x[2:-2]-np.stack([x[i:i+5].mean(0) for i in range(len(x)-4)])
def rms(x):return float(np.sqrt(np.mean(x*x))) if np.size(x) else float('nan')
def foot_values(w,gt):
    # Identical per-frame contact masks from the paired GT reference: toe <=8cm,
    # horizontal toe speed <=0.20m/s. Require 3+ frame contact spans for displacement.
    out=[];dt=.05
    for ankle,toe in FEET:
        g=gt[:,toe];gv=np.diff(g,axis=0)/dt;contact=(g[:-1,1]<=.08)&(np.linalg.norm(gv[:,[0,2]],axis=1)<=.20)
        p=w[:,ankle];q=w[:,toe];v=np.diff((p+q)/2,axis=0)/dt;horizontal=np.linalg.norm(v[:,[0,2]],axis=1)
        planted=horizontal[contact]; spans=[];starts=np.where(contact & ~np.r_[False,contact[:-1]])[0];ends=np.where(contact & ~np.r_[contact[1:],False])[0]
        for s,e in zip(starts,ends):
            if e-s>=2:spans.append(float(np.linalg.norm(((p[e+1]+q[e+1])-(p[s]+q[s]))[[0,2]])))
        airborne=~contact
        out.append((planted,spans,horizontal[airborne],q[1:,1][airborne],q[:,1]))
    return out
def metrics(w,gt):
    dt=.05; root=w[:,0];v=np.diff(root,axis=0)/dt;gtv=np.diff(gt[:,0],axis=0)/dt
    h=v[:,[0,2]]; gh=gtv[:,[0,2]];hph=hp(h);low=h[2:-2]-hph
    rel=w-root[:,None,:];grel=gt-gt[:,0:1]
    av=np.diff(rel,axis=0)/dt;aghp=hp(av[:,1:]);alow=av[2:-2,1:]-aghp
    rom=np.linalg.norm(np.percentile(rel[:,1:],95,axis=0)-np.percentile(rel[:,1:],5,axis=0),axis=1)
    bone=np.stack([np.linalg.norm(w[:,a]-w[:,b],axis=1) for a,b in BONES],axis=1)
    fb=foot_values(w,gt)
    planted=np.concatenate([x[0] for x in fb]);disp=np.concatenate([x[1] for x in fb]);airv=np.concatenate([x[2] for x in fb]);airh=np.concatenate([x[3] for x in fb]);fy=np.concatenate([x[4] for x in fb])
    gtroot=np.diff(gt[:,0],axis=0); gtf=[gt[:,j] for pair in FEET for j in pair]
    gpenetr=np.concatenate([p[:,1] for p in gtf]);
    return {'root_speed_mean':float(np.linalg.norm(h,axis=1).mean()),'root_speed_sustained_rms':rms(np.linalg.norm(low,axis=1)), 'root_velocity_highfreq_rms':rms(hph),'root_highfreq_energy_fraction':float(np.sum(hph*hph)/max(np.sum(h*h),1e-12)),
      'root_travel_m':float(np.linalg.norm(h,axis=1).sum()*dt),'root_displacement_m':float(np.linalg.norm((root[-1]-root[0])[[0,2]])), 'gt_root_travel_m':float(np.linalg.norm(gtv[:,[0,2]],axis=1).sum()*dt),'gt_root_displacement_m':float(np.linalg.norm((gt[-1,0]-gt[0,0])[[0,2]])),
      'articulation_speed_mean':float(np.linalg.norm(av[:,1:],axis=2).mean()),'articulation_sustained_rms':rms(np.linalg.norm(alow,axis=2)),'articulation_highfreq_rms':rms(aghp),'joint_rom_mean':float(rom.mean()),'joint_rom_median':float(np.median(rom)),
      'root_relative_joint_mae_to_reference':float(np.abs(rel-grel).mean()),'root_relative_joint_rmse_to_reference':float(np.sqrt(np.square(rel-grel).mean())),
      'sticking_speed_m_s':float(planted.mean()) if len(planted) else float('nan'),'sustained_plant_displacement_m':float(np.mean(disp)) if len(disp) else float('nan'),'sustained_plant_interval_count':int(len(disp)),
      'airborne_foot_speed_m_s':float(airv.mean()) if len(airv) else float('nan'),'airborne_toe_clearance_mean_m':float(airh.mean()) if len(airh) else float('nan'),'airborne_toe_clearance_p90_m':float(np.percentile(airh,90)) if len(airh) else float('nan'),
      'foot_ground_penetration_depth_mean_m':float(np.maximum(-fy,0).mean()),'foot_ground_penetration_frames_fraction':float((fy<0).mean()),'bone_length_temporal_sd_mean_m':float(bone.std(0).mean()),'bone_length_rmse_to_reference_m':float(np.sqrt(np.mean((bone-np.stack([np.linalg.norm(gt[:,a]-gt[:,b],axis=1) for a,b in BONES],axis=1))**2)))}
def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_panels():
    ref=np.load(BASE/'validation_reference_panel_1024.npz',allow_pickle=True);mean=np.load(DATA/'Mean.npy');std=np.load(DATA/'Std.npy')
    gt=decode(ref['normalized_motions'],ref['lengths'],mean,std);ids=list(ref['motion_ids']);capt=list(ref['captions'])
    motions={};files={}
    for label,d in ARMS.items():
        p=BASE/'dev_generated'/d
        a=np.load(p/'generated_dev_panel_256.npz',allow_pickle=True);b=np.load(p/'generated_dev_panel_1024_extension_from_256.npz',allow_pickle=True)
        if not np.array_equal(a['motion_ids'],ref['motion_ids'][:256]):raise RuntimeError(f'{d} 256 IDs not aligned to GT')
        z=np.concatenate([a['normalized_motions'],b['normalized_motions']]);lens=np.r_[a['lengths'],b['lengths']];mid=np.r_[a['motion_ids'],b['motion_ids']]
        if list(mid)!=ids:raise RuntimeError(f'{d} not aligned to GT references')
        motions[label]=decode(z,lens,mean,std);files[label]=[p/'generated_dev_panel_256.npz',p/'generated_dev_panel_1024_extension_from_256.npz']
    return ids,capt,gt,motions,files
def paired_boot(rows,metrics):
    rng=np.random.default_rng(3407);out=[]
    for phys in ['B r=0.1','C r=0.3','D r=1.0']:
        for m in metrics:
            # rows are arm-major; create maps by aligned motion id below
            by={r['idx']:r[m] for r in rows if r['arm']=='A control'}
            pr={r['idx']:r[m] for r in rows if r['arm']==phys};ix=[i for i in by if np.isfinite(by[i]) and np.isfinite(pr[i])]
            vals=np.array([pr[i]-by[i] for i in ix]);control=np.array([by[i] for i in ix]);physics=np.array([pr[i] for i in ix]);ids=[next(r['id'] for r in rows if r['arm']=='A control' and r['idx']==i) for i in ix]
            clusters=sorted(set(ids));cd=np.array([np.mean([v for v,iid in zip(vals,ids) if iid==mid]) for mid in clusters]);boot=cd[rng.integers(len(cd),size=(5000,len(cd)))].mean(1)
            out.append(dict(comparison=f'{phys} - A control',metric=m,n_samples=len(vals),n_motion_id_clusters=len(cd),control_mean=float(control.mean()),physics_mean=float(physics.mean()),paired_mean_difference=float(vals.mean()),ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),percent_change=float(100*vals.mean()/max(abs(control.mean()),1e-12))))
    return out
def render(ids,caps,gt,motions,selected):
    out=ROOT/'animations';out.mkdir(parents=True,exist_ok=True);manifest=[]
    colors=['#606060','#377eb8','#e41a1c'];labs=['GT reference','A control','Physics arm']
    for arm,j in selected:
        ws=[gt[j],motions['A control'][j],motions[arm][j]];n=min(map(len,ws));ws=[w[:n] for w in ws]
        allw=np.concatenate(ws);lo=allw.min((0,1));hi=allw.max((0,1));lo[1]=min(0.,lo[1]);hi[1]=max(1.9,hi[1]);mar=np.array([.12,.12,.12]);lo-=mar;hi+=mar
        origin=ws[0][:,0][:,[0,2]].mean(0);disp=ws[0][-1,0,[0,2]]-ws[0][0,0,[0,2]];direction=disp/(np.linalg.norm(disp)+1e-9) if np.linalg.norm(disp)>.04 else np.array([1.,0.])
        feet=np.concatenate([w[:,[7,8,10,11]] for w in ws]);proj=(feet[...,[0,2]]-origin)@direction;fx=(float(proj.min())-.1,float(proj.max())+.1);fy=(min(-.05,float(feet[...,1].min())-.03),max(.25,float(feet[...,1].max())+.06))
        fig=plt.figure(figsize=(13,8));axes=[];footaxes=[];bones=[];dots=[];connect=[];ankdots=[];toedots=[]
        for k,(w,lab,c) in enumerate(zip(ws,labs,colors)):
            ax=fig.add_subplot(2,3,k+1,projection='3d');axes.append(ax);ax.set_title(lab);ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_zlim(lo[1],hi[1]);ax.set_box_aspect(np.maximum([hi[0]-lo[0],hi[2]-lo[2],hi[1]-lo[1]],.1));ax.view_init(elev=18,azim=-72);ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([]);ax.set_xlabel('');ax.set_ylabel('');ax.set_zlabel('');ax.plot([lo[0],hi[0]],[lo[2],lo[2]],[0,0],color='#777',lw=.7)
            lines=[ax.plot([],[],[],color=c,lw=2.2)[0] for _ in BONES];bones.append(lines);dots.append(ax.scatter([],[],[],color=c,s=12))
            ax2=fig.add_subplot(2,3,k+4);footaxes.append(ax2);ax2.set_xlim(*fx);ax2.set_ylim(*fy);ax2.axhline(0,color='#555');ax2.grid(alpha=.2);ax2.set_title(lab+' foot detail: ankle ○ → toe ▲');ax2.set_xlabel('Along GT travel direction (m)');ax2.set_ylabel('Height (m)');conn=[ax2.plot([],[],lw=2.5,color=c)[0] for _ in range(2)];connect.append(conn);ad=ax2.scatter([],[],marker='o',facecolors='white',edgecolors=c,s=38,zorder=5);td=ax2.scatter([],[],marker='^',color=c,s=38,zorder=5);ankdots.append(ad);toedots.append(td)
        title=fig.suptitle(f'{arm} vs A control + GT | {ids[j]} | {caps[j]} | frame 0/{n-1}',fontsize=12)
        def update(t):
            title.set_text(f'{arm} vs A control + GT | {ids[j]} | {caps[j]} | frame {t}/{n-1}')
            for k,w in enumerate(ws):
                for line,(a,b) in zip(bones[k],BONES):
                    seg=w[t,[a,b]];line.set_data(seg[:,0],seg[:,2]);line.set_3d_properties(seg[:,1])
                dots[k]._offsets3d=(w[t,:,0],w[t,:,2],w[t,:,1]);ap=[];tp=[]
                for f,(a,b) in enumerate(FEET):
                    pair=w[t,[a,b]];xy=(pair[:,[0,2]]-origin)@direction;yy=pair[:,1];connect[k][f].set_data(xy,yy);ap.append([xy[0],yy[0]]);tp.append([xy[1],yy[1]])
                ankdots[k].set_offsets(np.array(ap));toedots[k].set_offsets(np.array(tp))
            return []
        ani=FuncAnimation(fig,update,frames=n,interval=50,blit=False);name=f'{arm.split()[0]}_id_{ids[j]}'.replace(' ','_')+'.mp4';path=out/name;ani.save(path,writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-pix_fmt','yuv420p']),dpi=84);plt.close(fig)
        manifest.append(dict(path=name,arm=arm,motion_id=ids[j],caption=str(caps[j]),frames=n,fps=20,views='shared camera full-body world view and ankle-to-toe detail for GT, A, physics; Y is vertical; fixed ground y=0'))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def plot_distributions(rows,gt_rows):
    arms=['Ground truth','A control','B r=0.1','C r=0.3','D r=1.0'];spec=[('root_speed_sustained_rms','Sustained root speed RMS (m/s)'),('root_velocity_highfreq_rms','High frequency root velocity RMS (m/s)'),('joint_rom_mean','Mean joint ROM (m)'),('sticking_speed_m_s','Planted foot speed (m/s)'),('airborne_foot_speed_m_s','Airborne foot speed (m/s)'),('root_travel_m','Root travel per clip (m)')]
    fig,axs=plt.subplots(2,3,figsize=(14,8))
    allrows=gt_rows+rows
    for ax,(key,title) in zip(axs.flat,spec):
        data=[[r[key] for r in allrows if r['arm']==a and np.isfinite(r[key])] for a in arms]
        ax.boxplot(data,labels=['GT','A','B','C','D'],showfliers=False);ax.set_title(title);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Matched 1024 motion panel: GT and mature direct-x0 generations',fontsize=14);fig.tight_layout();fig.savefig(ROOT/'physical_metric_distributions.png',dpi=160);plt.close(fig)
def main():
    ROOT.mkdir(parents=True,exist_ok=True);ids,caps,gt,motions,files=load_panels();rows=[]
    gt_rows=[]
    for i,w in enumerate(gt):gt_rows.append(dict(idx=i,id=ids[i],caption=caps[i],arm='Ground truth',**metrics(w,w)))
    for arm,seq in motions.items():
        for i,w in enumerate(seq):rows.append(dict(idx=i,id=ids[i],caption=caps[i],arm=arm,**metrics(w,gt[i])))
    writecsv(ROOT/'per_motion_metrics.csv',rows)
    mkeys=[k for k,v in rows[0].items() if k not in ('idx','id','caption','arm')];summary=[]
    for arm in motions:
        rr=[r for r in rows if r['arm']==arm]
        for k in mkeys:
            vals=np.array([r[k] for r in rr],float);summary.append(dict(arm=arm,metric=k,n=len(vals),mean=float(np.nanmean(vals)),median=float(np.nanmedian(vals)),p10=float(np.nanpercentile(vals,10)),p90=float(np.nanpercentile(vals,90))))
    for arm in ['Ground truth']:
        for k in mkeys:
            vals=np.array([r[k] for r in gt_rows],float);summary.append(dict(arm=arm,metric=k,n=len(vals),mean=float(np.nanmean(vals)),median=float(np.nanmedian(vals)),p10=float(np.nanpercentile(vals,10)),p90=float(np.nanpercentile(vals,90))))
    writecsv(ROOT/'arm_summary.csv',summary);paired=paired_boot(rows,['root_speed_mean','root_speed_sustained_rms','root_velocity_highfreq_rms','root_travel_m','root_displacement_m','articulation_speed_mean','articulation_sustained_rms','articulation_highfreq_rms','joint_rom_mean','sticking_speed_m_s','sustained_plant_displacement_m','airborne_foot_speed_m_s','airborne_toe_clearance_mean_m','foot_ground_penetration_depth_mean_m','root_relative_joint_rmse_to_reference','bone_length_rmse_to_reference_m']);writecsv(ROOT/'paired_vs_A.csv',paired)
    plot_distributions(rows,gt_rows)
    qual={}
    for label,d in ARMS.items():
        q1=json.loads((BASE/'dev_generated'/d/'quality_profile.json').read_text());q2=json.loads((BASE/'dev_generated'/d/'quality_profile_1024_extension_from_256.json').read_text());qual[label]={'n256':q1.get('quality',q1),'n768_extension':q2['quality'],'protocol':q2.get('profile',{})}
    (ROOT/'generation_quality.json').write_text(json.dumps(qual,indent=2)+'\n')
    cfg={'source':'saved diffusion-generated normalized RIC arrays from recovery closeout; decoded with matching 67D HumanML3D Mean/Std and recover_from_ric','arms':ARMS,'panel_n':1024,'alignment':'all arm motion_ids and lengths verified against same 1024 validation reference panel; 256 base + 768 extension concatenated; duplicate motion IDs retained as duplicated caption records','dt_s':.05,'contact_mask':'paired GT toe height <=0.08m and horizontal toe speed <=0.20m/s; same mask applied to all outputs; reference phase need not match generated phase','bootstrap':'5000 paired cluster resamples over unique motion IDs, preserving duplicated panel rows within cluster; RNG seed 3407','quality_note':'existing dev diagnostic FID/R-Precision/matching-distance/diversity/CLIP profiles retained; CFG4.5, DDIM18; not recomputed','normalization_files':{x:str(DATA/x) for x in ['Mean.npy','Std.npy']},'inputs':{label:[str(p) for p in paths] for label,paths in files.items()}}
    (ROOT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    if '--metrics-only' not in sys.argv:render(ids,caps,gt,motions,[('B r=0.1',1),('B r=0.1',3),('C r=0.3',4),('D r=1.0',5)])
    print(f'computed {len(rows)} motion rows ({len(ids)} each of {len(motions)} arms); {len(paired)} paired comparisons')
if __name__=='__main__':main()
