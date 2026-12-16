#!/usr/bin/env python3
"""Render preregistered real-time A/B comparisons with common cameras and floor."""
import json, random
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from utils.motion_process import recover_from_ric

HERE=Path(__file__).resolve().parent
ARRAYS=Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
MEAN=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_mean.npy').astype(np.float32)
STD=np.load('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m/eval_std.npy').astype(np.float32)
EDGES=[(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(9,10),(9,11),(9,12),(12,13),(12,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]

def get_joints(arm, indices):
    z=np.load(ARRAYS/arm/'generated_dev_panel_256.npz',allow_pickle=False)
    x=z['normalized_motions'][indices]*STD[None,None]+MEAN[None,None]
    return recover_from_ric(torch.from_numpy(x).float(),22).numpy(),z['lengths'][indices]

def xy(points):
    # Fixed orthographic camera looking diagonally across the x-z ground plane.
    return np.stack((points[...,0]-.35*points[...,2], points[...,1]+.35*points[...,2]),axis=-1)

def main():
    selection=json.loads((HERE/'results/video_selection_preregistered.json').read_text())['items']
    indices=np.asarray([int(r['panel_index']) for r in selection])
    original,lo=get_joints('Original_released',indices); current,lc=get_joints('Current_J3_EMA',indices)
    out=HERE/'results/videos';out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(2026121702); answer=[]; clips=[]
    for i,item in enumerate(selection):
        swap=bool(rng.getrandbits(1))
        motions=(current[i],original[i]) if swap else (original[i],current[i])
        names=('Current_J3_EMA','Original_released') if swap else ('Original_released','Current_J3_EMA')
        n=min(int(lo[i]),int(lc[i])); motions=[m[:n] for m in motions]
        allj=np.concatenate(motions,axis=0)
        proj=xy(allj)
        full_lo=proj.min(axis=(0,1));full_hi=proj.max(axis=(0,1)); pad=np.array([.35,.25]); full_lo-=pad;full_hi+=pad
        xlo,xhi=np.percentile(allj[...,0],[1,99]);zlo,zhi=np.percentile(allj[...,2],[1,99])
        feet=np.concatenate([m[:,[7,8,10,11],:] for m in motions],axis=0)
        fproj=xy(feet); foot_lo=fproj.min(axis=(0,1))-np.array([.15,.12]);foot_hi=fproj.max(axis=(0,1))+np.array([.15,.12])
        fig,axes=plt.subplots(2,2,figsize=(12.8,7.2),dpi=100)
        colors=['#365f9d','#ba5a3a']
        full_lines=[]; foot_lines=[]; full_points=[]; foot_points=[]
        for col,label in enumerate(('A','B')):
            ax=axes[0,col];ax.set_title(label,fontsize=14);ax.set_xlim(full_lo[0],full_hi[0]);ax.set_ylim(full_lo[1],full_hi[1]);ax.set_aspect('equal');ax.grid(alpha=.15)
            ax.set_xlabel('world x / depth');ax.set_ylabel('height / depth')
            for gx in np.linspace(xlo,xhi,7):
                q=xy(np.asarray([[gx,0,zlo],[gx,0,zhi]]));ax.plot(q[:,0],q[:,1],color='#c3c3c3',lw=.6,zorder=0)
            for gz in np.linspace(zlo,zhi,7):
                q=xy(np.asarray([[xlo,0,gz],[xhi,0,gz]]));ax.plot(q[:,0],q[:,1],color='#c3c3c3',lw=.6,zorder=0)
            body=[ax.plot([],[],color=colors[col],lw=2.0,solid_capstyle='round')[0] for _ in EDGES]
            dots=ax.scatter([],[],s=9,c=colors[col],zorder=3);full_lines.append(body);full_points.append(dots)
            ax=axes[1,col];ax.set_xlim(foot_lo[0],foot_hi[0]);ax.set_ylim(foot_lo[1],foot_hi[1]);ax.set_aspect('equal');ax.grid(alpha=.18);ax.set_title('Feet / fixed ground plane',fontsize=11);ax.set_xlabel('world x / depth');ax.set_ylabel('height / depth')
            for gx in np.linspace(xlo,xhi,7):
                q=xy(np.asarray([[gx,0,zlo],[gx,0,zhi]]));ax.plot(q[:,0],q[:,1],color='#aaaaaa',lw=.7,zorder=0)
            for gz in np.linspace(zlo,zhi,7):
                q=xy(np.asarray([[xlo,0,gz],[xhi,0,gz]]));ax.plot(q[:,0],q[:,1],color='#aaaaaa',lw=.7,zorder=0)
            fl=[ax.plot([],[],color=c,lw=4.0)[0] for c in ('#365f9d','#ba5a3a')];fp=ax.scatter([],[],s=22,c='#222222',zorder=3);foot_lines.append(fl);foot_points.append(fp)
        fig.suptitle(f"{item['category']} — synchronized at 20 fps",fontsize=13);fig.tight_layout(rect=(0,0,1,.95))
        path=out/f'ab_{i+1:02d}.mp4';writer=FFMpegWriter(fps=20,codec='libx264',bitrate=2200,extra_args=['-pix_fmt','yuv420p'])
        with writer.saving(fig,str(path),dpi=100):
            for t in range(n):
                for col,motion in enumerate(motions):
                    p=xy(motion[t]);
                    for k,(a,b) in enumerate(EDGES):full_lines[col][k].set_data(p[[a,b],0],p[[a,b],1])
                    full_points[col].set_offsets(p)
                    f=xy(motion[t,[7,10,8,11],:]);
                    for k,(a,b) in enumerate(((0,1),(2,3))):foot_lines[col][k].set_data(f[[a,b],0],f[[a,b],1])
                    foot_points[col].set_offsets(f)
                writer.grab_frame()
        plt.close(fig)
        answer.append({'file':path.name,'A':names[0],'B':names[1],'panel_index':int(item['panel_index']),'motion_id':item['motion_id']})
        clips.append({'file':path.name,'panel_index':int(item['panel_index']),'category':item['category'],'caption':item['caption'],'frames':n,'fps':20,'labels':['A','B'],'camera':'shared fixed orthographic x-z view','ground_plane':'y=0 in both views'})
        print('rendered',path.name,flush=True)
    (out/'clip_manifest.json').write_text(json.dumps({'selection_manifest':'../video_selection_preregistered.json','clips':clips},indent=2,ensure_ascii=False)+'\n')
    (out/'ANSWER_KEY.json').write_text(json.dumps({'model_mapping':answer},indent=2)+'\n')
    import zipfile
    with zipfile.ZipFile(HERE/'results'/'blinded_video_package.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.mp4'):z.write(p,p.name)
        z.write(out/'clip_manifest.json','clip_manifest.json')

if __name__=='__main__':main()
