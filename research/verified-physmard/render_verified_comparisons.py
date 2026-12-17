#!/usr/bin/env python3
"""Render preregistered anonymous original-versus-verified J3 motion pairs."""
import json
import random
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.motion_process import recover_from_ric

PANEL_RESULTS = ROOT / 'research/historical-physical-evaluation/results'
VERIFIED_ARRAYS = Path('/disk4/jaehoon/physmard_verified_20261217/generated')
VIDEO_OUT = Path('/disk4/jaehoon/physmard_verified_20261217/visuals')
ARRAYS = Path('/disk3/jaehoon/physmard_recovery_closeout_20261203/evaluation_assets/dev_generated')
EVAL_SOURCE = Path('/tmp/physmard_validation_source_20261203/utils/eval_mean_std/t2m')
EDGES = [(0,1),(0,2),(0,3),(1,4),(2,5),(3,6),(4,7),(5,8),(6,9),(9,10),(9,11),(9,12),(12,13),(12,14),(12,15),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21)]


def load_joints(arm, indices):
    path = (VERIFIED_ARRAYS / arm / 'generated_dev_panel_256.npz' if arm.startswith('Verified_') else ARRAYS / arm / 'generated_dev_panel_256.npz')
    z = np.load(path, allow_pickle=False)
    mean = np.load(EVAL_SOURCE/'eval_mean.npy').astype(np.float32)
    std = np.load(EVAL_SOURCE/'eval_std.npy').astype(np.float32)
    physical = z['normalized_motions'][indices] * std[None,None] + mean[None,None]
    return recover_from_ric(torch.from_numpy(physical).float(), 22).numpy(), z['lengths'][indices]


def project(points):
    return np.stack((points[...,0] - .35*points[...,2], points[...,1] + .35*points[...,2]), axis=-1)


def main():
    selected = json.loads((PANEL_RESULTS/'video_selection_preregistered.json').read_text())['items']
    indices = np.asarray([int(row['panel_index']) for row in selected])
    original, lengths_a = load_joints('Original_released', indices)
    corrected, lengths_b = load_joints('Verified_J3_EMA', indices)
    out = VIDEO_OUT
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026121702)
    answer, clips = [], []
    for i, item in enumerate(selected):
        corrected_left = bool(rng.getrandbits(1))
        motions = [corrected[i], original[i]] if corrected_left else [original[i], corrected[i]]
        names = ['Verified_J3_EMA', 'Original_released'] if corrected_left else ['Original_released', 'Verified_J3_EMA']
        n = min(int(lengths_a[i]), int(lengths_b[i]))
        motions = [m[:n] for m in motions]
        allj = np.concatenate(motions, axis=0)
        proj = project(allj)
        lo = proj.min(axis=(0,1)) - np.array([.35,.25])
        hi = proj.max(axis=(0,1)) + np.array([.35,.25])
        xlo,xhi = np.percentile(allj[...,0],[1,99]); zlo,zhi=np.percentile(allj[...,2],[1,99])
        feet=np.concatenate([m[:,[7,8,10,11],:] for m in motions],axis=0)
        flo=project(feet).min(axis=(0,1))-np.array([.15,.12]); fhi=project(feet).max(axis=(0,1))+np.array([.15,.12])
        fig,axes=plt.subplots(2,2,figsize=(12.8,7.2),dpi=100)
        colors=['#365f9d','#ba5a3a']; body_lines=[]; body_points=[]; foot_lines=[]; foot_points=[]
        for col,label in enumerate(('A','B')):
            ax=axes[0,col];ax.set_title(label);ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.grid(alpha=.15)
            ax.set_xlabel('world x / depth');ax.set_ylabel('height / depth')
            for gx in np.linspace(xlo,xhi,7):
                q=project(np.asarray([[gx,0,zlo],[gx,0,zhi]]));ax.plot(q[:,0],q[:,1],color='#c3c3c3',lw=.6,zorder=0)
            for gz in np.linspace(zlo,zhi,7):
                q=project(np.asarray([[xlo,0,gz],[xhi,0,gz]]));ax.plot(q[:,0],q[:,1],color='#c3c3c3',lw=.6,zorder=0)
            body_lines.append([ax.plot([],[],color=colors[col],lw=2,solid_capstyle='round')[0] for _ in EDGES])
            body_points.append(ax.scatter([],[],s=9,c=colors[col],zorder=3))
            ax=axes[1,col];ax.set_xlim(flo[0],fhi[0]);ax.set_ylim(flo[1],fhi[1]);ax.set_aspect('equal');ax.grid(alpha=.18);ax.set_title('Feet / fixed ground plane');ax.set_xlabel('world x / depth');ax.set_ylabel('height / depth')
            for gx in np.linspace(xlo,xhi,7):
                q=project(np.asarray([[gx,0,zlo],[gx,0,zhi]]));ax.plot(q[:,0],q[:,1],color='#aaaaaa',lw=.7,zorder=0)
            for gz in np.linspace(zlo,zhi,7):
                q=project(np.asarray([[xlo,0,gz],[xhi,0,gz]]));ax.plot(q[:,0],q[:,1],color='#aaaaaa',lw=.7,zorder=0)
            foot_lines.append([ax.plot([],[],color=c,lw=4)[0] for c in ('#365f9d','#ba5a3a')])
            foot_points.append(ax.scatter([],[],s=22,color=(0.13,0.13,0.13),zorder=3))
        fig.suptitle(f"{item['category']} — synchronized at 20 fps",fontsize=13);fig.tight_layout(rect=(0,0,1,.95))
        path=out/f'ab_{i+1:02d}.mp4'; writer=FFMpegWriter(fps=20,codec='libx264',bitrate=2200,extra_args=['-pix_fmt','yuv420p'])
        with writer.saving(fig,str(path),dpi=100):
            for t in range(n):
                for col,motion in enumerate(motions):
                    points=project(motion[t])
                    for k,(a,b) in enumerate(EDGES): body_lines[col][k].set_data(points[[a,b],0],points[[a,b],1])
                    body_points[col].set_offsets(points)
                    f=project(motion[t,[7,10,8,11],:])
                    for k,(a,b) in enumerate(((0,1),(2,3))): foot_lines[col][k].set_data(f[[a,b],0],f[[a,b],1])
                    foot_points[col].set_offsets(f)
                writer.grab_frame()
        plt.close(fig)
        answer.append({'file':path.name,'A':names[0],'B':names[1],'panel_index':int(item['panel_index']),'motion_id':item['motion_id']})
        clips.append({'file':path.name,'panel_index':int(item['panel_index']),'category':item['category'],'caption':item['caption'],'frames':n,'fps':20,'camera':'shared fixed orthographic x-z view','ground_plane':'y=0'})
        print('rendered',path.name,flush=True)
    (out/'clip_manifest.json').write_text(json.dumps({'selection':'preregistered fixed panel cases','clips':clips},indent=2,ensure_ascii=False)+'\n')
    (out/'ANSWER_KEY.json').write_text(json.dumps({'model_mapping':answer},indent=2)+'\n')
    package=VIDEO_OUT/'verified_visual_comparisons.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.glob('*.mp4')): z.write(path,path.name)
        z.write(out/'clip_manifest.json','clip_manifest.json')


if __name__ == '__main__': main()
