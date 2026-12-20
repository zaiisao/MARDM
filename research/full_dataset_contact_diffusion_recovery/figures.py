"""Render fixed-plan residual distributions, contact timelines and matched motion GIFs."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from research.full_dataset_contact_diffusion_recovery.common import OUT,STORE,DATA,recover_from_ric
from research.full_dataset_contact_diffusion_recovery.evaluate import BONES,PAT
from models.foot_contact.geometry import support_point_positions,foot_frame,flat_ankle_to_toe_angle
from models.foot_contact.semantics import classify_contact_transitions,support_indices,STICK,SLIDE
def collect(tag,mode):
    mu=torch.tensor(np.load(DATA/'Mean.npy')[:67],dtype=torch.float32)
    sd=torch.tensor(np.load(DATA/'Std.npy')[:67],dtype=torch.float32)
    result={}
    for p in sorted((STORE/'generation').glob(f'{tag}_*_{mode}.npz')):
        f=np.load(p);motion=torch.from_numpy(f['motion']);l=f['lengths']
        world=recover_from_ric(motion*sd+mu,22)
        for j,L in enumerate(l):
            result[int(f['start'])+j]=(world[j,:L],torch.from_numpy(f['geometry'][j]),
                                      torch.from_numpy(f['states'][j,:,:L]))
    return result
def residuals(w,g,s):
    a=w[:,[7,8]].transpose(0,1);t=w[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,t,g.reshape(2,6));ix=support_indices(s)
    chosen=pts.gather(2,ix[...,None,None].expand(-1,-1,1,3)).squeeze(2)
    _,_,_,p=foot_frame(a,t);p=p[...,0]
    flat=(s==1)|(s==2);ft=flat_ankle_to_toe_angle(g.reshape(2,6))[:,None]
    sc=json.loads(Path(OUT.parent/'full_dataset_frozen_likelihood'/'SUMMARY.json').read_text())['scales']['C_full_frozen']
    h=chosen[...,1]-torch.where(s==0,torch.full_like(p,sc['air_height_mean']),torch.zeros_like(p))
    pitch=p-torch.where(flat,ft,torch.full_like(p,sc['other_pitch_mean']))
    dst=ix[:,1:,None,None].expand(-1,-1,1,3)
    v=(pts[:,1:].gather(2,dst)-pts[:,:-1].gather(2,dst)).squeeze(2)[...,[0,2]]*20
    tc=classify_contact_transitions(s[:,:-1],s[:,1:])
    ground=(pts[...,1].min(-1).values.abs()<=.04)
    return h,pitch,v,tc,ground
def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',default='10000_cfg1_n18');args=p.parse_args()
    torch.set_num_threads(2)
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    tags=[('00000_cfg1_n18','correct','P0'),('J3_cfg1_n18','correct','J3'),
          (args.tag,'correct','Trained'),(args.tag,'recorded','Recorded'),(args.tag,'ae','AE')]
    allsets={label:collect(tag,mode) for tag,mode,label in tags}
    if any(not x for x in allsets.values()):raise RuntimeError('Missing generation arrays')
    fig,axes=plt.subplots(3,3,figsize=(13,9),constrained_layout=True)
    bins=[np.linspace(-.15,.25,81),np.linspace(-1.5,1.5,81),np.linspace(-1.5,1.5,81)]
    hist={}
    for label,items in allsets.items():
        heights=[];pitch=[];vel=[[],[],[]];hist[label]={}
        for i,(w,g,s) in items.items():
            h,p,v,tc,_=residuals(w,g,s)
            heights.extend(h.flatten().tolist());pitch.extend(p.flatten().tolist())
            for c in range(3):vel[c].extend(v[tc==c][:,0].tolist())
            hist[label][str(i)]=dict(height_rms_m=float(h.square().mean().sqrt()),
                  pitch_rms_rad=float(p.square().mean().sqrt()),
                  velocity_rms_m_s=float(v.square().mean().sqrt()))
        for col,values in enumerate((heights,pitch,vel[0])):
            if len(values):axes[0,col].hist(values,bins=bins[col],density=True,histtype='step',label=label)
        for row in (1,2):
            values=vel[row]
            if len(values):axes[row,0].hist(values,bins=bins[2],density=True,histtype='step',label=label)
    for ax,title in zip(axes.flat,['Height residual (m)','Pitch residual (rad)','STICK velocity X (m/s)',
            'SLIDE velocity X (m/s)','Unused','Unused','FREE velocity X (m/s)','Unused','Unused']):
        ax.set_title(title)
    for r in (1,2):
        for c in (1,2):axes[r,c].set_visible(False)
    for ax in [axes[0,0],axes[0,1],axes[0,2],axes[1,0],axes[2,0]]:ax.legend(fontsize=8)
    fig.savefig(folder/'residual_distributions.png',dpi=130);plt.close(fig)
    (folder/'residual_cases.json').write_text(json.dumps(hist,indent=2)+'\n')
    manifest=json.loads((OUT/'eval_panel_18.json').read_text())
    selected=[]
    for pat in PAT[:3]:
        for r in manifest:
            if r['index'] not in selected and __import__('re').search(pat,r['caption'],__import__('re').I):
                selected.append(r['index']);break
    for idx in selected:
        fig,ax=plt.subplots(3,1,figsize=(10,4),constrained_layout=True)
        for axis,label in zip(ax,('P0','Trained','Recorded')):
            w,g,s=allsets[label][idx];*_,ground=residuals(w,g,s)
            axis.imshow(torch.cat((s!=0,ground),0).numpy(),aspect='auto',interpolation='nearest',
                         extent=[0,len(w)/20,3.5,-.5],vmin=0,vmax=1,cmap='Blues')
            axis.set_yticks(range(4),labels=['Plan L','Plan R','Measured L','Measured R'])
            axis.set_title(label)
        ax[-1].set_xlabel('Seconds')
        fig.savefig(folder/f'timing_{idx:02d}.png',dpi=120);plt.close(fig)
    gifs=STORE/'animations';gifs.mkdir(exist_ok=True);files=[]
    for idx in selected:
        labels=('Recorded','P0','Trained')
        worlds=[allsets[label][idx][0].numpy() for label in labels]
        L=min(len(w) for w in worlds)
        fig,axes=plt.subplots(1,3,figsize=(10,3.5),constrained_layout=True)
        allw=np.concatenate([w.reshape(-1,3) for w in worlds]);lo,hi=np.quantile(allw[:,0],[.01,.99])
        for ax,label in zip(axes,labels):
            ax.set_xlim(lo-.3,hi+.3);ax.set_ylim(-.2,2.2);ax.set_aspect('equal');ax.set_title(label)
        lines=[[ax.plot([],[],'-',lw=2)[0] for _ in BONES] for ax in axes]
        def frame(t):
            for w,ls in zip(worlds,lines):
                for line,(a,b) in zip(ls,BONES):line.set_data(w[t,[a,b],0],w[t,[a,b],1])
            return []
        anim=FuncAnimation(fig,frame,frames=range(0,L,3),interval=140,blit=False)
        path=gifs/f'motion_{idx:02d}.gif';anim.save(path,writer=PillowWriter(fps=7));plt.close(fig)
        files.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (folder/'animation_manifest.json').write_text(json.dumps(files,indent=2)+'\n')
if __name__=='__main__':main()
