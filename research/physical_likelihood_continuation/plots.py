"""Matched residual calibration, root/foot coordination, timing and animation."""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from research.physical_likelihood_continuation.common import STORE,OUT,ROOT
from research.full_dataset_contact_diffusion_recovery import figures as f
from research.full_dataset_contact_diffusion_recovery.evaluate import BONES,PAT
from models.foot_contact.geometry import support_point_positions
from models.foot_contact.semantics import support_indices,STICK

OLD=Path('/disk3/jaehoon/full_dataset_contact_diffusion_recovery_20261221')
def collect(store,tag,mode):
    mu=torch.tensor(np.load(f.DATA/'Mean.npy')[:67],dtype=torch.float32)
    sd=torch.tensor(np.load(f.DATA/'Std.npy')[:67],dtype=torch.float32)
    result={}
    # Match the three-digit batch field exactly, avoiding raw/reversed suffixes.
    for path in sorted((store/'generation').glob(f'{tag}_[0-9][0-9][0-9]_{mode}.npz')):
        data=np.load(path);motion=torch.from_numpy(data['motion']);lengths=data['lengths']
        world=f.recover_from_ric(motion*sd+mu,22)
        for j,L in enumerate(lengths):
            result[int(data['start'])+j]=(world[j,:L],torch.from_numpy(data['geometry'][j]),
                                          torch.from_numpy(data['states'][j,:,:L]))
    return result
def standardized(w,g,s,sc):
    h,p,v,tc,ground=f.residuals(w,g,s)
    flat=(s==1)|(s==2)
    hs=torch.where(s==0,sc['air_height_sd'],sc['contact_height_sd'])
    ps=torch.where(flat,sc['flat_pitch_sd'],sc['other_pitch_sd'])
    vs=torch.where(tc==0,sc['stick_speed_sd'],torch.where(tc==1,sc['slide_speed_sd'],sc['free_speed_sd']))
    vals={'air_height':(h/hs)[s==0], 'contact_height':(h/hs)[s!=0],
          'flat_pitch':(p/ps)[flat], 'other_pitch':(p/ps)[~flat]}
    for c,name in enumerate(('stick','slide','free')):
        for axis in range(2):vals[name+('_x' if axis==0 else '_z')]=(v/vs[...,None])[tc==c][:,axis]
    return vals,ground

def coordination(w,g,s):
    from models.foot_contact.semantics import classify_contact_transitions
    a=w[:,[7,8]].transpose(0,1);t=w[:,[10,11]].transpose(0,1)
    pts=support_point_positions(a,t,g.reshape(2,6))
    ix=support_indices(s[:,1:]);dest=ix[...,None,None].expand(-1,-1,1,3)
    foot=(pts[:,1:].gather(2,dest)-pts[:,:-1].gather(2,dest)).squeeze(2)[...,[0,2]]*20
    root=(w[1:,0]-w[:-1,0])[:,[0,2]]*20
    root=root[None].expand(2,-1,-1);rel=foot-root
    mask=classify_contact_transitions(s[:,:-1],s[:,1:])==STICK
    if not mask.any():return dict(stick_edges=0,cancellation=None,root_speed=None,relative_speed=None,foot_speed=None)
    den=root.norm(dim=-1)+rel.norm(dim=-1)
    return dict(stick_edges=int(mask.sum()),
        cancellation=float((1-foot.norm(dim=-1)/den.clamp_min(1e-6))[mask].mean()),
        root_speed=float(root.norm(dim=-1)[mask].mean()),
        relative_speed=float(rel.norm(dim=-1)[mask].mean()),foot_speed=float(foot.norm(dim=-1)[mask].mean()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--step',type=int,default=5000);a=p.parse_args()
    torch.set_num_threads(2)
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    sc=json.loads((ROOT/'research/full_dataset_frozen_likelihood/SUMMARY.json').read_text())['scales']['C_full_frozen']
    specs=[('Recorded',OLD,'10000_cfg1_n18','recorded'),('AE',OLD,'10000_cfg1_n18','ae'),
           ('P0',OLD,'00000_cfg1_n18','correct'),('J3',OLD,'J3_cfg1_n18','correct'),
           ('Reconstruction',OLD,'10000_cfg1_n18','correct'),
           ('Physical',STORE,f'{a.step:05d}_cfg1_n18','correct')]
    sets={name:collect(store,tag,mode) for name,store,tag,mode in specs}
    if any(not data for data in sets.values()):raise RuntimeError('Missing saved generation arrays')
    distributions={};coord={}
    for name,data in sets.items():
        pools={};coord[name]={}
        for i,(w,g,s) in data.items():
            vals,_=standardized(w,g,s,sc)
            for k,v in vals.items():pools.setdefault(k,[]).extend(v.tolist())
            coord[name][str(i)]=coordination(w,g,s)
        distributions[name]={}
        for k,v in pools.items():
            x=np.asarray(v)
            distributions[name][k]=dict(n=len(x),mean=float(x.mean()) if len(x) else None,
                sd=float(x.std()) if len(x) else None,coverage_1_96=float((abs(x)<=1.96).mean()) if len(x) else None)
    (OUT/'residual_statistics.json').write_text(json.dumps(distributions,indent=2)+'\n')
    (OUT/'coordination.json').write_text(json.dumps(coord,indent=2)+'\n')
    keys=['air_height','contact_height','flat_pitch','other_pitch','stick_x','stick_z','slide_x','slide_z','free_x','free_z']
    fig,axes=plt.subplots(5,2,figsize=(13,15),constrained_layout=True)
    bins=np.linspace(-5,5,81);x=np.linspace(-5,5,300)
    for ax,key in zip(axes.flat,keys):
        ax.plot(x,np.exp(-x*x/2)/np.sqrt(2*np.pi),'k--',lw=1,label='Virtual Gaussian')
        for name,data in sets.items():
            vs=[]
            for w,g,s in data.values():
                v,_=standardized(w,g,s,sc);vs.extend(v[key].tolist())
            if vs:ax.hist(vs,bins=bins,weights=np.full(len(vs),1/(len(vs)*(bins[1]-bins[0]))),histtype='step',label=name)
        ax.set_title(key.replace('_',' '));ax.set_xlabel('Standardized residual')
    axes.flat[0].legend(fontsize=8);fig.savefig(folder/'standardized_residuals.png',dpi=130);plt.close(fig)
    pan=json.loads((ROOT/'research/full_dataset_contact_diffusion_recovery/eval_panel_18.json').read_text())
    chosen=[]
    for pat in PAT[:3]:
        for r in pan:
            if r['index'] not in chosen and __import__('re').search(pat,r['caption'],__import__('re').I):
                chosen.append(r['index']);break
    animdir=STORE/'animations';animdir.mkdir(exist_ok=True);manifest=[]
    import hashlib
    for i in chosen:
        fig,axes=plt.subplots(3,1,figsize=(10,4),constrained_layout=True)
        for ax,name in zip(axes,('Recorded','Reconstruction','Physical')):
            w,g,s=sets[name][i];*_,ground=f.residuals(w,g,s)
            ax.imshow(torch.cat((s!=0,ground),0).numpy(),aspect='auto',interpolation='nearest',
                      extent=[0,len(w)/20,3.5,-.5],vmin=0,vmax=1,cmap='Blues')
            ax.set_yticks(range(4));ax.set_yticklabels(['Plan L','Plan R','Ground L','Ground R']);ax.set_title(name)
        axes[-1].set_xlabel('Seconds');fig.savefig(folder/f'timing_{i:02d}.png',dpi=120);plt.close(fig)
        names=('Recorded','Reconstruction','Physical');ws=[sets[n][i][0].numpy() for n in names]
        L=min(map(len,ws));allw=np.concatenate([w.reshape(-1,3) for w in ws])
        lo,hi=np.quantile(allw[:,0],[.01,.99])
        fig,axes=plt.subplots(1,3,figsize=(10,3.5),constrained_layout=True)
        for ax,name in zip(axes,names):
            ax.set_xlim(lo-.3,hi+.3);ax.set_ylim(-.2,2.2);ax.set_aspect('equal');ax.set_title(name)
        lines=[[ax.plot([],[],'-',lw=2)[0] for _ in BONES] for ax in axes]
        def frame(t):
            for w,ls in zip(ws,lines):
                for line,(a,b) in zip(ls,BONES):line.set_data(w[t,[a,b],0],w[t,[a,b],1])
            return []
        path=animdir/f'motion_{i:02d}.gif'
        FuncAnimation(fig,frame,frames=range(0,L,3),interval=140,blit=False).save(path,writer=PillowWriter(fps=7))
        plt.close(fig);manifest.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (folder/'animation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
