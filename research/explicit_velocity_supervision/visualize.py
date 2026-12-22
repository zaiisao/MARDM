"""Fixed-source matched world trajectories for initial, projection and explicit models."""
import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.upstream_aligned_continuation.run import Setup,CACHE
from research.complete_root_velocity_oracle.run import load_start
from research.joint_velocity_conditioning.diagnostics import prepare_panel
from utils.motion_process import recover_from_ric
from verification.direct_consolidation.archived_metrics import BONES

@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:2')
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();s=Setup(torch.device(a.device),0.);s.m.eval();load_start(s)
    net=s.m.DiffMLPs.net;vp=net.enable_root_velocity().weight
    val=torch.load(CACHE/'val_data.pt',map_location='cpu',weights_only=False)
    start,batch,raw,ref,lens,st,v,ov,txt,g,_=prepare_panel(s,val)[0]
    l=lens//4;T=int(l.max())*4;v=v[:,:T];st=st[...,:T]
    worlds={'Recorded':ref[:,:T]}
    for kind in ('Initial','Projection only','Explicit','Explicit zero'):
        if kind=='Projection only':
            vp.copy_(torch.load('research/complete_root_velocity_oracle/results/velocity_01000.pt',
                map_location=s.d,weights_only=False)['velocity_weight'])
        if kind=='Explicit':
            ck=torch.load(a.run/'checkpoint.pt',map_location='cpu',weights_only=False)
            net.load_state_dict(ck['network'],strict=False);del ck
        cond=torch.zeros_like(v) if kind=='Explicit zero' else v
        torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
        pri=torch.rand(len(batch),int(l.max()),device=s.d)
        z=s.m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=pri,root_velocity=cond)
        worlds[kind]=recover_from_ric(s.ae.decode_for_valid_lengths(z,l)*s.sd+s.mu,22)
    a.out.mkdir(parents=True,exist_ok=True)
    for j in range(min(3,len(batch))):
        L=int(lens[j]);fig,axes=plt.subplots(4,4,figsize=(13,10))
        for row,(kind,w) in enumerate(list(worlds.items())[1:]):
            world=w[j,:L].cpu().numpy();reference=worlds['Recorded'][j,:L].cpu().numpy()
            for col,joint in enumerate((0,10,11)):
                ax=axes[row,col]
                ax.plot(reference[:,joint,0],reference[:,joint,2],color='black',lw=1,label='recorded')
                ax.plot(world[:,joint,0],world[:,joint,2],color='steelblue',lw=1,label='generated')
                ax.set_title(('Root','Left toe','Right toe')[col]+' · '+kind)
                ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
            ax=axes[row,3];pose=world[L//2]-world[L//2,0]
            for x,y in BONES:ax.plot(pose[[x,y],0],pose[[x,y],1],color='steelblue')
            ax.set_xlim(-1,1);ax.set_ylim(-1,1);ax.set_aspect('equal');ax.axis('off')
            ax.set_title('Mid-frame pose')
        fig.suptitle('Source '+batch[j]['source']);fig.tight_layout()
        fig.savefig(a.out/f"source_{batch[j]['source']}.png",dpi=110);plt.close(fig)
    np.savez_compressed(a.run/'visual_examples.npz',lengths=lens.cpu().numpy(),
        **{k.replace(' ','_'):w.cpu().numpy() for k,w in worlds.items()})
if __name__=='__main__':main()
