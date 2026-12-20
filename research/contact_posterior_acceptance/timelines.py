"""Predetermined worst-rate examples with at least ten expected class edges."""
import json,gzip
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.contact_posterior_acceptance.evaluate import OUT,positions,n,infer,CLASS,POINT
from research.region_balanced_contact_training.train import data_cache,build,STORE
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats,make_batch
from models.foot_contact.geometry import support_point_positions
@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0'
    tr,va=data_cache(d);feat,sd=compute_feature_stats(tr);mean,cov,*_=load_smpl_buffers()
    m=build('A',mean,cov,feat,sd,d).eval()
    m.load_state_dict(torch.load(STORE/'A_stage2_3407.pt',map_location=d,weights_only=True))
    raw=json.load(gzip.open(OUT/'cases.json.gz','rt'))['3407_stage2']
    selected=[]
    for cls,metric in [('STICK','moving_gt20_weight'),('STICK','above_5'),('FREE','stationary_le2_weight')]:
        def score(r):
            v=r['edge_class'][cls]
            if v['grounded_weight']<10:return -1
            return v['above_cm_s']['5'] if metric=='above_5' else v[metric]/v['grounded_weight']
        r=max(raw,key=lambda r:(score(r),-r['index']))
        selected.append((cls,metric,r['index'],score(r)))
    fig,axes=plt.subplots(len(selected),2,figsize=(12,8),constrained_layout=True)
    checks=[]
    for row,(cls,metric,idx,score) in enumerate(selected):
        a,z,l,s,txt=make_batch(va,[idx],d);g=m.smpl_mean[s];L=int(l[0])
        q,x=infer(m,a,z,g,l,txt,s)
        p=positions(n(a[0]),n(z[0]),n(g[0]))
        prod=n(support_point_positions(a,z,g))[0]
        checks.append(float(np.max(np.abs(p-prod))))
        vel=np.linalg.norm(np.diff(p[:,:,[0,2]],axis=0),axis=-1)*2000
        selected_speed=np.broadcast_to(vel[:,POINT][:,None,:],(L-1,7,7))
        ax,bx=axes[row]
        ax.plot(np.arange(1,L)/20,(x[0,:L-1]*selected_speed*(CLASS==0)).sum((1,2)),label='STICK weighted speed')
        ax.plot(np.arange(1,L)/20,vel[:,1],alpha=.55,label='pad speed')
        ax.set_title(f'{idx}: {cls} {metric} ({score:.3g})');ax.set_ylabel('cm/s');ax.legend(fontsize=8)
        bx.plot(np.arange(1,L)/20,x[0,:L-1,:, :][:,CLASS==0].sum(-1),label='STICK')
        bx.plot(np.arange(1,L)/20,x[0,:L-1,:, :][:,CLASS==1].sum(-1),label='SLIDE')
        bx.plot(np.arange(1,L)/20,x[0,:L-1,:, :][:,CLASS==2].sum(-1),label='FREE')
        bx.set_ylim(0,1);bx.set_ylabel('Posterior edge mass');bx.legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Seconds')
    fig.savefig(OUT/'failure_timelines.png',dpi=140);plt.close(fig)
    (OUT/'geometry_check.json').write_text(json.dumps(dict(selected=selected,
      max_numpy_production_position_difference_m=max(checks),
      scope='Three selected valid foot sequences, independent implementation of same rigid geometry'),indent=2)+'\n')
if __name__=='__main__':main()
