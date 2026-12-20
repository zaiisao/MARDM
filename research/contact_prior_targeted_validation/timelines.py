"""Predetermined first matched draw for each controlled prompt, plus event summaries."""
import json
from pathlib import Path
import numpy as np
import torch,clip
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from research.region_balanced_contact_training.train import STORE,SEEDS,data_cache,build
from research.fixed_geometry_contact.models_abc import load_smpl_buffers
from research.fixed_geometry_contact.train_and_eval_abc import compute_feature_stats
from research.region_balanced_contact_training.eval_prior import n,sample
from research.contact_prior_targeted_validation.diagnose import TEMP,PAIRS,CONTROLS
OUT=Path(__file__).parent
@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0';tr,_=data_cache(d)
    feat,sd=compute_feature_stats(tr);mean,cov,*_=load_smpl_buffers()
    enc,_=clip.load('ViT-B/32',device=d,jit=False);enc.eval()
    prompts=TEMP+ [p.format(s=s) for p in PAIRS['balance'][:1]+PAIRS['hop'][:1] for s in ('left','right')]+CONTROLS
    txt=enc.encode_text(clip.tokenize(prompts,truncate=True).to(d)).float()
    results={};shown=[]
    for seed in SEEDS:
        for stage in (1,2):
            m=build('A',mean,cov,feat,sd,d).eval()
            m.load_state_dict(torch.load(STORE/f'A_stage{stage}_{seed}.pt',map_location=d,weights_only=True))
            rr={}
            for j,prompt in enumerate(prompts):
                s=torch.tensor([0,1],device=d);i,e=m.contact_prior(txt[j:j+1].repeat(2,1),m.smpl_mean[s],s,120)
                u=np.random.default_rng(2718).random((2,64,120))
                paths=sample(n(i),n(e),u).transpose(1,0,2);g=paths!=0
                both=(~g[:,0] & ~g[:,1]);uni=g[:,0]^g[:,1]
                rr[prompt]=dict(ground=float(g.mean()),early_ground=float(g[:,:,:30].mean()),
                    late_ground=float(g[:,:,-30:].mean()),both_air=float(both.mean()),
                    unilateral=float(uni.mean()),
                    unilateral_switches_per_second=float(20*((uni[:,1:]) &
                       (g[:,0,1:]!=g[:,0,:-1])).mean()),
                    stick=float(np.isin(paths,[1,3,5]).mean()))
                if seed==3407 and stage==2:shown.append((prompt,paths[0].copy()))
            results[f'{seed}_stage{stage}']=rr
    (OUT/'controlled_temporal.json').write_text(json.dumps(results,indent=2)+'\n')
    cmap=ListedColormap(['#e9e9e9','#3366aa','#e69f00','#4477aa','#ddaa33','#66aacc','#bb7722'])
    fig,axes=plt.subplots(len(shown),1,figsize=(12,1.05*len(shown)),constrained_layout=True)
    for ax,(p,path) in zip(axes,shown):
        ax.imshow(path,aspect='auto',interpolation='nearest',cmap=cmap,vmin=0,vmax=6,extent=[0,6,1.5,-.5])
        ax.set_yticks([0,1]);ax.set_yticklabels(['L','R']);ax.set_ylabel(p,rotation=0,ha='right',va='center',fontsize=8)
        ax.yaxis.set_label_coords(-.02,.5)
    axes[-1].set_xlabel('Seconds (20 Hz); gray = airborne, blue = sticking, orange = sliding')
    fig.savefig(OUT/'bilateral_timelines.png',dpi=140);plt.close(fig)
if __name__=='__main__':main()
