"""Render preselected caption-category examples with matched native baseline."""
from research.direct_denoiser_contact_conditioning.evaluate import *
import re,time
from research.full_dataset_contact_diffusion_recovery.evaluate import PAT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter
from research.full_dataset_contact_diffusion_recovery.evaluate import BONES
@torch.no_grad()
def main():
    torch.set_num_threads(2);d='cuda:0'
    rows=json.loads((HERE/'panel_manifest.json').read_text())['rows']
    ids=[]
    for pat in PAT:
        matches=[i for i,r in enumerate(rows) if re.search(pat,r['caption'],re.I)]
        if matches:ids.append(matches[0])
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen(d)
    a=Adapter(va,emb,teacher,ae,mu,sd,d);m=model_at(0,d)
    dest=HERE/'figures';dest.mkdir(exist_ok=True)
    for start in sorted({i//4*4 for i in ids}):
        rr=rows[start:start+4];z,l,txt,g,st,raw,lens=a.batch([tuple(r['entry']) for r in rr],seed_value=90017)
        torch.manual_seed(81000+start);torch.cuda.manual_seed_all(81000+start)
        priorities=torch.rand(len(l),z.shape[-1],device=d)
        lat=m.generate(txt,l,18,1.,geometry=g,contact_states=st,initial_priorities=priorities)
        base=world(decode(ae,lat.transpose(1,2),l),mu,sd).cpu().numpy()
        ref=world((raw-mu)/sd,mu,sd).cpu().numpy()
        candidate_path=STORE/'generation'/f'step_02000_{start:03d}.npz'
        for _ in range(120):
            if candidate_path.exists():break
            time.sleep(5)
        cand=np.load(candidate_path)['world']
        for i in ids:
            if i//4*4!=start:continue
            j=i-start;L=int(lens[j]);motions=[ref[j,:L],base[j,:L],cand[j,:L]]
            # Fixed oblique projection retains forward and lateral travel.
            xy=[np.stack((.8*w[...,0]+.6*w[...,2],w[...,1]),-1) for w in motions]
            points=np.concatenate([v.reshape(-1,2) for v in xy]);lo=points.min(0)-.15;hi=points.max(0)+.15
            fig,axes=plt.subplots(1,3,figsize=(10,3.5))
            lines=[]
            for ax,title in zip(axes,['Recorded','Step 10000 baseline','Direct contact']):
                ax.set(xlim=(lo[0],hi[0]),ylim=(min(-.1,lo[1]),hi[1]),title=title,aspect='equal')
                ax.axhline(0,color='gray',lw=.8);ax.grid(alpha=.15)
                lines.append([ax.plot([],[],color=('tab:blue' if k%2 else 'tab:orange'),lw=2)[0] for k in range(len(BONES))])
            fig.suptitle(rows[i]['caption'][:95],fontsize=9)
            def update(t):
                for v,ls in zip(xy,lines):
                    for (u,w),line in zip(BONES,ls):
                        line.set_data(v[t,[u,w],0],v[t,[u,w],1])
                return []
            anim=FuncAnimation(fig,update,frames=range(0,L,2),interval=100)
            anim.save(dest/f'example_{i:02d}.gif',writer=PillowWriter(fps=10),dpi=75)
            plt.close(fig)
            print('rendered',i,flush=True)
if __name__=='__main__':main()
