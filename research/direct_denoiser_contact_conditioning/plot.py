"""Plot paired native effects and teacher-forced pathway response."""
from research.direct_denoiser_contact_conditioning.analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
    data=read(HERE/'paired_results.json');dest=HERE/'figures';dest.mkdir(exist_ok=True)
    names=['contact_event_f1_100ms','stick_cm_s','penetration_cm','root_travel_m','swing_speed_m_s','text_cosine']
    fig,axes=plt.subplots(2,3,figsize=(10,5.5))
    for ax,k in zip(axes.flat,names):
        item=data['native']['correct'][k]['delta'];v=item['mean'];lo,hi=item['ci95']
        ax.errorbar([0],[v],yerr=[[v-lo],[hi-v]],fmt='o',capsize=4)
        ax.axhline(0,color='gray',lw=1);ax.set_title(k.replace('_',' '),fontsize=9);ax.set_xticks([0],['2000 − baseline'])
    fig.suptitle('Native generation, paired source differences with 95% bootstrap intervals')
    fig.tight_layout();fig.savefig(dest/'native_effects.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    for ax,k in zip(axes,['projection_change','adaln_change','latent_change']):
        for mode in ('shifted','side_swapped','slide_swapped'):
            vals=[data['teacher'][f'1.0_{t}_{mode}'][k]['candidate']['mean'] for t in (0,12,25,49)]
            ax.plot([0,12,25,49],vals,marker='o',label=mode)
        ax.set(title=k.replace('_',' '),xlabel='Diffusion timestep')
    axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(dest/'teacher_response.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
