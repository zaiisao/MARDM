"""Plot the scoped geometry gain and native generator screening effects."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 fig,axes=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
 g=read(HERE/'results/geometry_confirmation_A.json')['metrics']
 ax=axes[0];names=['Original','Mean adapter'];v=[g[k]['coverage'] for k in ('baseline','repair')]
 y=np.array([x['mean'] for x in v]);lo=np.array([x['ci95'][0] for x in v]);hi=np.array([x['ci95'][1] for x in v])
 ax.bar(names,y,color=['#64748b','#0f766e']);ax.errorbar(range(2),y,yerr=[y-lo,hi-y],fmt='none',color='black',capsize=4)
 ax.axhline(.95,linestyle='--',color='#b45309',label='Nominal 95%');ax.set_ylim(0,1);ax.set_ylabel('Posterior draw coverage');ax.set_title('Geometry · confirmation A');ax.legend(fontsize=8)
 ax=axes[1];files=[('Context','generator_development'),('Retimed','retimed_development'),('Local','paired_local_development'),('Shared noise','shared_noise_development')]
 items=[(n,read(HERE/'results'/f'{f}.json')['paired']['stick_cm_s']) for n,f in files if (HERE/'results'/f'{f}.json').exists()]
 for i,(n,v) in enumerate(items):
  y=v['mean'];a,b=v['ci95'];ax.errorbar(y,i,xerr=[[y-a],[b-y]],fmt='o',color='#0f766e',capsize=3)
 ax.set_yticks(range(len(items)),[n for n,_ in items]);ax.axvline(0,color='#64748b',linestyle='--')
 ax.set_xlabel('Sticking speed change (cm/s)');ax.set_title('Native generation · development')
 out=HERE/'figures';out.mkdir(exist_ok=True);fig.savefig(out/'repair_screen.png',dpi=140);plt.close(fig)
if __name__=='__main__':main()
