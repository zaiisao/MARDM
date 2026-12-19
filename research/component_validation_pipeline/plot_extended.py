"""Plot paired intervention contrasts with source-bootstrap intervals."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 d=json.loads((HERE/'results'/'extended_summary.json').read_text())
 fig,axes=plt.subplots(1,3,figsize=(13,4.1),constrained_layout=True)
 panels=[('native49_reference minus native49_generated','Native reference context'),
         ('q25_reference minus gaussian25_reference','q25 vs Gaussian25'),
         ('fullmask_q25_reverse minus fullmask_q25_direct','Reverse vs direct')]
 for ax,(effect,title) in zip(axes,panels):
  for i,key in enumerate(('diagnostic_P0','diagnostic_J3','new40_P0','new40_J3')):
   v=d['factorial_'+key]['effects'][effect]['stick_cm_s']
   mu=v['mean'];lo,hi=v['ci95']
   ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=3,color=('tab:blue' if 'P0' in key else 'tab:orange'))
  ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(4));ax.set_yticklabels(['24 P0','24 J3','40 P0','40 J3'])
  ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Paired sticking speed difference (cm/s)')
 fig.savefig(HERE/'figures'/'context_reverse_contrasts.png',dpi=140);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(13,4.1),constrained_layout=True)
 for ax,metric,title in zip(axes,('timing_height_m','lateral_height_m','slide_root_m'),
                             ('Hop timing response','Unilateral response','Slide − stick root travel')):
  for i,key in enumerate(('diagnostic_P0','diagnostic_J3','new40_P0','new40_J3')):
   v=d['feasible_'+key][metric];mu=v['mean'];lo,hi=v['ci95']
   ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=3,color=('tab:blue' if 'P0' in key else 'tab:orange'))
  ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(4));ax.set_yticklabels(['24 P0','24 J3','40 P0','40 J3'])
  ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Paired difference (m)')
 fig.savefig(HERE/'figures'/'feasible_plan_contrasts.png',dpi=140);plt.close(fig)
if __name__=='__main__':
 main()
 dump(STORE/'extended_plots_complete.json',dict(status='complete'))
