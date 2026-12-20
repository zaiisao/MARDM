"""Test the phase-mixture learning algorithm on its own identifiable synthetic process."""
from common import *
from contact_gait_phase import *
def main():
 torch.set_num_threads(2);torch.manual_seed(20261227)
 n=256;length=120
 # Normalized, persistent binary-ground transitions embedded in seven states.
 base=torch.full((n,2,195,7,7),-8.)
 for s in range(7):
  base[:,:,:,s,0]=torch.log(torch.tensor(.15 if s else .78))
  base[:,:,:,s,1]=torch.log(torch.tensor(.85 if s else .22))
 base=base.log_softmax(-1)
 init=torch.full((n,2,7),-8.);init[:,:,0]=0.;init[:,:,1]=0.;init=init.log_softmax(-1)
 z=dict(edges=base.numpy(),init=init.numpy(),lengths=np.full(n,length))
 # Draw one path per source from the known phase mixture.
 z['paths']=draw(z,np.arange(n),1.5,1.75)[:,0]
 p=torch.tensor(z['paths']);l=torch.tensor(z['lengths']);e=base
 amp,freq=fit_data(p[:192],l[:192],e[:192])
 a=path_scores(p[192:],l[192:],e[192:],amp,freq)
 zero=path_scores(p[192:],l[192:],e[192:],0.,freq)
 oracle=path_scores(p[192:],l[192:],e[192:],1.5,1.75)
 out=dict(true_amplitude=1.5,true_frequency_hz=1.75,estimated_amplitude=amp,estimated_frequency_hz=freq,
  score_gain_per_transition=ci(((a-zero)/(2*(l[192:]-1))).numpy()),
  oracle_gap_per_transition=ci(((oracle-a)/(2*(l[192:]-1))).numpy()),
  scope='Synthetic correctly specified phase-mixture process, 192 fit and 64 held-out paths. Not real contact validation.')
 dump(HERE/'results/contact_gait_synthetic.json',out);print(json.dumps(out))
if __name__=='__main__':main()
