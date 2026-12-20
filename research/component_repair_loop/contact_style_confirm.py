"""Confirm the frozen style mixture and its text sensitivity on fresh sources."""
from common import *
from contact_style import unpack,scores
from contact_prior_dispersion import stats
def main():
 torch.set_num_threads(2);z=dict(np.load(STORE/'contact_confirmation_I.npz'))
 w=torch.load(STORE/'contact_style.pt',weights_only=True)
 out={}
 for name,(off,mix) in dict(native=(torch.zeros(1),torch.zeros(1)),**w).items():
  def likelihood(v):
   data=unpack(v);init=torch.tensor(v['init']).log_softmax(-1)
   y=torch.tensor(v['paths'])[:,:,0].long()
   initial=init.gather(-1,y[...,None]).squeeze(-1).sum(-1)
   return (torch.logsumexp(scores(data,off)+mix,1)+initial)/(2*data[-1])
  good=likelihood(z)
  bad=likelihood(dict(z,edges=z['shuffled_edges'],init=z['shuffled_init']))
  out[name]=dict(score=good.numpy(),text=(good-bad).numpy())
 result=dict(score_gain={b:ci(out['mixture']['score']-out[b]['score']) for b in ('native','single')},
  text_advantage={k:ci(v['text']) for k,v in out.items()},
  text_advantage_change=ci(out['mixture']['text']-out['native']['text']),
  scope='Fresh source-disjoint model-derived paths. Text shuffled while geometry is fixed.')
 # Reuse the exact sampling and coverage procedure used in development.
 from contact_style import sample
 target=stats(z['paths'][:,None],z['lengths'])[:,0]
 weights=dict(native=(torch.zeros(1),torch.zeros(1)),**w);metrics={}
 names=['left','right','alternation','switch','phase','laterality']
 for k,(off,mix) in weights.items():
  p=stats(sample(z,off,mix),z['lengths']);lo,hi=np.quantile(p,[.05,.95],axis=1)
  metrics[k]={name:dict(coverage=ci(((target[:,j]>=lo[:,j])&(target[:,j]<=hi[:,j])).astype(float)),
   absolute_error=ci(np.abs(p[:,:,j].mean(1)-target[:,j]))) for j,name in enumerate(names)}
 result['metrics']=metrics
 result['gate_pass']=bool(all(v['ci95'][0]>0 for v in result['score_gain'].values()) and
  result['text_advantage_change']['ci95'][0]>=-.001 and
  all(abs(metrics['mixture'][k]['coverage']['mean']-.9)<abs(metrics['native'][k]['coverage']['mean']-.9) for k in ('switch','alternation')) and
  all(metrics['mixture'][k]['absolute_error']['mean']-metrics['native'][k]['absolute_error']['mean']<=.05 for k in names))
 dump(HERE/'results/contact_style_confirmation_I.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
