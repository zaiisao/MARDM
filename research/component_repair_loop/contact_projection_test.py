"""Validate a coherent chain projection on analytic, synthetic and sensor contracts."""
from common import *
from repairs.contact_projection import project_loading
from models.foot_contact.chain import chain_marginals,exact_edge_marginals
from models.foot_contact.geometry import flat_ankle_to_toe_angle,support_point_positions
from contact_loading_readout import features
from scipy.special import expit

def readout(z):
 x=features(z);w=read(HERE/'repairs/contact_loading_v1.json')
 return torch.tensor(expit(((x-np.array(w['mean']))/np.array(w['scale']))@np.array(w['coef'])+w['intercept']))
def analytic():
 torch.manual_seed(19);d=torch.float64;b,t,k=2,6,7
 init=torch.randn(b,k,dtype=d);frame=torch.randn(b,t,k,dtype=d);edge=torch.randn(b,t-1,k,k,dtype=d)
 lengths=torch.tensor([6,4]);lam=torch.randn(b,t,dtype=d)
 true=frame+lam[...,None]*(torch.arange(k)>0)
 target,_=chain_marginals(init,true,edge,lengths);p=target[...,1:].sum(-1)
 shifted,g,err=project_loading(init,frame,edge,lengths,p)
 valid=torch.arange(t)[None]<lengths[:,None]
 diff=float((g[valid]-target[valid]).abs().max())
 assert diff<2e-4,(diff,err)
 return dict(max_marginal_error=err,max_state_error=diff)
def sensor():
 z=dict(np.load(STORE/'sensor_development.npz'));p=readout(z)
 init,prior,frame,vel=[torch.tensor(z[k]).flatten(0,1) for k in ('init','prior','frame','velocity')]
 lens=torch.full((len(init),),40,dtype=torch.long);p=p.reshape(-1,40)
 base,xb=exact_edge_marginals(init,frame,prior+vel,lens)
 shifted,g,err=project_loading(init,frame,prior+vel,lens,p)
 _,xr=exact_edge_marginals(init,shifted,prior+vel,lens)
 # Expected original physical score per frame, including edge factors.
 def physical(a,x):return ((a*frame).sum((1,2))+(x*vel).sum((1,2,3)))/40
 delta=physical(g,xr)-physical(base,xb)
 return dict(max_loading_error=err,physical_score_change=ci(delta.numpy()),
  scope='S7 frozen loading targets; physical factor expectation only, n counts feet/windows.')
def synthetic():
 post=baseline.models(torch.device('cpu'),generator=False)
 geo=torch.tensor(post.geometry_encoder.anatomical_mean[0]).reshape(1,6)
 T=40;length=torch.tensor([T]);flat=flat_ankle_to_toe_angle(geo)[0]
 cases={}
 # Use normalized uniform initial/transition probabilities to isolate physical evidence.
 for name in ('planted','airborne','sliding'):
  a=torch.zeros(1,T,3);pitch=flat.expand(T)
  if name=='sliding':a[0,:,0]=torch.arange(T)*.3/20
  toe=a+.2*torch.stack((pitch.cos(),pitch.sin(),torch.zeros_like(pitch)),-1)[None]
  pts=support_point_positions(a,toe,geo);off=pts[...,1,1].clone()
  lift=.18 if name=='airborne' else 0.
  a[...,1]+=lift-off;toe[...,1]+=lift-off
  frame,vel=post.compatibility(a,toe,geo,length)
  init=torch.zeros(1,7);edge=torch.zeros(1,T-1,7,7).log_softmax(-1)
  gamma,_=chain_marginals(init,frame,edge+vel,length)
  full=torch.logit(gamma[...,1:].sum(-1).clamp(1e-7,1-1e-7))
  prior,_=chain_marginals(init,torch.zeros_like(frame),edge,length)
  po=torch.logit(prior[...,1:].sum(-1).clamp(1e-7,1-1e-7))
  fe=torch.logsumexp(frame[...,1:],-1)-frame[...,0]
  w=read(HERE/'repairs/contact_loading_v1.json')
  f=torch.stack((full,po,fe),-1).double().clamp(-20,20)
  target=torch.sigmoid(((f-torch.tensor(w['mean']))/torch.tensor(w['scale']))@torch.tensor(w['coef'],dtype=torch.float64)+w['intercept'])
  _,g,err=project_loading(init,frame,edge+vel,length,target)
  truth=0 if name=='airborne' else 2 if name=='sliding' else 1
  cases[name]=dict(baseline_accuracy=float((gamma.argmax(-1)==truth).float().mean()),
   projected_accuracy=float((g.argmax(-1)==truth).float().mean()),max_loading_error=err)
 return cases
def main():
 torch.set_num_threads(2)
 out=dict(analytic=analytic(),synthetic=synthetic(),sensor=sensor(),
  scope='Minimum-KL path projection preserves relative path probabilities conditional on the complete binary path. Synthetic semantics and physical-factor checks required before integration.')
 s=out['synthetic'];out['gate_pass']=bool(out['analytic']['max_state_error']<2e-4 and out['sensor']['max_loading_error']<2e-4
  and out['sensor']['physical_score_change']['ci95'][0]>=-.1 and all(s[k]['projected_accuracy']>=s[k]['baseline_accuracy']-.02 for k in s))
 dump(HERE/'results/contact_projection.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
