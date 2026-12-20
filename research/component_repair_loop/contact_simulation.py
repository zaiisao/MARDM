"""Simulation-based calibration of the abstract contact factor model.

The synthetic observations share one support height and velocity across points.
This tests the chain under its stated factors, not physical motion realism.
"""
from common import *
from models.foot_contact.chain import chain_marginals
from models.foot_contact.semantics import classify_contact_transitions
from models.foot_contact.geometry import flat_ankle_to_toe_angle
from torch.distributions import Normal

def main():
 torch.set_num_threads(2);torch.manual_seed(20261229)
 z=dict(np.load(STORE/'contact_development.npz'));geo=dict(np.load(STORE/'geometry_development.npz'))
 sc=read(baseline.STORE/'scales_64.json')
 n,draw,T=32,8,96
 init=torch.tensor(z['init'][:n]).reshape(2*n,7).repeat_interleave(draw,0)
 edge=torch.tensor(z['edges'][:n,:,:T-1]).reshape(2*n,T-1,7,7).repeat_interleave(draw,0)
 g=torch.tensor(geo['qm'][:2*n]).repeat_interleave(draw,0)
 lens=torch.tensor(z['lengths'][:n]).clamp_max(T).repeat_interleave(2*draw)
 b=len(init);paths=[torch.multinomial(init.exp(),1).squeeze(-1)]
 ix=torch.arange(b)
 for t in range(T-1):
  paths.append(torch.multinomial(edge[ix,t,paths[-1]].exp(),1).squeeze(-1))
 path=torch.stack(paths,1)
 state=torch.arange(7)
 air=state==0;flat=(state==1)|(state==2)
 hm=torch.where(air,sc['air_height_mean'],0.)
 hs=torch.where(air,sc['air_height_sd'],sc['contact_height_sd'])
 pm=torch.where(flat[None],flat_ankle_to_toe_angle(g)[:,None],sc['other_pitch_mean'])
 ps=torch.where(flat,sc['flat_pitch_sd'],sc['other_pitch_sd'])
 h=hm[path]+hs[path]*torch.randn(b,T)
 pitch=pm.gather(1,path)+ps[path]*torch.randn(b,T)
 frame=Normal(hm,hs).log_prob(h[...,None])+Normal(pm[:,None],ps).log_prob(pitch[...,None])
 cls=classify_contact_transitions(state[:,None],state[None,:])
 scales=torch.tensor([sc['stick_speed_sd'],sc['slide_speed_sd'],sc['free_speed_sd']])[cls]
 actual=scales[path[:,:-1],path[:,1:]]
 vel=torch.randn(b,T-1,2)*actual[...,None]
 edge_ll=Normal(0.,scales[None,None,:,:,None]).log_prob(vel[:,:,None,None,:]).sum(-1)
 valid=torch.arange(T)[None]<lens[:,None]
 results={}
 for name,fr,ed in [('full',frame,edge+edge_ll),('frame_only',frame,edge),('edge_only',torch.zeros_like(frame),edge+edge_ll),
                    ('prior_only',torch.zeros_like(frame),edge)]:
  prob,_=chain_marginals(init,fr,ed,lens)
  one=torch.nn.functional.one_hot(path,7).float()
  conf,pred=prob.max(-1);correct=(pred==path).float()
  nll=-prob.gather(-1,path[...,None]).squeeze(-1).clamp_min(1e-30).log()
  brier=(prob-one).square().sum(-1)
  def groupmean(v,mask=valid):
   v=(v*mask).reshape(n,2*draw,T).sum((1,2))
   den=mask.reshape(n,2*draw,T).sum((1,2)).clamp_min(1)
   return ci((v/den).numpy())
  # ECE is descriptive and uses fixed bins, pooled within source.
  ece=[]
  for s in range(n):
   sl=slice(s*2*draw,(s+1)*2*draw)
   cv=conf[sl][valid[sl]];av=correct[sl][valid[sl]];total=len(cv);v=0.
   for k in range(10):
    m=(cv>=k/10)&(cv<(k+1)/10 if k<9 else cv<=1)
    if m.any():v+=float(m.float().mean()*(cv[m].mean()-av[m].mean()).abs())
   ece.append(v)
  recalls={}
  for k in range(7):
   m=valid&(path==k)
   recalls[str(k)]=float(correct[m].mean()) if m.any() else None
  results[name]=dict(nll=groupmean(nll),brier=groupmean(brier),accuracy=groupmean(correct),
   top_label_ece=ci(ece),recall=recalls)
 out=dict(sources=n,draws_per_foot=draw,valid_frames=int(valid.sum()),metrics=results,
  scope='Abstract shared-support synthetic observations sampled from the assumed Gaussian factors and cached P3 transitions. Source bootstrap over prior templates. Does not establish real motion calibration or normalized raw-motion likelihood.')
 dump(HERE/'results/contact_simulation.json',out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
