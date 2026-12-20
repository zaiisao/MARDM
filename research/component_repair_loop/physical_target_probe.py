"""Identify which trust constraints reject the first physical-target step."""
from physical_target_fit import *
def main():
 torch.set_num_threads(2);ae=decoder()
 z=dict(np.load(STORE/'paired_local_train.npz'));p=dict(np.load(STORE/'contextual_native_train.npz'));groups=np.load(STORE/'hidden_plan_train.npz')['groups']
 m=torch.tensor(np.load(DATA/'Mean.npy')).float();sd=torch.tensor(np.load(DATA/'Std.npy')).float()
 lens,mask,ctx,st,g=batch(z,p,np.arange(2))
 for i in range(2):
  for v in range(2):ctx[2*i+v,mask[2*i+v]]=torch.tensor(p['pred'][groups==i,v])
 ctx.requires_grad_();s,j,tr,sw,has,_=measure(ae,ctx,lens,st,g,m,sd)
 grad=torch.autograd.grad(s.sum(),ctx)[0]*mask[...,None];direction=-grad/grad.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-12)
 non=[1,2,3,6,9,12,13,14,15,16,17,18,19,20,21];valid=torch.arange(196)[None]<lens[:,None]
 def rms(v):return ((v.square().mean(tuple(range(2,v.ndim)))*valid).sum(-1)/lens).sqrt()
 from utils.motion_process import t2m_kinematic_chain
 bi=torch.tensor(sorted({tuple(sorted((a,b))) for c in t2m_kinematic_chain for a,b in zip(c[:-1],c[1:])}))
 bone=(j[:,:,bi[:,0]]-j[:,:,bi[:,1]]).norm(dim=-1);rows=[]
 with torch.no_grad():
  for alpha in (.05,.025,.0125,.00625,.003125,.001,.0001):
   ss,jj,tt,ww,_,_=measure(ae,ctx+alpha*direction,lens,st,g,m,sd)
   bb=(jj[:,:,bi[:,0]]-jj[:,:,bi[:,1]]).norm(dim=-1)
   rows.append(dict(alpha=alpha,speed_change=(ss-s).tolist(),root=rms(jj[:,:,0:1]-j[:,:,0:1]).tolist(),
    noncontact=rms(jj[:,:,non]-j[:,:,non]).tolist(),bone=((bb-bone).abs()*valid[...,None]).amax((1,2)).tolist(),
    root_ratio=(tt/tr.clamp_min(1e-9)).tolist(),swing_ratio=(ww/sw.clamp_min(1e-9)).tolist()))
 out=dict(has_stick=has.tolist(),rows=rows)
 dump(HERE/'results/physical_target_probe.json',out);print(json.dumps(out))
if __name__=='__main__':main()
