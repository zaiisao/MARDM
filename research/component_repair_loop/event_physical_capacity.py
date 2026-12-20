"""Bound the tested shared readout with per-example fits on training sources."""
from common import *
from event_physical_fit import load
from event_physical_mean_terms import observe_mean
from physical_target_projected import decoder
from physical_direct import NON

def terms(ae,d,w,ix):
 x,f,valid,l,st,g=[d[k][ix] for k in ('x','features','valid','length','states','geometry')]
 m,sd=d['m'],d['sd']
 with torch.no_grad():s0,j0,tr0,sw0,has,b0=observe_mean(ae,x,l,st,g,m,sd)
 delta=torch.bmm(f,w)*valid[...,None]
 s,j,tr,sw,_,bone=observe_mean(ae,x+delta,l,st,g,m,sd)
 fr=torch.arange(196,device=x.device)[None]<l[:,None]
 def rms(v):return (((v.square().mean(tuple(range(2,v.ndim)))*fr).sum(-1)/l)+1e-12).sqrt()
 root=rms(j[:,:,0:1]-j0[:,:,0:1]);non=rms(j[:,:,NON]-j0[:,:,NON])
 ht=rms(j[:,:,[7,8,10,11],1]-j0[:,:,[7,8,10,11],1])
 bd=((bone-b0).abs()*fr[...,None]).amax((1,2))
 v=torch.stack((root/.005-1,non/.005-1,bd/.01-1,ht/.005-1,
  (.9*tr0-tr)/tr0.clamp_min(.01),(.9*sw0-sw)/sw0.clamp_min(.01)),1)
 return s/s0.clamp_min(1e-6),v,has,root,non,bd,ht

def main():
 torch.set_num_threads(2);torch.manual_seed(20261236);dev=device();ae=decoder().to(dev);d=load('train',dev)
 ix=np.arange(16)
 w0=torch.load(STORE/'event_physical_mean_calibrated.pt',map_location=dev,weights_only=True)['w']
 p=torch.load(STORE/'physical_root_projector.pt',map_location=dev,weights_only=True)
 raw=torch.nn.Parameter(torch.zeros(16,*w0.shape,device=dev));opt=torch.optim.Adam([raw],lr=.0005)
 dual=torch.zeros(6,device=dev);hist=[]
 for it in range(100):
  w=w0[None]+raw@p
  ratio,v,has,root,non,bd,ht=terms(ae,d,w,ix);pos=v.clamp_min(0)
  loss=(ratio*has).sum()/has.sum().clamp_min(1)+(pos.square().mean(0)+dual*pos.mean(0)).sum()
  opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([raw],1.)
  if not torch.isfinite(gn):raise RuntimeError('Nonfinite gradient')
  opt.step();dual=(dual+.02*v.detach().mean(0)).clamp(0,20)
  if it in (0,24,49,99):
   row=dict(step=it+1,reduction=float((1-ratio[has]).mean()),root=float(root.mean()),bone=float(bd.mean()))
   hist.append(row);print(row,flush=True)
 with torch.no_grad():
  a=terms(ae,d,w0[None].expand(16,-1,-1),ix)
  b=terms(ae,d,w0[None]+raw@p,ix)
  out=dict(n=int(b[2].sum()),shared_reduction=ci((1-a[0][a[2]]).cpu().numpy()),
   individual_reduction=ci((1-b[0][b[2]]).cpu().numpy()),
   paired_gain=ci((a[0][b[2]]-b[0][b[2]]).cpu().numpy()),
   root=ci(b[3].cpu().numpy()),noncontact=ci(b[4].cpu().numpy()),bone=ci(b[5].cpu().numpy()),height=ci(b[6].cpu().numpy()),
   scope='16 training native event-conditioned commitments. Per-example parameters are diagnostic only, not deployable. Finite optimizer and bounds do not establish a rank limit.')
  dump(HERE/'results/event_physical_capacity.json',out)
  torch.save(dict(w=(w0[None]+raw@p).cpu(),ids=d['ids'][:16]),STORE/'event_physical_capacity.pt')
  print(json.dumps(out),flush=True)
if __name__=='__main__':main()
