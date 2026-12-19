"""Freeze sampled plans and recorded/AE baselines for all downstream comparisons."""
import sys
from common import *
from cv_stats import sample_chain
from physical import save_observations
from models.foot_contact.inference import feet_from_world_joints
from models.foot_contact.geometry import load_support_geometry

def manual(rows,frames):
 s=np.zeros((len(rows),2,frames),np.int64)
 for i,r in enumerate(rows):
  cat=r['category'];n=r['frames']
  pattern={'standing':[1],'sliding':[2],'walking':[0,5,3,1,1,3,5],
   'running':[0,0,5,3,5,0],'jumping':[0,0,0,5,3,1,3,5],
   'unilateral':[1],'stairs':[0,5,3,1,3,5]}.get(cat,[0,5,3,1,2,3,5])
  for side in range(2):
   phase=np.arange(n)/n+(0 if cat=='jumping' else side*.5)
   if cat=='unilateral':s[i,side,:n]=1 if side==0 else 0
   else:s[i,side,:n]=np.asarray(pattern)[((phase%1)*len(pattern)).astype(int)]
 return s
@torch.inference_mode()
def main(n):
 device=seed_device();seed(SEED);model,post,ae=models(device)
 rows=panel(n);allg=[];alls=[];pg=[];ps=[];ref=[];lens=[]
 gen=torch.Generator().manual_seed(SEED+2)
 for start in range(0,len(rows),4):
  rr=rows[start:start+4];x,l,m,sd=tensors(rr,device);j,a,t,side=feet(x,l,m,sd)
  fl=l.repeat_interleave(2);txt=model.encode_text([r['caption'] for r in rr]).repeat_interleave(2,0)
  mu,ch=post.geometry_encoder(a,t,fl,side)
  g=mu+torch.einsum('bij,bj->bi',ch,torch.randn_like(mu))
  frame,edge=post.compatibility(a,t,g,fl);init,trans=post.contact_prior(txt,g,side,x.shape[1])
  st=sample_chain(init.cpu(),frame.cpu(),(trans+edge).cpu(),fl.cpu(),1,gen)[0].reshape(len(rr),2,-1)
  pm,pc=post.geometry_population(txt,side)
  gp=pm+torch.einsum('bij,bj->bi',pc,torch.randn_like(pm))
  pi,pe=post.contact_prior(txt,gp,side,x.shape[1])
  sp=sample_chain(pi.cpu(),torch.zeros_like(frame).cpu(),pe.cpu(),fl.cpu(),1,gen)[0].reshape(len(rr),2,-1)
  allg.append(g.cpu().reshape(len(rr),2,6));alls.append(st)
  pg.append(gp.cpu().reshape(len(rr),2,6));ps.append(sp);ref.append(x.cpu());lens.append(l.cpu())
 g=torch.cat(allg);s=torch.cat(alls);gp=torch.cat(pg);sp=torch.cat(ps);x=torch.cat(ref);l=torch.cat(lens)
 shift=s.clone();shuffle=s.clone()
 for i,ln in enumerate(l.tolist()):
  shift[i,:,:ln]=torch.roll(s[i,:,:ln],ln//4,dims=-1)
  for side in range(2):shuffle[i,side,:ln]=s[i,side,torch.randperm(ln,generator=gen)]
 man=torch.tensor(manual(rows,196))
 STORE.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(STORE/f'plans_{n}.npz',x=x.numpy(),lengths=l.numpy(),mean=m.cpu().numpy(),std=sd.cpu().numpy(),
  geometry=g.numpy(),states=s.numpy(),prior_geometry=gp.numpy(),prior_states=sp.numpy(),
  shifted=shift.numpy(),shuffled=shuffle.numpy(),manual=man.numpy())
 sc={k:float(v) for k,v in post.scales().items()}
 dump(STORE/f'scales_{n}.json',sc)
 print('plans',n,flush=True)
 # Baseline physical observations and AE reconstruction under the identical fixed plan.
 with np.load(STORE/f'plans_{n}.npz') as z:pass
 rec=[]
 for i in range(0,len(x),4):
  xx=x[i:i+4].to(device);ll=l[i:i+4].to(device)
  yy=ae.decode_for_valid_lengths(ae.encode(xx),ll//4)
  yy=torch.nn.functional.pad(yy,(0,0,0,196-yy.shape[1]))
  rec.append(yy.cpu())
 y=torch.cat(rec)
 for label,xx in [('recorded',x),('ae',y)]:
  mov=save_observations(STORE/f'{label}_{n}.npz',xx,l,m,sd,g,s,sc)
  dump(STORE/f'{label}_{n}_movement.json',mov)
 np.savez_compressed(STORE/f'ae_motion_{n}.npz',motion=y.numpy())
if __name__=='__main__':main(int(sys.argv[1]))
