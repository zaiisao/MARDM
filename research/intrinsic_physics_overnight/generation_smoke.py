from pathlib import Path
import sys,torch,numpy as np
sys.path[:0]=[str(Path.cwd()/'research/motion67_ae'),str(Path.cwd())]
from run import generate,PROMPTS,LENGTHS,AE,NORM
from models.AE import AE_models
from models.foot_contact.geometry import FootState
from models.foot_contact import ContactModel
from panel import levels
import candidate
D='cuda:0';torch.set_num_threads(2)
ae=AE_models['AE_Model'](input_width=67).to(D).eval();ae.load_state_dict(torch.load(AE,map_location=D,weights_only=False)['model']);ae.requires_grad_(False)
class P:
 def __init__(self): self.geometry=ContactModel().to(D);self.geometry.load_state_dict(torch.load('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt',map_location=D,weights_only=True)['state_dict'])
 def sample_prior(self,text,lens,n): return self.geometry.smpl_mean.reshape(1,12).expand(len(lens),-1),torch.full((len(lens),2,n),int(FootState.FLAT_STICKING),device=D)
class M:
 def encode_text(self,p): return torch.zeros(len(p),512,device=D)
 def generate(self,p,lens,*args,**kwargs):
  raw=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/new_joint_vecs/013022.npy')[:,:67]
  st=np.load(NORM); zs=[]
  for n0 in lens.detach().cpu().tolist():
   n=int(n0)*4;code=candidate.encode(raw[:n].astype(np.float64));code=(code-levels(st['mean'],n))/levels(st['std'],n)
   zs.append(ae.encode(torch.as_tensor(code[None],device=D,dtype=torch.float32))[0])
  L=max(z.shape[-1] for z in zs);out=torch.zeros(len(zs),zs[0].shape[0],L,device=D)
  for i,z in enumerate(zs):out[i,:,:z.shape[-1]]=z
  return out
m=M();p=P();mean=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/Mean.npy');std=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/Std.npy')
Path('/disk2/janine/sogang_intrinsic_physics_overnight_20261224/generation_smoke').mkdir(exist_ok=True)
rows=generate(m,ae,p,mean,std,1,D,Path('/disk2/janine/sogang_intrinsic_physics_overnight_20261224/generation_smoke'))
print(len(rows),rows[0])
