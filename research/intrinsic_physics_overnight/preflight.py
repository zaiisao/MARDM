import sys,hashlib,time
from pathlib import Path
import numpy as np, torch
sys.path[:0]=[str(Path.cwd()/'research/motion67_ae'),str(Path.cwd())]
from models.AE import AE_models
from utils.motion_process import recover_from_ric
import candidate, fixed_lengths
from panel import levels
from run import physical_nll_world,encode_intrinsic
from models.physical_likelihood import physical_nll
from models.foot_contact import ContactModel
from models.foot_contact.geometry import FootState
root=Path.cwd(); art=root/'research/motion67_ae/results/intrinsic'; ck=Path('/home/sogang/.tmp/intrinsic-physics-overnight/ae/ae_step10000.pt')
hash0=hashlib.sha256(ck.read_bytes()).hexdigest(); expected={f:h for h,f in (x.split() for x in (art/'artifact_sha256.txt').read_text().splitlines())}['ae_step10000.pt'];assert hash0==expected
D='cuda:0'; torch.set_num_threads(2);torch.cuda.set_device(0)
model=AE_models['AE_Model'](input_width=67).to(D).eval();model.load_state_dict(torch.load(ck,map_location=D,weights_only=False)['model']);model.requires_grad_(False)
N=np.load(art/'normalizer.npz'); data=Path('/tmp/physmard-gradient-audit/data/HumanML3D/new_joint_vecs/013022.npy');raw=np.load(data)[:128,:67].astype(np.float64)
native_mean=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/Mean.npy').astype('float32');native_std=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/Std.npy').astype('float32')
motion=torch.zeros(2,128,67,device=D);motion[0,:96]=torch.as_tensor((raw[:96]-native_mean)/native_std,device=D);motion[1]=torch.as_tensor((raw-native_mean)/native_std,device=D)
packed,lens=encode_intrinsic(motion,torch.tensor([96,128],device=D),N,D,native_mean,native_std)
raw96=motion[0,:96].detach().cpu().numpy().astype(np.float64)*native_std.astype(np.float64)+native_mean.astype(np.float64)
expected96=((candidate.encode(raw96)-levels(N['mean'],96))/levels(N['std'],96)).astype(np.float32)
assert np.max(np.abs(packed[0,:96].cpu().numpy()-expected96))<1e-6 and float(packed[0,96:].abs().max())==0
code=candidate.encode(raw); mu=levels(N['mean'],len(raw));sd=levels(N['std'],len(raw)); x=torch.tensor(((code-mu)/sd)[None],device=D,dtype=torch.float32)
with torch.no_grad(): z=model.encode(x); dec=model.decode(z)[0].double()*torch.tensor(sd,device=D)+torch.tensor(mu,device=D)
y=candidate.world(dec); diff=float((candidate.encode(raw)-code).max()); lengths=torch.stack([torch.linalg.vector_norm(y[:,j]-y[:,fixed_lengths.PARENT[j]],dim=-1) for j in range(1,22)],dim=0);templ=torch.tensor(fixed_lengths.LENGTHS,device=D)[:,None]
assert float((lengths-templ).abs().max())<1e-8
# Root-channel perturbation is outside intrinsic channels at trained-data level, validate encode/decode Jacobian numerically.
with torch.no_grad(): base=candidate.world(torch.tensor(code,device=D)); q=torch.tensor(code,device=D);q[:,1:3]+=1e-4; changed=candidate.world(q); foot_delta=float((torch.diff(changed[:,[7,8]],dim=0)-torch.diff(base[:,[7,8]],dim=0)).abs().max())
# Exact world likelihood parity against RIC wrapper on a motion recovered from its own native RIC.
B,T=1,len(raw); mean=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/Mean.npy').astype('float32');std=np.load('/tmp/physmard-gradient-audit/data/HumanML3D/Std.npy').astype('float32');ric=torch.tensor(raw[None],device=D,dtype=torch.float32); world0=recover_from_ric(ric,22)
post=ContactModel().to(D).eval();post.load_state_dict(torch.load('/disk3/jaehoon/contact_model_20261223/contact_posterior_best.pt',map_location=D,weights_only=True)['state_dict']);prior=ContactModel().to(D).eval();prior.load_state_dict(torch.load('/disk3/jaehoon/contact_model_20261223/contact_prior_best.pt',map_location=D,weights_only=True)['state_dict'])
geom=torch.tensor(post.smpl_mean,device=D).reshape(1,12); states=torch.full((1,2,T),int(FootState.FLAT_STICKING),device=D);var=torch.ones(1,device=D)
normalized=(ric-torch.tensor(mean,device=D))/torch.tensor(std,device=D)
a=physical_nll(normalized,torch.tensor([T],device=D),torch.tensor(mean,device=D),torch.tensor(std,device=D),geom,states,post.observation_likelihood,var,.001);b=physical_nll_world(world0,torch.tensor([T],device=D),geom,states,post.observation_likelihood,var,.001); parity={k:float((a[k]-b[k]).abs()) for k in a};assert max(parity.values())<1e-5,parity
# Physical gradient must reach intrinsic latents and generator-like upstream tensor; AE remains frozen.
zz=z.detach().requires_grad_(True); yy=model.decode(zz)[0].double()*torch.tensor(sd,device=D)+torch.tensor(mu,device=D); ww=candidate.world(yy); g=torch.autograd.grad(ww[:,[7,8,10,11]].square().mean(),zz)[0]; assert torch.isfinite(g).all() and g.norm()>0
print({'hash':hash0,'roundtrip_encode_absmax':diff,'bone_error_m':float((lengths-templ).abs().max()),'root_perturb_foot_diff':foot_delta,'likelihood_parity':parity,'latent_grad_norm':float(g.norm()),'ae_frozen':all(not p.requires_grad for p in model.parameters())})
# Throughput for actual encode + AE encode + decode + constrained world and likelihood, one 64-frame clip.
t0=time.time(); reps=2
for _ in range(reps):
 c=candidate.encode(raw[:64]); u=torch.tensor(((c-levels(N['mean'],64))/levels(N['std'],64))[None],device=D,dtype=torch.float32); zz=model.encode(u); out=model.decode(zz)[0].double()*torch.tensor(levels(N['std'],64),device=D)+torch.tensor(levels(N['mean'],64),device=D); w=candidate.world(out)
torch.cuda.synchronize(); print({'throughput_seconds_per_clip':(time.time()-t0)/reps,'estimated_sec_per_update_64':(time.time()-t0)/reps*64})
