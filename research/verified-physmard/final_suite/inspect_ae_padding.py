"""Read-only padding consistency check using the pretrained HumanML3D AE."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from models.AE import AE_models

CKPT=Path('/disk1/jaehoon/MARDM/checkpoints/t2m/AE/model/latest.tar')
DATA=Path('/disk4/jaehoon/HumanML3D')
SHA='a2a11568045df6ae3daa5b68a4f0ecaa138f349c0fe355dd7f13d6e87931be79'
assert hashlib.sha256(CKPT.read_bytes()).hexdigest()==SHA
assert torch.cuda.is_available()
torch.manual_seed(90417)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False
device='cuda:0'
blob=torch.load(str(CKPT),map_location='cpu',weights_only=False,mmap=True)
ae=AE_models['AE_Model'](input_width=67).to(device).eval()
ae.load_state_dict(blob['ae'],strict=True); del blob
for p in ae.parameters(): p.requires_grad_(False)
lengths=[10,17,25,35,49]
latents=torch.randn(5,512,49,device=device)
rows=[]
with torch.no_grad():
 for i,n in enumerate(lengths):
  variable=ae.decode(latents[i:i+1,:,:n])
  fixed=ae.decode(torch.nn.functional.pad(latents[i:i+1,:,:n],(0,49-n)))[:,:4*n]
  corrected=ae.decode_for_valid_lengths(latents[i:i+1,:,:n],torch.tensor([n],device=device))
  rows.append({'tokens':n,'frames':4*n,'old_variable_vs_fixed_context_max_abs':float((variable-fixed).abs().max()),'old_variable_vs_fixed_context_rms':float((variable-fixed).square().mean().sqrt()),'corrected_vs_historical_single_max_abs':float((corrected[:,:4*n]-variable).abs().max())})
 mixed_lengths=lengths[:4]
 mixed=ae.decode_for_valid_lengths(latents[:4],torch.tensor(mixed_lengths,device=device))
 batch_rows=[]
 for i,n in enumerate(mixed_lengths):
  single=ae.decode_for_valid_lengths(latents[i:i+1,:,:n],torch.tensor([n],device=device))
  e=(mixed[i:i+1,:4*n]-single).abs()
  batch_rows.append({'tokens':n,'max_abs_batch_vs_single_valid':float(e.max()),'rms':float(e.square().mean().sqrt())})

mean=np.load(DATA/'Mean.npy').astype(np.float32); std=np.load(DATA/'Std.npy').astype(np.float32)
ids=['005095','013022']; real_lengths=[]; real_motions=[]
for clip in ids:
 raw=np.load(DATA/'new_joint_vecs'/f'{clip}.npy').astype(np.float32)
 n=min(len(raw)//4,49)
 if n<1: raise RuntimeError(f'{clip} is too short')
 valid=n*4; norm=(raw[:valid,:67]-mean)/std
 padded=np.pad(norm,((0,196-valid),(0,0)))
 real_lengths.append(n); real_motions.append(padded)
real=torch.as_tensor(np.stack(real_motions),device=device)
with torch.no_grad():
 real_latents=ae.encode(real)
 real_rows=[]
 for i,n in enumerate(real_lengths):
  train_context=ae.decode(torch.nn.functional.pad(real_latents[i:i+1,:,:n],(0,49-n)))[:,:4*n]
  corrected=ae.decode_for_valid_lengths(real_latents[i:i+1,:,:n],torch.tensor([n],device=device))
  old=ae.decode(real_latents[i:i+1,:,:n])
  real_rows.append({'clip_id':ids[i],'tokens':n,'frames':4*n,'corrected_vs_historical_single_max_abs':float((corrected[:,:4*n]-old).abs().max()),'old_variable_vs_fixed_context_max_abs':float((old-train_context).abs().max()),'old_variable_vs_fixed_context_rms':float((old-train_context).square().mean().sqrt())})
 real_mixed=ae.decode_for_valid_lengths(real_latents,torch.tensor(real_lengths,device=device))
 real_batch=[]
 for i,n in enumerate(real_lengths):
  single=ae.decode_for_valid_lengths(real_latents[i:i+1,:,:n],torch.tensor([n],device=device))
  delta=(real_mixed[i:i+1,:4*n]-single).abs()
  real_batch.append({'clip_id':ids[i],'max_abs_batch_vs_single_valid':float(delta.max()),'rms':float(delta.square().mean().sqrt())})
# Gradient flows through the frozen decoder wrapper to latent inputs.
z=latents[:2,:,:17].detach().requires_grad_(True)
decoded=ae.decode_for_valid_lengths(z,torch.tensor([10,17],device=device))
decoded.square().mean().backward()
result={'device':torch.cuda.get_device_name(0),'checkpoint_sha256':SHA,'mardm_training_frames':196,'mardm_training_tokens':49,'ae_pretraining_window_frames':64,'synthetic_boundary_cases':rows,'synthetic_mixed_batch':batch_rows,'real_motion_boundary_cases':real_rows,'real_motion_mixed_batch':real_batch,'latent_gradient_finite_nonzero':bool(z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum()>0),'all_ae_parameters_frozen':all(not p.requires_grad for p in ae.parameters()),'state_dict_keys_unchanged':True}
out=Path(__file__).with_name('ae_padding_pretrained_results.json')
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
