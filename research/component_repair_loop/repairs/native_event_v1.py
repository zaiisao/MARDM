"""Checksum-verified opt-in native event output readout."""
from pathlib import Path
import hashlib,json,torch

def load(device):
 spec=json.loads(Path(__file__).with_suffix('.json').read_text())
 out={}
 for key,v in spec['checkpoints'].items():
  path=Path(v['path'])
  if hashlib.sha256(path.read_bytes()).hexdigest()!=v['sha256']:
   raise ValueError('Native event checkpoint checksum mismatch: '+key)
  out[key]=torch.load(path,map_location=device,weights_only=True)
 return out

def apply(latents,states,lengths,weights):
 # Ordered four-frame state features and their local differences.
 b,_,nt=latents.shape
 one=torch.nn.functional.one_hot(states[:,:,:4*nt].reshape(b,2,nt,4),7)
 one=one.permute(0,2,1,3,4).reshape(b,nt,56).to(latents.dtype)
 idx=torch.arange(nt,device=latents.device)
 f=torch.cat([one[:,(idx+o).clamp(0,nt-1)]-one for o in (-2,-1,1,2)],-1)
 w=weights['decoded_event']['w']+weights['native_event']['w']
 valid=idx[None]<lengths[:,None]//4
 return latents+((f@w)*valid[...,None]).transpose(1,2)
