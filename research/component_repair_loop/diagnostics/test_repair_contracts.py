"""Small CPU contracts for the diagnostic repair implementations."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from paired_local import local_indices,local_warp
from contact_phase import logits
from utils.motion_process import recover_from_ric

def test_local_warp_is_monotone_and_preserves_visible_context():
 torch.manual_seed(4)
 raw=torch.randn(120,67)*.01;raw[:,3]=1
 for sign in (-1,1):
  ix,lo,hi=local_indices(len(raw),raw.device,sign)
  assert (torch.diff(ix)>0).all()
  assert lo>=1 and hi<len(raw)//4
  out,_,_,_=local_warp(raw,sign)
  outside=torch.ones(len(raw),dtype=torch.bool);outside[lo*4:hi*4]=False
  assert torch.allclose(out[outside],raw[outside],atol=2e-6)
  from retimed import interp
  expected=interp(recover_from_ric(raw,22),ix)
  assert (recover_from_ric(out,22)-expected).abs().max()<.01

def test_phase_logits_match_explicit_normalized_reference():
 torch.manual_seed(5)
 lp=torch.randn(3,4,2,7);prev=torch.randint(7,(3,4,2))
 basis=torch.rand(3,4,3);u=torch.randn(2,7);b=torch.randn(2,3,7,7)
 got=logits(lp,prev,basis,u,b)
 for i in range(3):
  for t in range(4):
   for side in range(2):
    ref=lp[i,t,side]+u[side]+sum(b[side,k,prev[i,t,side]]*basis[i,t,k] for k in range(3))
    assert torch.allclose(got[i,t,side],ref,atol=1e-6)
 assert torch.allclose(got.softmax(-1).sum(-1),torch.ones(3,4,2))

def test_paired_mse_decomposition():
 torch.manual_seed(6)
 p=torch.randn(20,2,8);y=torch.randn_like(p)
 native=(p-y).square().mean()
 common=(p.mean(1)-y.mean(1)).square().mean()
 contrast=((p[:,1]-p[:,0])-(y[:,1]-y[:,0])).square().mean()/4
 assert torch.allclose(native,common+contrast)
