"""Original-time alignment must survive optional hard pseudo reordering."""
import torch
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models.MARDM import reorder_transformer_inputs
from models.contact_conditioning import ContactCrossAttention

def main():
 torch.manual_seed(73)
 x=torch.randn(2,5,8);keys=torch.randn(2,10,8)
 pad=torch.tensor([[False]*5,[False,False,False,True,True]])
 kpad=pad.repeat_interleave(2,1)
 mask=torch.tensor([[True,False,True,False,False],[True,False,True,False,False]])
 xx,pp,kk,kp,perm,inv,kperm=reorder_transformer_inputs(x,pad,keys,kpad,mask,aligned_local=True)
 expected=(2*perm[...,None]+torch.arange(2)).reshape(2,-1)
 assert torch.equal(kperm,expected),'Each motion token must retain both distinct foot keys'
 assert torch.equal(kk,keys.gather(1,expected[...,None].expand(-1,-1,8)))
 att=ContactCrossAttention(8,2,aligned_local=True).eval()
 with torch.no_grad():
  att.output.weight.copy_(torch.eye(8));att.output.bias.zero_()
  base=att(x,keys,kpad)
  reordered=att(xx,kk,kp,positions=perm)
  restored=reordered.gather(1,inv[...,None].expand_as(x))
  assert torch.allclose(base[~pad],restored[~pad],atol=2e-6,rtol=2e-6),'Local time neighborhoods must survive permutation'
 # The native, unreordered valid-query contract is unchanged.
 with torch.no_grad():
  norm=att.norm(x)
  qp=torch.arange(5)[:,None];kp0=torch.arange(10)[None,:]//2
  allowed=((qp-kp0).abs()<=1)[None].expand(2,-1,-1).clone()
  allowed[1,3:,:2]=True
  mask0=(~allowed).repeat_interleave(2,0)
  raw=att.attention(norm,keys,keys,key_padding_mask=kpad,attn_mask=mask0,need_weights=False)[0]
  old=x+att.output(raw)
  assert torch.allclose(old[~pad],base[~pad],atol=2e-6,rtol=2e-6)
 from common import dump,STORE
 dump(STORE/'reorder_test.json',dict(passed=True,default_valid_query_parity=True,
  scope='Optional hard pseudo reorder; native default does not use it.'))
 print('contact reorder parity passed')
if __name__=='__main__':main()
