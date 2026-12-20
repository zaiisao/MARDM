"""CPU contracts for the new scoped repair interfaces."""
import sys,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from temporal_plan import ordered
from event_plan import features as event_features
from physical_target_distill import feature
from physical_target_adapter import install
from event_plan_feasible import plans

def test_constructive_plans_are_paired():
 l=torch.tensor([80,120]);s,h=plans(l,torch.device('cpu'))
 assert torch.equal(s['left'][:,0],s['right'][:,1])
 assert torch.equal(s['left'][:,1],s['right'][:,0])
 assert torch.equal(h['left'][:,0],h['right'][:,1])
 assert torch.allclose(h['early'][:,0].sum(-1),h['late'][:,0].sum(-1),atol=1e-6)
 for name in s:
  assert torch.isfinite(h[name]).all()
  assert (h[name]>=0).all()

def test_physical_adapter_matches_fitted_features():
 torch.manual_seed(8)
 class Net:
  def forward(self,x,t,c=None):return x
 net=Net()
 class Model:
  DiffMLPs=types.SimpleNamespace(net=net,gen_diffusion=types.SimpleNamespace(alphas_cumprod=[.9,.2]))
  def forward_with_CFG(self,x,*args,**kw):
   v=kw['mask'];return net.forward(x[v],torch.ones(int(v.sum()),dtype=torch.long),c=None)
 model=Model();states=torch.randint(7,(2,2,12));mask=torch.tensor([[True,False,True],[False,True,False]])
 x=torch.randn(2,3,512);mu=torch.randn(512);w=torch.randn(512+56*5,512)*.001
 padded=torch.nn.functional.pad(states,(0,184));one=ordered(padded,49)
 f=torch.cat((one,event_features(one)),-1)[:,:3][mask]
 ref=x[mask]+torch.sqrt(torch.tensor(.8))*(feature(x[mask],f,mu)@w)
 orig=model.forward_with_CFG
 with install(model,states,dict(w=w,mu=mu)):
  got=model.forward_with_CFG(x,mask=mask)
 assert torch.allclose(got,ref,atol=1e-5,rtol=1e-5)
 assert torch.allclose(model.forward_with_CFG(x,mask=mask),x[mask])
 assert model.forward_with_CFG==orig
