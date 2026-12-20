"""Contract tests for the opt-in native physical readout."""
import sys,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import physical_native_adapter as adapter

def test_masked_first_step_only_and_restoration():
 class Net:
  def forward(self,x,t,c=None):return x+1
 net=Net()
 class Model:
  DiffMLPs=types.SimpleNamespace(net=net)
  def forward_with_CFG(self,latents,**kw):
   return net.forward(latents[kw['mask']],kw['test_t'],c=None)
 model=Model();original=model.forward_with_CFG;original_net=net.forward
 x=torch.zeros(2,3,512);mask=torch.tensor([[True,False,True],[False,True,False]])
 states=torch.ones(2,2,12,dtype=torch.long);geo=torch.zeros(2,2,6)
 def fake_features(ae,full,lens,st,g,m,sd):
  assert full.shape==(2,49,512) and st.shape==(2,2,196)
  assert torch.equal(lens,torch.tensor([12,8]))
  return torch.ones(2,49,16)
 old=adapter.features;adapter.features=fake_features
 try:
  with adapter.install(model,states,geo,None,None,None,dict(w=torch.ones(16,512))):
   kw=dict(mask=mask,padding_mask=torch.tensor([[False,False,False],[False,False,True]]),cfg=1)
   assert torch.all(model.forward_with_CFG(x,test_t=torch.full((3,),49),**kw)==17)
   assert torch.all(model.forward_with_CFG(x,test_t=torch.full((3,),48),**kw)==1)
  assert model.forward_with_CFG==original and net.forward==original_net
 finally:adapter.features=old

def test_real_decoder_feature_parity():
 from models.AE import AE_models
 from physical_velocity_features import features
 from torch.nn import functional as F
 torch.set_num_threads(2);torch.manual_seed(7)
 ae=AE_models['AE_Model'](input_width=67).eval().requires_grad_(False)
 x=torch.randn(1,5,512)*.1
 mask=torch.tensor([[True,False,True,False,True]])
 states=torch.ones(1,2,20,dtype=torch.long)
 g=torch.tensor([[[.1,.02,.04,.03,-.05,.02],[.1,.02,.04,.03,-.05,.02]]])
 mean=torch.zeros(67);std=torch.ones(67);w=torch.randn(16,512)*.001
 class Net:
  def forward(self,x,t,c=None):return x
 net=Net()
 class Model:
  DiffMLPs=types.SimpleNamespace(net=net)
  def forward_with_CFG(self,latents,**kw):
   return net.forward(x[kw['mask']],torch.full((3,),49))
 model=Model()
 with torch.no_grad():
  full=F.pad(x,(0,0,0,44));st=F.pad(states,(0,176))
  expected=x[mask]+features(ae,full,torch.tensor([20]),st,g,mean,std)[:,:5][mask]@w
  with adapter.install(model,states,g,ae,mean,std,dict(w=w)):
   out=model.forward_with_CFG(x,mask=mask,padding_mask=torch.zeros(1,5,dtype=torch.bool),cfg=1)
  assert torch.allclose(out,expected,atol=1e-6,rtol=1e-5)
