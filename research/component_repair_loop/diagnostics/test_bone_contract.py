"""Check RIC round trips and exact matched bone lengths for the contract."""
import torch
from bone_contract import project
from physical_direct import BONES
from utils.motion_process import recover_from_ric


def test_bone_contract():
 torch.manual_seed(893)
 y0=torch.randn(2,32,67,dtype=torch.float64)*.15
 y=y0+torch.randn_like(y0)*.04
 mean=torch.randn(67,dtype=y.dtype)*.05
 std=torch.rand(67,dtype=y.dtype)+.2
 def joints(x):return recover_from_ric(x*std+mean,22)
 def lengths(j):return (j[:,:,BONES[:,0]]-j[:,:,BONES[:,1]]).norm(dim=-1)
 torch.testing.assert_close(project(y0,y0,mean,std),y0,rtol=1e-10,atol=1e-10)
 out=project(y,y0,mean,std)
 torch.testing.assert_close(lengths(joints(out)),lengths(joints(y0)),rtol=1e-10,atol=1e-10)
 torch.testing.assert_close(joints(out)[:,:,0],joints(y)[:,:,0],rtol=1e-10,atol=1e-10)
