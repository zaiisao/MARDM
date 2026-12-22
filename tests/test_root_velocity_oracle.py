import torch
from models.root_velocity_oracle import root_velocity,ordered_velocity,enforce_root_velocity
from models.DiffMLPs import SimpleMLPAdaLN

def test_ordered_velocity_and_padding():
    v=torch.arange(2*12*2,dtype=torch.float32).reshape(2,12,2).requires_grad_()
    valid=torch.tensor([[True,True,False],[True,False,False]])
    out=ordered_velocity(v,valid)
    torch.testing.assert_close(out[0,1],v[0,4:8].flatten())
    out.sum().backward()
    assert not v.grad[0,8:].any() and not v.grad[1,4:].any()

def test_enforced_root_and_relative_pose():
    world=torch.randn(2,20,22,3,requires_grad=True)
    v=torch.randn(2,20,2)
    fixed=enforce_root_velocity(world,v)
    torch.testing.assert_close(root_velocity(fixed)[:,1:],v[:,1:],rtol=1e-5,atol=2e-5)
    torch.testing.assert_close(fixed[...,1],world[...,1])
    torch.testing.assert_close(fixed-fixed[:,:,0:1],world-world[:,:,0:1],rtol=1e-5,atol=1e-6)
    fixed.square().mean().backward()
    assert torch.isfinite(world.grad).all()

def test_zero_velocity_projection_preserves_contact_path():
    m=SimpleMLPAdaLN(4,16,4,8,1).eval()
    m.enable_direct_contact()
    torch.nn.init.normal_(m.contact_embed.weight)
    x=torch.randn(3,4);t=torch.arange(3);c=torch.randn(3,8);s=torch.randn(3,56)
    seen=[]
    h=m.final_layer.register_forward_pre_hook(lambda mod,args:seen.append(args[1].detach().clone()))
    m(x,t,c,s=s)
    m.enable_root_velocity()
    m(x,t,c,s=torch.cat((s,torch.randn(3,8)),dim=-1))
    h.remove()
    torch.testing.assert_close(seen[0],seen[1],rtol=0,atol=0)
