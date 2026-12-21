import torch
from models.contact_conditioning import ordered_contact_features
from models.DiffMLPs import SimpleMLPAdaLN

def test_order_padding():
    st=torch.arange(2*2*12).reshape(2,2,12)%7
    valid=torch.tensor([[True,True,False],[True,False,False]])
    f=ordered_contact_features(st,valid).reshape(2,3,2,4,7)
    assert torch.equal(f[0,1,1].argmax(-1),st[0,1,4:8])
    assert not f[~valid].any()
    assert f[valid].sum()==3*2*4

def test_zero_projection_and_gradient():
    torch.manual_seed(7)
    m=SimpleMLPAdaLN(8,16,8,12,2).eval()
    # Nonzero output and modulation make the parity/gradient check informative.
    for p in m.parameters():
        torch.nn.init.normal_(p, std=.1)
    x=torch.randn(4,8);t=torch.arange(4);c=torch.randn(4,12);s=torch.randn(4,56)
    ref=m(x,t,c)
    m.requires_grad_(False)
    proj=m.enable_direct_contact()
    assert torch.equal(ref,m(x,t,c,s))
    m(x,t,c,s).square().sum().backward()
    assert proj.weight.grad is not None and proj.weight.grad.norm()>0
    assert all(p.grad is None for n,p in m.named_parameters() if 'contact_embed' not in n)
    z=torch.cat([x[:2],x[:2]])
    a=m.forward_with_cfg(z,t,c,4.5,s)
    b=m.forward_with_cfg(z,t,c,4.5)
    assert torch.equal(a,b)
