import torch
from models.contact_conditioning import ContactConditioning

def test_geometry_independent_of_states():
    torch.manual_seed(42)
    m=ContactConditioning(32).eval()
    g=torch.randn(2,12)
    a=torch.randint(7,(2,2,12));b=a.flip(1)
    valid=torch.tensor([[True,True,True],[True,True,False]])
    ga,_,_=m(g,a,3,valid);gb,_,_=m(g,b,3,valid)
    assert torch.equal(ga,gb)
    assert torch.equal(ga,m.geometry_tokens(g))
