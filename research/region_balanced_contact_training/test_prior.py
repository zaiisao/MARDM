import itertools
import torch
from research.region_balanced_contact_training.prior import factor_log_probs,initialize_heads,FactorPrior
from research.region_balanced_contact_training.chain_fast import marginals
from models.foot_contact.prior import ContactMarkovPrior
from models.foot_contact.chain import exact_edge_marginals,chain_log_partition,chain_log_partition_forward

def test_normalization_and_representability():
    p=torch.randn(20,7,dtype=torch.double).softmax(-1)
    r=torch.stack([p[:,0],p[:,1:3].sum(-1),p[:,3:].sum(-1)],-1).log()
    flat=(p[:,2]/p[:,1]).log()[:,None]
    ant=(p[:,4:]/p[:,3:4]).log()
    q=factor_log_probs(torch.cat((r,flat,ant),-1)).exp()
    torch.testing.assert_close(p,q)

def test_balanced_initialization():
    for arm,cls in [('B',ContactMarkovPrior),('C',FactorPrior)]:
        m=cls(hidden=16,heads=4,layers=1)
        initialize_heads(m,arm)
        i,e=m(torch.randn(2,512),torch.randn(2,6),torch.tensor([0,1]),5)
        for p in (i.exp(),e.exp()):
            torch.testing.assert_close(p[...,0],p[...,1:3].sum(-1))
            torch.testing.assert_close(p[...,0],p[...,3:].sum(-1))
            torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]))

def test_parallel_exact():
    torch.manual_seed(3);b,t,k=3,7,7
    init=torch.randn(b,k,dtype=torch.double).log_softmax(-1)
    frame=torch.randn(b,t,k,dtype=torch.double,requires_grad=True)
    edge=torch.randn(b,t-1,k,k,dtype=torch.double).log_softmax(-1)
    lengths=torch.tensor([7,4,1])
    a,x=marginals(init,frame,edge,lengths)
    b,y=exact_edge_marginals(init,frame,edge,lengths)
    valid=torch.arange(t)[None]<lengths[:,None]
    torch.testing.assert_close(a[valid],b[valid]);torch.testing.assert_close(x,y)
    torch.testing.assert_close(chain_log_partition(init,frame,edge,lengths),
                               chain_log_partition_forward(init,frame,edge,lengths))


def test_matched_backbone_initialization():
    from research.region_balanced_contact_training.train import build
    from research.fixed_geometry_contact.models_abc import load_smpl_buffers
    mean,cov,*_=load_smpl_buffers()
    models=[]
    for arm in 'ABC':
        torch.manual_seed(3407)
        models.append(build(arm,mean,cov,torch.zeros(15),torch.ones(15),'cpu'))
    base=models[0].state_dict()
    for model in models[1:]:
        for k,v in model.state_dict().items():
            if not any(x in k for x in ('init_head','edge_head')):
                torch.testing.assert_close(v,base[k],rtol=0,atol=0)
    text=torch.randn(2,512);geom=mean;sides=torch.tensor([0,1])
    with torch.no_grad():
        b=models[1].contact_prior(text,geom,sides,6)
        c=models[2].contact_prior(text,geom,sides,6)
    for x,y in zip(b,c):torch.testing.assert_close(x,y)
