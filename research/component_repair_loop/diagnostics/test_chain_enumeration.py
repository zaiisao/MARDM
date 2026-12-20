"""Compare temporal inference with explicit enumeration on unequal-length chains."""
import itertools
import torch
from models.foot_contact.chain import (
    chain_log_partition, chain_log_partition_forward, exact_edge_marginals, path_log_prob,
)

def test_partition_marginals_and_path_scores():
    torch.manual_seed(77)
    b,t,k=3,4,3
    init=torch.randn(b,k,dtype=torch.double,requires_grad=True)
    frame=torch.randn(b,t,k,dtype=torch.double,requires_grad=True)
    edge=torch.randn(b,t-1,k,k,dtype=torch.double,requires_grad=True)
    extra=torch.randn_like(edge)
    lengths=torch.tensor([1,3,4])
    combined=edge+extra
    node,pair=exact_edge_marginals(init,frame,combined,lengths)
    ref=[]
    for n in range(b):
        paths=list(itertools.product(range(k),repeat=int(lengths[n])))
        scores=torch.stack([init[n,p[0]]+sum(frame[n,i,p[i]] for i in range(len(p)))+
          sum(combined[n,i,p[i],p[i+1]] for i in range(len(p)-1)) for p in paths])
        ref.append(torch.logsumexp(scores,0))
        prob=scores.softmax(0)
        for i in range(int(lengths[n])):
            want=torch.stack([prob[torch.tensor([p[i]==s for p in paths])].sum() for s in range(k)])
            torch.testing.assert_close(node[n,i],want)
        for i in range(int(lengths[n])-1):
            want=torch.stack([prob[torch.tensor([p[i]==a and p[i+1]==c for p in paths])].sum()
              for a in range(k) for c in range(k)]).reshape(k,k)
            torch.testing.assert_close(pair[n,i],want)
        torch.testing.assert_close(pair[n,max(0,int(lengths[n])-1):],
          torch.zeros_like(pair[n,max(0,int(lengths[n])-1):]))
    ref=torch.stack(ref)
    a=chain_log_partition(init,frame,combined,lengths)
    c=chain_log_partition_forward(init,frame,combined,lengths)
    torch.testing.assert_close(a,ref);torch.testing.assert_close(c,ref)
    ga=torch.autograd.grad(a.sum(),(init,frame,edge),retain_graph=True)
    gr=torch.autograd.grad(ref.sum(),(init,frame,edge),retain_graph=True)
    for x,y in zip(ga,gr):torch.testing.assert_close(x,y)
    path=torch.tensor([[0,1,2,0],[1,0,2,1],[2,1,0,2]])
    score=path_log_prob(init,edge,frame,extra,path,lengths)
    manual=torch.stack([init[n,path[n,0]]+sum(frame[n,i,path[n,i]] for i in range(int(lengths[n])))+
      sum(combined[n,i,path[n,i],path[n,i+1]] for i in range(int(lengths[n])-1)) for n in range(b)])
    torch.testing.assert_close(score,manual)
