"""Exhaustive two-frame check of the normalized bilateral loading tilt."""
from contact_loading_prior_fit import *

def main():
 torch.set_num_threads(2);torch.manual_seed(77)
 ini=torch.randn(1,2,7,dtype=torch.double).log_softmax(-1)
 edge=torch.randn(1,2,1,7,7,dtype=torch.double).log_softmax(-1)
 y=torch.tensor([[[0,1],[1,0]]])
 delta=torch.randn(1,1,4,4,dtype=torch.double,requires_grad=True)
 actual=nll(ini,edge,y,delta)[0]*2
 bins=BIN
 initial=(ini[0,0,:,None]+ini[0,1,None,:]).reshape(49)
 trans=(edge[0,0,0,:,None,:,None]+edge[0,1,0,None,:,None,:]).reshape(49,49)
 trans=(trans+delta[0,0][bins[:,None],bins[None,:]]).log_softmax(-1)
 joint=initial[:,None]+trans
 valid0=bins==1;valid1=bins==2
 expected=-torch.logsumexp(joint[valid0][:,valid1].flatten(),0)
 err=float((actual-expected).abs().detach())
 ga=torch.autograd.grad(actual,delta,retain_graph=True)[0]
 gb=torch.autograd.grad(expected,delta)[0]
 grad=float((ga-gb).abs().max())
 norm=float(torch.logsumexp(trans,dim=-1).abs().max().detach())
 assert max(err,grad,norm)<1e-10,(err,grad,norm)
 out=dict(nll_error=err,gradient_error=grad,row_log_normalization_error=norm)
 dump(HERE/'results/contact_loading_prior_contract.json',out);print(out)
if __name__=='__main__':main()
