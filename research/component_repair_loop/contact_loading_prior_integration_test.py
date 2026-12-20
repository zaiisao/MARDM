"""Parity test the reusable opt-in sampler against the fitted diagnostic."""
from contact_loading_prior_fit import *
from repairs.contact_loading_prior import load_weights, loading_bias, sample_paths

def main():
 torch.set_num_threads(2);torch.manual_seed(123)
 ini=torch.randn(3,2,7).log_softmax(-1)
 edge=torch.randn(3,2,9,7,7).log_softmax(-1)
 w=load_weights();cats=['walking','stairs','running']
 bias=loading_bias(w,cats,9)
 expected=tilt(w,torch.tensor([CATS.index(c) for c in cats]),9)
 u=torch.rand(3,12,10)
 paths=sample_paths(ini,edge,bias,u)
 reference=sample(ini,edge,expected,u)
 binary=2*(paths[:,:,0]>0).long()+(paths[:,:,1]>0).long()
 assert torch.equal(binary,reference)
 assert torch.equal(bias,expected)
 out=dict(sample_binary_parity=True,draws=36,frames=10)
 dump(HERE/'results/contact_loading_prior_integration_test.json',out);print(out)
if __name__=='__main__':main()
