import math
import pytest
import torch
from models.nelbo import continuous_token_vlb
from models.canonical_objective import generation_regularizers
from models.derived_nll import derived_nll
from test_upstream_aligned_objective import example, native_loss


def test_native_capture_vlb_same_rng_and_predictions(example):
    m,*_ = example
    torch.manual_seed(77)
    old = native_loss(*example, return_prediction=True)
    rng = torch.random.get_rng_state().clone()
    torch.manual_seed(77)
    new = native_loss(*example, return_prediction=True, return_vlb=True)
    assert torch.equal(rng,torch.random.get_rng_state())
    for a,b in zip(old,new[:4]):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert new[4].ndim == 0 and torch.isfinite(new[4])
    grad, = torch.autograd.grad(new[4],m.DiffMLPs.net.contact_embed.weight)
    assert torch.isfinite(grad).all()


def test_exact_gaussian_endpoint_and_kl(example):
    d = example[0].DiffMLPs.train_diffusion
    t = torch.arange(d.num_timesteps)
    target = torch.randn(len(t),4,dtype=torch.float64)
    pred = target + .25
    noisy = d.q_sample(target,t)
    actual = continuous_token_vlb(target,noisy,pred,t,d)
    variance = torch.as_tensor(d.posterior_log_variance_clipped).exp()
    coef = torch.as_tensor(d.posterior_mean_coef1)
    expected = .5 * coef.square() / variance * (pred-target).square().sum(-1)
    expected[0] = .5 * (4*(math.log(2*math.pi)+variance[0].log())
                        +(pred[0]-target[0]).square().sum()/variance[0])
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-5)


def test_one_shared_prediction_and_nll_sum(example, monkeypatch):
    m,*_ = example
    decoded = []
    def decoder(x):
        decoded.append(x)
        return x.transpose(1,2)
    monkeypatch.setattr(m,'decoder_time_major',lambda x:x)
    monkeypatch.setattr('models.derived_nll.generation_regularizers',
                        lambda motion, **kw: {'velocity':motion.square().sum()/len(motion)})
    calls=[]
    handle=m.DiffMLPs.net.register_forward_hook(lambda mod,args,out:calls.append(out))
    try:
        loss,terms=derived_nll(*example,decoder=decoder,mean=None,std=None,scales=None)
    finally:
        handle.remove()
    assert len(calls)==1 and len(decoded)==4
    torch.testing.assert_close(torch.stack(decoded),terms['predicted_replicas'])
    torch.testing.assert_close(terms['physical'],.5*torch.stack([x.square().sum()/len(x) for x in decoded]).mean())
    torch.testing.assert_close(loss,terms['reconstruction']+terms['physical'])
    for k in ('reconstruction','physical'):
        grad,=torch.autograd.grad(terms[k],calls[0],retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().sum()>0


@pytest.mark.parametrize('state',range(7))
def test_summed_physics_gates_and_reduction(example,state):
    _,_,_,_,g,_ = example
    motion = torch.randn(1,16,67,requires_grad=True)
    states = torch.full((1,2,16),state,dtype=torch.long)
    length = torch.tensor([12])
    opts=dict(lengths=length,mean=torch.zeros(67),std=torch.ones(67),
              geometry=g[:1],states=states,
              scales=dict(contact_height_sd=.04,flat_pitch_sd=.1,stick_speed_sd=.03))
    old = generation_regularizers(motion,**opts)
    new = generation_regularizers(motion,**opts,sequence_sums=True)
    for key in old:
        torch.testing.assert_close(new[key],old[key]*(22 if key=='velocity' else 24))
    grad, = torch.autograd.grad(new['velocity'],motion,retain_graph=True)
    if state in (0,2,4,6):
        assert new['velocity']==0 and grad.count_nonzero()==0
    else:
        assert new['velocity']>0 and grad.abs().sum()>0
    assert grad[:,12:].count_nonzero()==0
